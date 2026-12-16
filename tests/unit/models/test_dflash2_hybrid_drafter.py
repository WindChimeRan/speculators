"""Unit tests for the small-model hybrid DFlash2 drafter components."""

from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig, SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.models.dflash2.model_definitions import (
    BlockRoutedMoEMLP,
    DFlareContextMixer,
    LFM3BlockGatedShortConv,
    compute_moe_load_balancing_loss,
)
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.config import TrainConfig
from speculators.train.optimizers import split_named_params_for_muon


def _hybrid_config(**overrides: Any) -> DFlash2SpeculatorConfig:
    num_layers = overrides.pop("num_layers", 3)
    transformer_config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
        sliding_window=32,
        use_sliding_window=True,
        layer_types=["sliding_attention"] * num_layers,
    )
    transformer_config._attn_implementation = "eager"
    values: dict[str, Any] = {
        "transformer_layer_config": transformer_config,
        "draft_vocab_size": 64,
        "block_size": 4,
        "aux_hidden_state_layer_ids": [0, 1, 2],
        "mask_token_id": 0,
        "conv_kernel_size": 0,
        "conv_group_size": 4,
        "context_fusion": "dflare",
        "short_conv_layer_indices": [1, 2],
        "short_conv_kernel_size": 7,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_expert_intermediate_size": 16,
        "moe_shared_intermediate_size": 16,
        "selector_rank": 8,
        "selector_top_k": 4,
    }
    values.update(overrides)
    return DFlash2SpeculatorConfig(**values)


def _init_nan_params(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for param in model.parameters():
            if param.isnan().any():
                torch.nn.init.normal_(param, std=0.02)


def test_dflare_context_mixer_uniform_init_and_dtype_preservation():
    mixer = DFlareContextMixer(
        hidden_size=8, num_target_layers=3, rms_norm_eps=1e-6
    ).to(torch.bfloat16)
    # Keep mix_logits in FP32 master precision while norm/activations run in BF16.
    mixer.mix_logits = torch.nn.Parameter(mixer.mix_logits.float())
    aux = torch.randn(1, 5, 24, dtype=torch.bfloat16)

    out = mixer(aux)
    assert out.shape == (1, 5, 8)
    assert out.dtype == torch.bfloat16

    expected_mean = aux.view(1, 5, 3, 8).float().mean(dim=2).to(torch.bfloat16)
    torch.testing.assert_close(out, mixer.norm(expected_mean))

    muon, adamw = split_named_params_for_muon(mixer)
    assert muon == []
    assert {name for name, _ in adamw} == {"mix_logits", "norm.weight"}

    with pytest.raises(ValueError, match="num_target_layers \\* hidden_size"):
        mixer(torch.randn(1, 5, 16, dtype=torch.bfloat16))


def test_lfm3_short_conv_matches_reference_and_isolates_blocks():
    torch.manual_seed(0)
    block_size = 4
    hidden_size = 6
    kernel_size = 7  # intentionally wider than block_size to stress block isolation
    module = LFM3BlockGatedShortConv(
        hidden_size,
        block_size=block_size,
        kernel_size=kernel_size,
    ).to(torch.bfloat16)
    # Keep depthwise conv master weights in FP32 to verify BF16 activation preservation.
    module.conv.weight = torch.nn.Parameter(module.conv.weight.float())
    hidden = torch.randn(1, 3 * block_size, hidden_size, dtype=torch.bfloat16)

    actual = module(hidden)
    assert actual.shape == hidden.shape
    assert actual.dtype == torch.bfloat16

    # Explicit per-block scalar bidirectional convolution reference
    bcx = module.in_proj(hidden).float()
    b_gate, c_gate, x_val = bcx.chunk(3, dim=-1)
    bx = (b_gate * x_val).view(3, block_size, hidden_size)
    conv_out = torch.zeros_like(bx)
    half = (kernel_size - 1) // 2
    weight = module.conv.weight.float().squeeze(1)
    for blk in range(3):
        for pos in range(block_size):
            for tap in range(kernel_size):
                src = pos + (tap - half)
                if 0 <= src < block_size:
                    conv_out[blk, pos] += bx[blk, src] * weight[:, tap]
    gated_ref = (
        (c_gate.view(3, block_size, hidden_size) * conv_out)
        .view(1, -1, hidden_size)
        .to(torch.bfloat16)
    )
    expected = module.out_proj(gated_ref)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    # Perturbing block 0 and block 2 must leave block 1 bit-for-bit identical.
    perturbed = hidden.clone()
    perturbed[:, :block_size] += 50.0
    perturbed[:, 2 * block_size :] -= 50.0
    perturbed_out = module(perturbed)
    torch.testing.assert_close(
        actual[:, block_size : 2 * block_size],
        perturbed_out[:, block_size : 2 * block_size],
        rtol=0,
        atol=0,
    )

    muon, adamw = split_named_params_for_muon(module)
    assert {name for name, _ in muon} == {"in_proj.weight", "out_proj.weight"}
    assert {name for name, _ in adamw} == {"conv.weight"}


@pytest.mark.parametrize("top_k", [1, 2])
def test_block_routed_moe_isolates_blocks_and_propagates_router_gradients(top_k: int):
    torch.manual_seed(3)
    qwen_cfg = Qwen3Config(hidden_size=16, intermediate_size=32, hidden_act="silu")
    moe = BlockRoutedMoEMLP(
        qwen_cfg,
        block_size=4,
        num_experts=4,
        top_k=top_k,
        expert_intermediate_size=8,
        shared_intermediate_size=8,
    )
    hidden = torch.randn(1, 12, 16, requires_grad=True)
    out, router_probs, topk_ids = moe(hidden)
    assert out.shape == (1, 12, 16)
    assert router_probs.shape == (3, 4)
    assert topk_ids.shape == (3, top_k)

    # Explicit post-down_proj weighted sum reference (verifies pre-down_proj scaling).
    blocks = hidden.detach().view(3, 4, 16)
    topk_probs, _ = torch.topk(router_probs.detach(), top_k, dim=-1)
    topk_w = (
        topk_probs / topk_probs.sum(dim=-1, keepdim=True) if top_k > 1 else topk_probs
    )
    ref = torch.zeros_like(blocks)
    for blk_idx in range(3):
        for slot_idx in range(top_k):
            exp_id = int(topk_ids[blk_idx, slot_idx].item())
            ref[blk_idx] += topk_w[blk_idx, slot_idx] * moe.experts[exp_id](
                blocks[blk_idx]
            )
    assert moe.shared_expert is not None
    ref = ref + moe.shared_expert(blocks)
    torch.testing.assert_close(out, ref.view_as(out), rtol=1e-5, atol=1e-5)

    # Perturbing block 0 (even flipping its routed expert) must not affect block 1 or 2.
    perturbed = hidden.detach().clone()
    perturbed[:, :4] = -10.0 * perturbed[:, :4] + 7.0
    perturbed_out, _, _ = moe(perturbed)
    torch.testing.assert_close(out[:, 4:], perturbed_out[:, 4:], rtol=0, atol=0)

    # Task loss alone (no aux loss) must deliver non-zero gradient to router.weight,
    # including when top_k == 1.
    out.square().sum().backward()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert torch.count_nonzero(moe.router.weight.grad) > 0

    muon, adamw = split_named_params_for_muon(moe)
    adamw_names = {name for name, _ in adamw}
    muon_names = {name for name, _ in muon}
    assert adamw_names == {"router.weight"}
    assert "shared_expert.gate_proj.weight" in muon_names
    assert "experts.0.down_proj.weight" in muon_names


def test_moe_load_balancing_loss_masks_padded_blocks():
    # Block 0 and 1 are valid and balanced across 2 experts; block 2 is padded (mask=0)
    # and heavily skewed to expert 0. Padded block 2 must be ignored.
    router_probs = torch.tensor(
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.99, 0.01],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    topk_ids = torch.tensor([[0], [1], [0]], dtype=torch.long)
    loss_mask = torch.tensor(
        [[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )

    balance = compute_moe_load_balancing_loss(
        [(router_probs, topk_ids)],
        loss_mask,
        block_size=4,
    )
    assert balance.item() == pytest.approx(1.0)
    balance.backward()
    assert router_probs.grad is not None
    # Padded block 2 receives exact zero gradient.
    torch.testing.assert_close(router_probs.grad[2], torch.zeros(2))

    # All-zero mask returns finite 0 without NaNs.
    zero_balance = compute_moe_load_balancing_loss(
        [(router_probs.detach(), topk_ids)],
        torch.zeros_like(loss_mask),
        block_size=4,
    )
    assert zero_balance.item() == 0.0


def test_hybrid_config_validation_guards():
    with pytest.raises(
        ValueError, match="Layer 0 cannot be in short_conv_layer_indices"
    ):
        _hybrid_config(short_conv_layer_indices=[0, 1])

    with pytest.raises(ValueError, match="duplicate"):
        _hybrid_config(short_conv_layer_indices=[1, 1])

    with pytest.raises(ValueError, match=r"\[1, num_hidden_layers\)"):
        _hybrid_config(short_conv_layer_indices=[3])

    with pytest.raises(ValueError, match="moe_top_k"):
        _hybrid_config(moe_num_experts=2, moe_top_k=3)

    with pytest.raises(ValueError, match="moe_shared_intermediate_size requires"):
        _hybrid_config(
            moe_num_experts=0,
            moe_expert_intermediate_size=None,
            moe_shared_intermediate_size=16,
        )

    with pytest.raises(ValueError, match="context_fusion='dflare' requires matching"):
        _hybrid_config(target_hidden_size=64)


def test_hybrid_checkpoint_and_config_round_trip(tmp_path):
    config = _hybrid_config(
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None,
                architectures=["Qwen3ForCausalLM"],
            ),
        )
    )
    model = DFlash2DraftModel(config)
    _init_nan_params(model)
    assert model.uses_sliding_window_attn is True
    assert model.uses_full_attn is False

    model.save_pretrained(tmp_path)
    loaded_cfg = SpeculatorModelConfig.from_pretrained(tmp_path)
    assert isinstance(loaded_cfg, DFlash2SpeculatorConfig)
    assert loaded_cfg.uses_hybrid_backbone is True
    assert loaded_cfg.architectures == ["DFlash2HybridDraftModel"]
    assert loaded_cfg.context_fusion == "dflare"
    assert loaded_cfg.short_conv_layer_indices == [1, 2]
    assert loaded_cfg.short_conv_kernel_size == 7
    assert loaded_cfg.conv_kernel_size == 0
    assert loaded_cfg.moe_num_experts == 4
    assert loaded_cfg.moe_top_k == 2
    assert loaded_cfg.moe_expert_intermediate_size == 16
    assert loaded_cfg.moe_shared_intermediate_size == 16

    state_keys = set(load_file(tmp_path / "model.safetensors").keys())
    assert "fc.weight" not in state_keys
    assert "hidden_norm.weight" not in state_keys
    assert "layers.0.context_mixer.mix_logits" in state_keys
    assert "layers.0.context_mixer.norm.weight" in state_keys
    assert "layers.0.attention_conv.base_kernel" not in state_keys
    assert "layers.1.context_mixer.mix_logits" not in state_keys
    assert "layers.1.short_conv.in_proj.weight" in state_keys
    assert "layers.1.short_conv.conv.weight" in state_keys
    assert "layers.1.short_conv.out_proj.weight" in state_keys
    assert "layers.1.mlp.router.weight" in state_keys
    assert "layers.1.mlp.experts.0.gate_proj.weight" in state_keys
    assert "layers.1.mlp.shared_expert.gate_proj.weight" in state_keys

    reloaded_cfg = DFlash2SpeculatorConfig.from_pretrained(tmp_path)
    reloaded_cfg.transformer_layer_config._attn_implementation = "eager"
    reloaded = DFlash2DraftModel.from_pretrained(tmp_path, config=reloaded_cfg)
    with torch.no_grad():
        reloaded.embed_tokens.weight.copy_(model.embed_tokens.weight)
        reloaded.lm_head.weight.copy_(model.lm_head.weight)
        reloaded.verifier_lm_head.weight.copy_(model.verifier_lm_head.weight)
        reloaded.verifier_norm.weight.copy_(model.verifier_norm.weight)

    torch.manual_seed(11)
    inputs, _ = model.prepare_backbone_inputs(
        torch.randn(1, 16, 96),
        torch.randint(0, 64, (1, 16)),
        torch.ones(1, 16),
        torch.zeros(1, 16, dtype=torch.long),
        max_anchors=2,
    )
    out_orig = model.backbone(*inputs, aux_outputs=("projected_context", "moe_routing"))
    out_reload = reloaded.backbone(
        *inputs, aux_outputs=("projected_context", "moe_routing")
    )
    torch.testing.assert_close(out_orig.hidden, out_reload.hidden)
    torch.testing.assert_close(
        out_orig.aux["projected_context"], out_reload.aux["projected_context"]
    )
    assert len(out_orig.aux["moe_routing"]) == 3


@pytest.mark.parametrize("use_grad_checkpointing", [False, True])
def test_hybrid_forward_backward_and_gradient_checkpointing(
    use_grad_checkpointing: bool,
):
    torch.manual_seed(5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = DFlash2DraftModel(_hybrid_config()).to(  # type: ignore[call-arg]
        device=device, dtype=dtype
    )
    _init_nan_params(model)
    model.train()
    if use_grad_checkpointing:
        model.gradient_checkpointing_enable()

    seq_len = 24
    hidden_size = 32
    batch = {
        "hidden_states": torch.randn(
            1, seq_len, 3 * hidden_size, device=device, dtype=dtype
        ),
        "input_ids": torch.randint(0, 64, (1, seq_len), device=device),
        "loss_mask": torch.ones(1, seq_len, device=device),
        "verifier_last_hidden_states": torch.randn(
            1, seq_len, hidden_size, device=device, dtype=dtype
        ),
        "document_ids": torch.zeros(1, seq_len, device=device, dtype=torch.long),
    }

    _, loss, metrics = model(  # type: ignore[call-arg]
        **batch,
        max_anchors=3,
        loss_config=resolve_loss_config("kl_div", "eager"),
        selector_miss_policy="replace",
        moe_aux_loss_alpha=0.05,
    )
    assert torch.isfinite(loss)
    assert "moe_aux_loss_sum" in metrics
    assert "moe_aux_loss_total" in metrics
    assert metrics["moe_aux_loss_sum"].item() > 0

    loss.backward()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
            continue
        assert param.grad is not None, f"missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient on {name}"

    for fragment in (
        "context_mixer.mix_logits",
        "short_conv.in_proj.weight",
        "short_conv.conv.weight",
        "mlp.router.weight",
        "mlp.shared_expert.down_proj.weight",
        "candidate_selector.hidden_projection.weight",
    ):
        matched = [
            param.grad
            for name, param in model.named_parameters()
            if fragment in name and param.grad is not None
        ]
        assert matched, f"no parameters matched {fragment}"
        assert any(torch.count_nonzero(g) > 0 for g in matched), (
            f"all-zero gradient for {fragment}"
        )


def test_cli_resolves_hybrid_dflash2_flags():
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "Qwen/Qwen3-1.7B",
            "--speculator-type",
            "dflash2",
            "--num-layers",
            "3",
            "--sliding-window",
            "256",
            "--short-conv-layer-indices",
            "1",
            "2",
            "--short-conv-kernel-size",
            "7",
            "--conv-kernel-size",
            "0",
            "--context-fusion",
            "dflare",
            "--moe-num-experts",
            "16",
            "--moe-top-k",
            "2",
            "--moe-expert-intermediate-size",
            "360",
            "--moe-shared-intermediate-size",
            "384",
            "--moe-aux-loss-alpha",
            "0.02",
        ]
    )
    flat = cfg.flatten()
    assert flat["context_fusion"] == "dflare"
    assert flat["short_conv_layer_indices"] == [1, 2]
    assert flat["short_conv_kernel_size"] == 7
    assert flat["conv_kernel_size"] == 0
    assert flat["moe_num_experts"] == 16
    assert flat["moe_top_k"] == 2
    assert flat["moe_expert_intermediate_size"] == 360
    assert flat["moe_shared_intermediate_size"] == 384
    assert flat["moe_aux_loss_alpha"] == pytest.approx(0.02)

    train_kw, val_kw = DFlash2DraftModel.get_trainer_kwargs(**flat)
    assert train_kw["moe_aux_loss_alpha"] == pytest.approx(0.02)
    assert val_kw["moe_aux_loss_alpha"] == pytest.approx(0.02)


def test_short_conv_with_fc_delegates_to_parent_backbone_and_keeps_stock_arch_check():
    stock_cfg = _hybrid_config(
        conv_kernel_size=2,
        context_fusion="fc",
        short_conv_layer_indices=[],
        moe_num_experts=0,
        moe_expert_intermediate_size=None,
        moe_shared_intermediate_size=0,
    )
    assert stock_cfg.uses_hybrid_backbone is False
    assert stock_cfg.architectures == ["DFlash2DraftModel"]

    fc_shortconv_cfg = _hybrid_config(
        conv_kernel_size=0,
        context_fusion="fc",
        short_conv_layer_indices=[1, 2],
        moe_num_experts=0,
        moe_expert_intermediate_size=None,
        moe_shared_intermediate_size=0,
    )
    assert fc_shortconv_cfg.uses_hybrid_backbone is True
    assert fc_shortconv_cfg.architectures == ["DFlash2HybridDraftModel"]

    model = DFlash2DraftModel(fc_shortconv_cfg)
    _init_nan_params(model)
    inputs, _ = model.prepare_backbone_inputs(
        torch.randn(1, 16, 96),
        torch.randint(0, 64, (1, 16)),
        torch.ones(1, 16),
        torch.zeros(1, 16, dtype=torch.long),
        max_anchors=2,
    )
    out = model.backbone(*inputs, aux_outputs=("projected_context",))
    assert out.hidden.shape == (1, 8, 32)
    assert out.aux["projected_context"].shape == (1, 16, 32)
