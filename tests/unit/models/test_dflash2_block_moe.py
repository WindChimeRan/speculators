"""Unit tests for the DFlash2 Block-MoE MLP."""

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
    compute_moe_load_balancing_loss,
)
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.config import TrainConfig
from speculators.train.optimizers import split_named_params_for_muon


def _config(**overrides: Any) -> DFlash2SpeculatorConfig:
    num_layers = overrides.pop("num_layers", 2)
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
        "conv_group_size": 4,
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


@pytest.mark.parametrize("top_k", [1, 2])
def test_block_routed_moe_matches_reference_and_isolates_blocks(top_k: int):
    torch.manual_seed(3)
    moe = BlockRoutedMoEMLP(
        Qwen3Config(hidden_size=16, intermediate_size=32, hidden_act="silu"),
        block_size=4,
        num_experts=4,
        top_k=top_k,
        expert_intermediate_size=8,
        shared_intermediate_size=8,
    )
    hidden = torch.randn(1, 12, 16, requires_grad=True)
    out, (router_probs, topk_ids) = moe(hidden)
    assert out.shape == (1, 12, 16)
    assert router_probs.shape == (3, 4)
    assert topk_ids.shape == (3, top_k)

    # Reference: weighted sum of the chosen experts' outputs plus the shared expert.
    blocks = hidden.detach().view(3, 4, 16)
    topk_probs = router_probs.detach().gather(1, topk_ids)
    weights = topk_probs if top_k == 1 else topk_probs / topk_probs.sum(-1, True)
    ref = torch.zeros_like(blocks)
    for block in range(3):
        for slot in range(top_k):
            expert = moe.experts[int(topk_ids[block, slot])]
            ref[block] += weights[block, slot] * expert(blocks[block])
    assert moe.shared_expert is not None
    ref = ref + moe.shared_expert(blocks)
    torch.testing.assert_close(out, ref.view_as(out), rtol=1e-5, atol=1e-5)

    # Changing block 0, even its routing, must leave blocks 1 and 2 untouched.
    perturbed = hidden.detach().clone()
    perturbed[:, :4] = -10.0 * perturbed[:, :4] + 7.0
    perturbed_out, _ = moe(perturbed)
    torch.testing.assert_close(out[:, 4:], perturbed_out[:, 4:], rtol=0, atol=0)

    # The task loss alone trains the router, including with top_k == 1.
    out.square().sum().backward()
    assert moe.router.weight.grad is not None
    assert torch.count_nonzero(moe.router.weight.grad) > 0

    muon, adamw = split_named_params_for_muon(moe)
    assert {name for name, _ in adamw} == {"router.weight"}
    assert "experts.0.down_proj.weight" in {name for name, _ in muon}


def test_moe_load_balancing_loss_masks_padded_blocks():
    # Blocks 0 and 1 are supervised and split evenly over 2 experts. Block 2 has
    # no supervised position and is skewed; it must not count.
    router_probs = torch.tensor(
        [[0.5, 0.5], [0.5, 0.5], [0.99, 0.01]], requires_grad=True
    )
    topk_ids = torch.tensor([[0], [1], [0]])
    loss_mask = torch.tensor([[0.0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]])

    balance = compute_moe_load_balancing_loss(
        [(router_probs, topk_ids)], loss_mask, block_size=4
    )
    assert balance.item() == pytest.approx(1.0)
    balance.backward()
    assert router_probs.grad is not None
    torch.testing.assert_close(router_probs.grad[2], torch.zeros(2))

    no_valid_blocks = compute_moe_load_balancing_loss(
        [(router_probs.detach(), topk_ids)], torch.zeros_like(loss_mask), block_size=4
    )
    assert no_valid_blocks.item() == 0.0


def test_moe_config_validation_and_default_expert_size():
    with pytest.raises(ValueError, match="moe_top_k"):
        _config(moe_num_experts=2, moe_top_k=3)
    with pytest.raises(ValueError, match="moe_num_experts > 0"):
        _config(moe_num_experts=0, moe_expert_intermediate_size=None)

    # Unset expert size resolves to max(64, intermediate_size // num_experts).
    config = _config(moe_num_experts=4, moe_expert_intermediate_size=None)
    assert config.moe_expert_intermediate_size == 64


def test_dense_default_keeps_stock_dflash2_state_dict():
    model = DFlash2DraftModel(
        _config(
            moe_num_experts=0,
            moe_expert_intermediate_size=None,
            moe_shared_intermediate_size=0,
        )
    )
    keys = set(model.state_dict())
    assert any(key.endswith("layers.0.mlp.gate_proj.weight") for key in keys)
    assert not any("router" in key or "experts" in key for key in keys)
    assert model.aux_outputs == ()


def test_moe_checkpoint_round_trip(tmp_path):
    config = _config(
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None, architectures=["Qwen3ForCausalLM"]
            ),
        )
    )
    model = DFlash2DraftModel(config)
    _init_nan_params(model)
    model.save_pretrained(tmp_path)

    loaded_cfg = SpeculatorModelConfig.from_pretrained(tmp_path)
    assert isinstance(loaded_cfg, DFlash2SpeculatorConfig)
    assert loaded_cfg.architectures == ["DFlash2DraftModel"]
    assert loaded_cfg.moe_num_experts == 4
    assert loaded_cfg.moe_top_k == 2
    assert loaded_cfg.moe_expert_intermediate_size == 16
    assert loaded_cfg.moe_shared_intermediate_size == 16

    state_keys = set(load_file(tmp_path / "model.safetensors"))
    for key in (
        "layers.1.mlp.router.weight",
        "layers.1.mlp.experts.3.down_proj.weight",
        "layers.1.mlp.shared_expert.gate_proj.weight",
        "layers.1.attention_conv.base_kernel",
        "fc.weight",
    ):
        assert key in state_keys
    assert "layers.1.mlp.gate_proj.weight" not in state_keys

    reloaded_cfg = DFlash2SpeculatorConfig.from_pretrained(tmp_path)
    reloaded_cfg.transformer_layer_config._attn_implementation = "eager"
    reloaded = DFlash2DraftModel.from_pretrained(tmp_path, config=reloaded_cfg)
    torch.manual_seed(11)
    inputs, _ = model.prepare_backbone_inputs(
        torch.randn(1, 16, 96),
        torch.randint(0, 64, (1, 16)),
        torch.ones(1, 16),
        torch.zeros(1, 16, dtype=torch.long),
        max_anchors=2,
    )
    aux_outputs = ("projected_context", "moe_routing")
    out = model.backbone(*inputs, aux_outputs=aux_outputs)
    out_reloaded = reloaded.backbone(*inputs, aux_outputs=aux_outputs)
    torch.testing.assert_close(out.hidden, out_reloaded.hidden)
    assert len(out.aux["moe_routing"]) == 2

    # Without moe_routing the backbone takes DFlashBackbone's path; same result.
    plain = model.backbone(*inputs)
    torch.testing.assert_close(out.hidden, plain.hidden)


@pytest.mark.parametrize("use_grad_checkpointing", [False, True])
def test_moe_forward_backward(use_grad_checkpointing: bool):
    torch.manual_seed(5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = DFlash2DraftModel(_config()).to(  # type: ignore[call-arg]
        device=device, dtype=dtype
    )
    _init_nan_params(model)
    model.train()
    if use_grad_checkpointing:
        model.gradient_checkpointing_enable()

    seq_len, hidden_size = 24, 32
    _, loss, metrics = model(
        hidden_states=torch.randn(
            1, seq_len, 3 * hidden_size, device=device, dtype=dtype
        ),
        input_ids=torch.randint(0, 64, (1, seq_len), device=device),
        loss_mask=torch.ones(1, seq_len, device=device),
        verifier_last_hidden_states=torch.randn(
            1, seq_len, hidden_size, device=device, dtype=dtype
        ),
        document_ids=torch.zeros(1, seq_len, device=device, dtype=torch.long),
        max_anchors=3,
        loss_config=resolve_loss_config("kl_div", "eager"),
        selector_miss_policy="replace",
        moe_aux_loss_alpha=0.05,
    )
    assert torch.isfinite(loss)
    assert metrics["moe_aux_loss_sum"].item() > 0
    assert "moe_aux_loss_total" in metrics

    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"non-finite gradient on {name}"
    for fragment in ("mlp.router.weight", "mlp.shared_expert.down_proj.weight"):
        grads = [
            param.grad
            for name, param in model.named_parameters()
            if fragment in name and param.grad is not None
        ]
        assert any(torch.count_nonzero(grad) > 0 for grad in grads), fragment


def test_cli_resolves_block_moe_flags():
    flat = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "Qwen/Qwen3-1.7B",
            "--speculator-type",
            "dflash2",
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
    ).flatten()
    assert flat["moe_num_experts"] == 16
    assert flat["moe_top_k"] == 2
    assert flat["moe_expert_intermediate_size"] == 360
    assert flat["moe_shared_intermediate_size"] == 384

    train_kwargs, val_kwargs = DFlash2DraftModel.get_trainer_kwargs(**flat)
    assert train_kwargs["moe_aux_loss_alpha"] == pytest.approx(0.02)
    assert val_kwargs["moe_aux_loss_alpha"] == pytest.approx(0.02)
