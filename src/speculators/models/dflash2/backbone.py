"""DFlash2 transformer body supporting local conv, DFlare, ShortConv, and Block-MoE."""

from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from speculators.models.components import BackboneOutput
from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dflash2.model_definitions import (
    LFM3ShortConvDFlash2DecoderLayer,
    MoERoutingStats,
    Qwen3DFlash2DecoderLayer,
)
from speculators.models.utils import flatten_rope_parameters


class DFlash2Backbone(DFlashBackbone):
    decoder_layer_class = Qwen3DFlash2DecoderLayer

    def __init__(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
        *,
        block_size: int,
        conv_kernel_size: int = 2,
        conv_group_size: int = 16,
        context_fusion: Literal["fc", "dflare"] = "fc",
        short_conv_layer_indices: Sequence[int] = (),
        short_conv_kernel_size: int = 7,
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_expert_intermediate_size: int | None = None,
        moe_shared_intermediate_size: int = 0,
    ) -> None:
        nn.Module.__init__(self)
        short_conv_set = set(short_conv_layer_indices)
        if 0 in short_conv_set:
            raise ValueError(
                "Layer 0 cannot use ShortConv: DFlash2 requires an attention layer "
                "at index 0 to inject verifier context K/V."
            )

        self.context_fusion = context_fusion
        layers: list[nn.Module] = []
        for layer_idx in range(tl_config.num_hidden_layers):
            if layer_idx in short_conv_set:
                layers.append(
                    LFM3ShortConvDFlash2DecoderLayer(
                        tl_config,  # type: ignore[arg-type]
                        layer_idx,
                        block_size=block_size,
                        short_conv_kernel_size=short_conv_kernel_size,
                        conv_kernel_size=conv_kernel_size,
                        conv_group_size=conv_group_size,
                        moe_num_experts=moe_num_experts,
                        moe_top_k=moe_top_k,
                        moe_expert_intermediate_size=moe_expert_intermediate_size,
                        moe_shared_intermediate_size=moe_shared_intermediate_size,
                    )
                )
            else:
                layers.append(
                    Qwen3DFlash2DecoderLayer(
                        tl_config,  # type: ignore[arg-type]
                        layer_idx,
                        block_size=block_size,
                        conv_kernel_size=conv_kernel_size,
                        conv_group_size=conv_group_size,
                        num_target_layers=num_target_layers,
                        context_fusion=context_fusion,
                        moe_num_experts=moe_num_experts,
                        moe_top_k=moe_top_k,
                        moe_expert_intermediate_size=moe_expert_intermediate_size,
                        moe_shared_intermediate_size=moe_shared_intermediate_size,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.attention_layer_indices = [
            i for i in range(tl_config.num_hidden_layers) if i not in short_conv_set
        ]
        self.sliding_window_indices = [
            i
            for i, layer_type in enumerate(
                getattr(tl_config, "layer_types", None) or []
            )
            if layer_type == "sliding_attention" and i not in short_conv_set
        ]

        self.norm = Qwen3RMSNorm(
            tl_config.hidden_size,
            eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        rotary_config = flatten_rope_parameters(tl_config)
        self.rotary_emb = Qwen3RotaryEmbedding(rotary_config)  # type: ignore[arg-type]

        self.fc: nn.Linear | None = None  # type: ignore[assignment]
        self.hidden_norm: Qwen3RMSNorm | None = None  # type: ignore[assignment]
        if context_fusion == "fc":
            self.fc = nn.Linear(
                num_target_layers * tl_config.hidden_size,
                tl_config.hidden_size,
                bias=False,
            )
            self.hidden_norm = Qwen3RMSNorm(
                tl_config.hidden_size,
                eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
            )

    def post_init(self) -> None:
        super().post_init()
        for layer in self.layers:
            decoder_layer = cast(
                "Qwen3DFlash2DecoderLayer | LFM3ShortConvDFlash2DecoderLayer", layer
            )
            decoder_layer.reset_convolutions()

    def forward(
        self,
        token_embeddings: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        sliding_window_attn_mask: torch.Tensor | BlockMask | None = None,
        full_attn_mask: torch.Tensor | BlockMask | None = None,
        *,
        aux_outputs: tuple[str, ...] = (),
        **kwargs,
    ) -> BackboneOutput:
        """Run the draft blocks with either shared FC or per-layer DFlare context."""
        if self.context_fusion == "fc":
            assert self.fc is not None  # noqa: S101
            assert self.hidden_norm is not None  # noqa: S101
            context_input = self.hidden_norm(self.fc(target_hidden))
        else:
            context_input = target_hidden

        position_embeddings = self.rotary_emb(target_hidden, position_ids)

        moe_routing: list[MoERoutingStats] = []
        hidden = token_embeddings
        for layer_idx, layer in enumerate(self.layers):
            layer_out = layer(
                hidden_states=hidden,
                target_hidden=context_input,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if isinstance(layer_out, tuple):
                hidden, router_probs, topk_ids = layer_out
                moe_routing.append((router_probs, topk_ids))
            else:
                hidden = layer_out

        aux: dict[str, Any] = {}
        for name in aux_outputs:
            if name == "projected_context":
                if self.context_fusion == "fc":
                    aux[name] = context_input
                else:
                    first_attn = cast(
                        "Qwen3DFlash2DecoderLayer",
                        self.layers[self.attention_layer_indices[0]],
                    )
                    assert first_attn.context_mixer is not None  # noqa: S101
                    aux[name] = first_attn.context_mixer(target_hidden)
            elif name == "moe_routing":
                aux[name] = tuple(moe_routing)
            else:
                raise KeyError(name)

        return BackboneOutput(self.norm(hidden), aux)
