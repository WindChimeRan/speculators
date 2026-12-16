"""DFlash2 transformer body supporting local conv, DFlare, ShortConv, and Block-MoE."""

from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from transformers import PretrainedConfig

from speculators.models.components import BackboneOutput
from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dflash2.model_definitions import (
    LFM3ShortConvDFlash2DecoderLayer,
    MoERoutingStats,
    Qwen3DFlash2DecoderLayer,
)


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
        short_conv_set = set(short_conv_layer_indices)
        if 0 in short_conv_set:
            raise ValueError(
                "Layer 0 cannot use ShortConv: DFlash2 requires an attention layer "
                "at index 0 to inject verifier context K/V."
            )
        self._short_conv_set = short_conv_set
        self.context_fusion = context_fusion
        self._has_moe = moe_num_experts > 0

        super().__init__(
            tl_config,
            num_target_layers,
            block_size=block_size,
            conv_kernel_size=conv_kernel_size,
            conv_group_size=conv_group_size,
            num_target_layers_for_dflare=num_target_layers,
            short_conv_kernel_size=short_conv_kernel_size,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
            moe_expert_intermediate_size=moe_expert_intermediate_size,
            moe_shared_intermediate_size=moe_shared_intermediate_size,
        )
        self.attention_layer_indices = [
            i for i in range(tl_config.num_hidden_layers) if i not in short_conv_set
        ]
        self.sliding_window_indices = [
            i for i in self.sliding_window_indices if i not in short_conv_set
        ]

    def _build_layers(
        self,
        tl_config: PretrainedConfig,
        **decoder_layer_kwargs: Any,
    ) -> nn.ModuleList:
        block_size = decoder_layer_kwargs["block_size"]
        conv_kernel_size = decoder_layer_kwargs["conv_kernel_size"]
        conv_group_size = decoder_layer_kwargs["conv_group_size"]
        num_target_layers = decoder_layer_kwargs["num_target_layers_for_dflare"]
        short_conv_kernel_size = decoder_layer_kwargs["short_conv_kernel_size"]
        moe_kwargs = {
            "moe_num_experts": decoder_layer_kwargs["moe_num_experts"],
            "moe_top_k": decoder_layer_kwargs["moe_top_k"],
            "moe_expert_intermediate_size": decoder_layer_kwargs[
                "moe_expert_intermediate_size"
            ],
            "moe_shared_intermediate_size": decoder_layer_kwargs[
                "moe_shared_intermediate_size"
            ],
        }
        layers: list[nn.Module] = []
        for layer_idx in range(tl_config.num_hidden_layers):
            if layer_idx in self._short_conv_set:
                layers.append(
                    LFM3ShortConvDFlash2DecoderLayer(
                        tl_config,  # type: ignore[arg-type]
                        layer_idx,
                        block_size=block_size,
                        short_conv_kernel_size=short_conv_kernel_size,
                        conv_kernel_size=conv_kernel_size,
                        conv_group_size=conv_group_size,
                        **moe_kwargs,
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
                        context_fusion=self.context_fusion,
                        **moe_kwargs,
                    )
                )
        return nn.ModuleList(layers)

    def _build_context_projection(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
    ) -> None:
        if self.context_fusion == "fc":
            super()._build_context_projection(tl_config, num_target_layers)
        else:
            self.fc = None  # type: ignore[assignment]
            self.hidden_norm = None  # type: ignore[assignment]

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
        """Delegate standard FC+dense runs to DFlashBackbone; handle DFlare/MoE here."""
        if (
            self.context_fusion == "fc"
            and not self._has_moe
            and "moe_routing" not in aux_outputs
        ):
            return super().forward(
                token_embeddings,
                target_hidden,
                position_ids,
                sliding_window_attn_mask=sliding_window_attn_mask,
                full_attn_mask=full_attn_mask,
                aux_outputs=aux_outputs,
                **kwargs,
            )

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
            hidden, routing = layer(
                hidden_states=hidden,
                target_hidden=context_input,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                return_routing=True,
                **kwargs,
            )
            if routing is not None:
                moe_routing.append(routing)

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
