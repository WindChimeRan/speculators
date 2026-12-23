"""DFlash2 transformer body with local convolution in each decoder layer."""

from typing import Any, cast

import torch
from torch.nn.attention.flex_attention import BlockMask

from speculators.models.components import BackboneOutput
from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dflash2.model_definitions import (
    MoERoutingStats,
    Qwen3DFlash2DecoderLayer,
)


class DFlash2Backbone(DFlashBackbone):
    decoder_layer_class = Qwen3DFlash2DecoderLayer

    def post_init(self) -> None:
        super().post_init()
        for layer in self.layers:
            decoder_layer = cast("Qwen3DFlash2DecoderLayer", layer)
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
        """Run the draft blocks; ``moe_routing`` returns each Block-MoE layer's
        routing for the load-balancing loss."""
        if "moe_routing" not in aux_outputs:
            return super().forward(
                token_embeddings,
                target_hidden,
                position_ids,
                sliding_window_attn_mask,
                full_attn_mask,
                aux_outputs=aux_outputs,
                **kwargs,
            )

        # DFlashBackbone.forward, keeping the routing each layer returns.
        fc_output = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(target_hidden, position_ids)
        routing: list[MoERoutingStats] = []
        hidden = token_embeddings
        for layer_idx, layer in enumerate(self.layers):
            hidden, layer_routing = layer(
                hidden_states=hidden,
                target_hidden=fc_output,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                return_routing=True,
                **kwargs,
            )
            if layer_routing is not None:
                routing.append(layer_routing)

        available: dict[str, Any] = {
            "projected_context": fc_output,
            "moe_routing": tuple(routing),
        }
        aux = {name: available[name] for name in aux_outputs}
        return BackboneOutput(self.norm(hidden), aux)
