from typing import Literal

from pydantic import Field, model_validator

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "DFlash2SpeculatorConfig",
]


@SpeculatorModelConfig.register("dflash2")
class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash configuration with local convolutions, hybrid layers, and selector."""

    speculators_model_type: Literal["dflash2"] = "dflash2"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["DFlash2DraftModel"],
        description="Model architectures that can load these weights",
    )
    sliding_window_non_causal: bool = Field(
        default=True,
        description="Use bidirectional masking inside sliding-window draft blocks.",
    )
    conv_kernel_size: int = Field(
        default=2,
        ge=0,
        description=(
            "Number of causal taps in each local dynamic convolution "
            "(0 disables per-sublayer dynamic convolutions)."
        ),
    )
    conv_group_size: int = Field(
        default=16,
        ge=1,
        description="Number of hidden channels sharing each dynamic kernel.",
    )
    context_fusion: Literal["fc", "dflare"] = Field(
        default="fc",
        description=(
            "Verifier hidden-state fusion mode: 'fc' uses a dense linear projection; "
            "'dflare' uses per-attention-layer learned softmax mixing and RMSNorm."
        ),
    )
    short_conv_layer_indices: list[int] = Field(
        default_factory=list,
        description=(
            "Draft layer indices (excluding layer 0) that replace attention with "
            "block-isolated bidirectional LFM3 gated ShortConv."
        ),
    )
    short_conv_kernel_size: int = Field(
        default=7,
        ge=1,
        description="Depthwise kernel size for LFM3 gated ShortConv layers.",
    )
    moe_num_experts: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of block-routed SwiGLU experts per layer (0 keeps a dense MLP)."
        ),
    )
    moe_top_k: int = Field(
        default=2,
        ge=1,
        description="Number of routed experts selected once per draft block.",
    )
    moe_expert_intermediate_size: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Intermediate size per routed expert "
            "(defaults to max(64, intermediate_size // moe_num_experts))."
        ),
    )
    moe_shared_intermediate_size: int = Field(
        default=0,
        ge=0,
        description=(
            "Intermediate size of an always-on shared SwiGLU expert alongside "
            "block-routed experts (0 disables the shared expert)."
        ),
    )
    selector_rank: int = Field(
        default=256,
        ge=1,
        description="Rank of the candidate selector factorization.",
    )
    selector_top_k: int = Field(
        default=16,
        ge=1,
        description="Number of unary candidates reranked during inference.",
    )

    @property
    def uses_hybrid_backbone(self) -> bool:
        """Whether any non-default hybrid DFlash2 backbone option is active."""
        return bool(
            self.context_fusion != "fc"
            or self.short_conv_layer_indices
            or self.conv_kernel_size == 0
            or self.moe_num_experts > 0
        )

    @model_validator(mode="after")
    def _validate_short_conv_layers(self) -> "DFlash2SpeculatorConfig":
        if not self.short_conv_layer_indices:
            return self
        num_layers = self.transformer_layer_config.num_hidden_layers
        if len(set(self.short_conv_layer_indices)) != len(
            self.short_conv_layer_indices
        ):
            raise ValueError(
                "short_conv_layer_indices must not contain duplicate layer ids, "
                f"got {self.short_conv_layer_indices}."
            )
        if 0 in self.short_conv_layer_indices:
            raise ValueError(
                "Layer 0 cannot be in short_conv_layer_indices: DFlash2 query "
                "blocks start as [anchor, MASK, ...] and require an attention "
                "layer at index 0 to inject verifier context K/V."
            )
        invalid = [
            idx for idx in self.short_conv_layer_indices if idx < 0 or idx >= num_layers
        ]
        if invalid:
            raise ValueError(
                "short_conv_layer_indices must be in [1, num_hidden_layers) "
                f"(num_hidden_layers={num_layers}), got {invalid}."
            )
        return self

    @model_validator(mode="after")
    def _validate_hybrid_drafter_options(self) -> "DFlash2SpeculatorConfig":

        if (
            self.context_fusion == "dflare"
            and self.target_hidden_size is not None
            and self.target_hidden_size != self.transformer_layer_config.hidden_size
        ):
            raise ValueError(
                "context_fusion='dflare' requires matching target and draft "
                f"hidden_size, got target_hidden_size={self.target_hidden_size} "
                f"and hidden_size={self.transformer_layer_config.hidden_size}."
            )

        if self.moe_num_experts > 0:
            if self.moe_top_k > self.moe_num_experts:
                raise ValueError(
                    f"moe_top_k ({self.moe_top_k}) cannot exceed "
                    f"moe_num_experts ({self.moe_num_experts})."
                )
        else:
            if self.moe_expert_intermediate_size is not None:
                raise ValueError(
                    "moe_expert_intermediate_size requires moe_num_experts > 0."
                )
            if self.moe_shared_intermediate_size > 0:
                raise ValueError(
                    "moe_shared_intermediate_size requires moe_num_experts > 0."
                )

        if self.uses_hybrid_backbone and self.architectures == ["DFlash2DraftModel"]:
            # Prevent stock vLLM DFlash2DraftModel from attempting a partial weight
            # load against hybrid DFlare / ShortConv / Block-MoE checkpoints.
            self.architectures = ["DFlash2HybridDraftModel"]

        return self
