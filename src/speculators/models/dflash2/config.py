from typing import Literal

from pydantic import Field, model_validator

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "DFlash2SpeculatorConfig",
]


@SpeculatorModelConfig.register("dflash2")
class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash configuration with local convolutions and a candidate selector."""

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
        ge=1,
        description="Number of causal taps in each local dynamic convolution.",
    )
    conv_group_size: int = Field(
        default=16,
        ge=1,
        description="Number of hidden channels sharing each dynamic kernel.",
    )
    moe_num_experts: int = Field(
        default=0,
        ge=0,
        description=(
            "Routed SwiGLU experts per layer, chosen once per draft block "
            "(0 keeps the dense MLP)."
        ),
    )
    moe_top_k: int = Field(
        default=2,
        ge=1,
        description="Routed experts each draft block uses.",
    )
    moe_expert_intermediate_size: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Intermediate size of each routed expert; when unset, "
            "max(64, intermediate_size // moe_num_experts)."
        ),
    )
    moe_shared_intermediate_size: int = Field(
        default=0,
        ge=0,
        description="Intermediate size of an always-on shared expert (0 disables it).",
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

    @model_validator(mode="after")
    def _resolve_block_moe(self) -> "DFlash2SpeculatorConfig":
        if self.moe_num_experts == 0:
            if self.moe_expert_intermediate_size or self.moe_shared_intermediate_size:
                raise ValueError("MoE expert sizes require moe_num_experts > 0.")
            return self
        if self.moe_top_k > self.moe_num_experts:
            raise ValueError(
                f"moe_top_k ({self.moe_top_k}) cannot exceed "
                f"moe_num_experts ({self.moe_num_experts})."
            )
        if self.moe_expert_intermediate_size is None:
            # Write the default into the config so exported checkpoints are explicit.
            self.moe_expert_intermediate_size = max(
                64,
                self.transformer_layer_config.intermediate_size // self.moe_num_experts,
            )
        return self
