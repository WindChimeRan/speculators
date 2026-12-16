# Small-Model DFlash2 Drafter Architecture (LFM3 x Inkling-2 Hybrid) and GB10 Simulation

This document specifies the **LFM3 x Inkling-2 hybrid DFlash2 drafter architecture** for small target models (`0.8B-4B`), why each mechanism was selected or rejected for **NVIDIA GB10** inference (trained on **NVIDIA B300**), the exact training/checkpoint contracts in `speculators`, and the measured GB10 benchmark results.

______________________________________________________________________

## 1. Motivation: Why Mainstream Qwen3-SWA DFlash2 Bottlenecks Small Targets on GB10

For 27B-500B target models, a 3-5 layer (`170M-270M` parameter) Qwen3-SWA DFlash2 drafter takes `< 3%` of target verification latency. For **small target models (`0.8B-4B`, `D = 1024-2560`)** deployed on **NVIDIA GB10** (DGX Spark, Blackwell SM121, 48 SMs, 24 MB L2 cache, ~240 GB/s LPDDR5X bandwidth), the target model itself verifies an 8-token block (`1` anchor + `7` draft tokens at `S = 4096`) in **16-41 ms**:

### Measured GB10 Small Target Baselines (`vllm bench forward`, One-Shot CUDA Graphs)

| Target Model                                        | Total (Active) Params | `decode` (`B=1 @ 4K`) | `verify8` (`B=1, Q=8 @ 4K`) | `decode` (`B=4 @ 4K`) | `verify8` (`B=4, Q=8 @ 4K`) | `decode` (`B=16 @ 4K`) | `decode` (`B=1 @ 32K`) |
| --------------------------------------------------- | --------------------- | --------------------: | --------------------------: | --------------------: | --------------------------: | ---------------------: | ---------------------: |
| **LFM3-1.7B** (`13 Conv + 5 SWA + 6 Full`)          | 1.73B (1.73B)         |             18,019 us |               **16,165 us** |             16,515 us |                   17,237 us |          **19,471 us** |          **19,511 us** |
| **Qwen3-1.7B** (`28 Full GQA`)                      | 1.72B (1.72B)         |             21,258 us |               **17,827 us** |             23,372 us |                   23,975 us |              51,350 us |              36,955 us |
| **Inkling-2-Mini** (`24L -> 48 Looped Visits, MoE`) | 26.4B (3.5B)          |             25,649 us |               **27,885 us** |             31,404 us |                   35,687 us |              49,436 us |              31,042 us |
| **Qwen3-4B** (`36 Full GQA`)                        | 4.02B (4.02B)         |             49,658 us |               **41,023 us** |             49,481 us |                   52,850 us |              84,520 us |              69,663 us |

### Measured `vllm bench forward` Mainstream DFlash2 Overhead (`Qwen3-1.7B`, `V = 151,936`)

| Workload (`S = 4096, Q = 8`) | Target Verify + Rejection Sampler | `+ DFlash2 3L` (Qwen3-SWA) | **3L Drafter Overhead** | `+ DFlash2 5L` (Qwen3-SWA) | **5L Drafter Overhead** |
| ---------------------------- | --------------------------------: | -------------------------: | ----------------------: | -------------------------: | ----------------------: |
| **`B=1` (`1*8@4096:7`)**     |                       20,984.2 us |                25,860.2 us | **+4,876.0 us (23.2%)** |                28,295.4 us | **+7,311.2 us (34.8%)** |
| **`B=4` (`4*8@4096:7`)**     |                       28,500.7 us |                33,524.8 us | **+5,024.0 us (17.6%)** |                35,142.9 us | **+6,642.2 us (23.3%)** |

On GB10 (~240 GB/s LPDDR5X), streaming a 3-layer (`336 MB` BF16) or 5-layer (`537 MB` BF16) dense Qwen3-SWA trunk plus an unquantized `lm_head` consumes **23%-35% of target verification time**, directly eroding net speculative decoding speedup:

```text
Speedup(EAL) = EAL * T_target_decode / (T_target_verify(Q) + T_draft_e2e)
```

Reducing `T_draft_e2e` on GB10 without sacrificing expected acceptance length (`EAL`) requires attacking **active weight bytes streamed from LPDDR5X**, **context-projection GEMM bytes**, and **draft KV-cache / paged-attention launches** simultaneously.

______________________________________________________________________

## 2. Architecture Design: What Changed and Why It Preserves EAL

`DFlash2SpeculatorConfig` and `DFlash2DraftModel` implement three orthogonal, composable levers (all defaulting to stock DFlash2 when unset) while retaining DFlash2's parallel `CandidateSelector`.

### 2.1 Hybrid SWA + LFM3 Bidirectional Gated ShortConv (`--short-conv-layer-indices`, `--short-conv-kernel-size`)

- **Why Layer 0 must remain Non-Causal SWA (`sliding_window=256..512`, `sliding_window_non_causal=True`)**: In DFlash2, each draft block query enters Layer 0 as `[embed(anchor), embed(MASK), ..., embed(MASK)]`. Verifier hidden states are injected **only** as Context K/V inside Attention (`Qwen3DFlashAttention`). A pure ShortConv stack cannot attend to verifier context, so `DFlash2SpeculatorConfig` enforces `0 not in short_conv_layer_indices`.

  - Recommended 3-layer stack: `[SWA, ShortConv, ShortConv]` (`--num-layers 3 --sliding-window 256 --short-conv-layer-indices 1 2`)
  - Recommended 4-layer stack: `[SWA, ShortConv, SWA, ShortConv]` (`--num-layers 4 --sliding-window 256 --short-conv-layer-indices 1 3`)
  - Recommended 5-layer stack: `[SWA, ShortConv, SWA, ShortConv, ShortConv]` (`--num-layers 5 --sliding-window 256 --short-conv-layer-indices 1 3 4`)

- **What `LFM3ShortConvDFlash2DecoderLayer` computes**: Once Layer 0 SWA has written verifier context into all `block_size` draft slots, subsequent `ShortConv` layers perform fast intra-block bidirectional token mixing with **zero KV cache, zero RoPE/QK-norm, and zero paged-attention launches**:

  1. `[B_gate, C_gate, X_val] = in_proj(RMSNorm(H))` (`D -> 3D`, bias-free)
  2. Pre-gate: `U = B_gate * X_val`
  3. **Block-isolated symmetric depthwise `K=7` convolution**: `U` is reshaped to `[num_blocks, D, block_size]` (each draft block is an independent batch row), zero-padded symmetrically by `((K - 1) // 2, K // 2)`, and convolved channel-wise (`groups=D`).
     - *Training invariant*: Because `speculators` packs `max_anchors` sampled blocks contiguously into `[1, max_anchors * block_size, D]`, reshaping to `[num_blocks, D, block_size]` guarantees **zero cross-block leakage** during parallel B300 training while allowing mask slots `[0..block_size-1]` to mix bidirectionally inside each block.
  4. Post-gate and projection: `H_out = H + out_proj(C_gate * V)` (`D -> D`, bias-free).
  5. Drop LFM3's pretraining sandwich norms (`post_op_norm`, `post_ffn_norm`) and DFlash2's redundant 2-tap `attention_conv` (`--conv-kernel-size 0` disables dynamic sublayer convs completely, cutting trunk kernel count from `60` to `31-43` at 3L).

### 2.2 Per-Attention-Layer `DFlare` Context Mixing (`--context-fusion dflare`)

- **Why**: Stock DFlash2 concatenates `M` verifier auxiliary hidden states and runs a dense `fc` GEMM (`[M * D -> D]`). At `D = 2048, M = 4`, `fc.weight` alone is `16.8M` parameters (`33.6 MB` in BF16 — larger than GB10's entire `24 MB` L2 cache!) and costs `216.2 us` at `B = 1`.

- **What `DFlareContextMixer` computes**: When `D_draft == D_target`, each attention decoder layer `l` owns a 1D learnable logit vector `mix_logits` (`z_l in R^M`, initialized to zeros for uniform `1/M` mixing) and its own `Qwen3RMSNorm`:

  ```text
  alpha_l = softmax(float32(z_l))
  context_l = RMSNorm_l(sum_{m=0}^{M-1} alpha_{l, m} * H_verifier[:, :, m, :])
  ```

  - Cuts GB10 context fusion latency by **`8.1x`** (`216.2 us -> 26.6 us` at `B = 1`), removes `16.8M-32.8M` parameters from `fc`, and allows Layer 0 vs. mid-stack SWA layers (in 4L/5L hybrids) to learn distinct depth mixtures over early vs. final verifier features.
  - Only attention layers instantiate `context_mixer`; `ShortConv` layers have no `context_mixer`, preventing unused-parameter errors under DDP/FSDP2.

### 2.3 `1 Shared + Top-k Block-Routed Sparse MoE` FFN (`--moe-num-experts`, `--moe-top-k`, `--moe-shared-intermediate-size`)

- **Why standard Token-Routed MoE underperforms in DFlash2**: In parallel block drafting, `Q = 8` tokens are evaluated simultaneously per request. Under independent per-token Top-2 routing across `E = 16` experts, `8` draws hit the **Parallel-Block Coupon-Collector Penalty**:

  ```text
  E_active = sum_{e=1}^{E} (1 - (1 - p_e)^(B * Q))
  ```

  Even at `B = 1` (`8` tokens), token-routed `E=16, K=2` loads **~54% of all experts** from LPDDR5X (vs. `12.5%` nominal) and >85% at `B >= 4`, while paying `fused_moe` token-sorting and scatter/gather kernel overhead.

- **What `BlockRoutedMoEMLP` computes**:

  1. **Anchor/Block-Coalesced Routing**: Input `[1, num_blocks * block_size, D]` is reshaped to `blocks` of shape `[num_blocks, block_size, D]`. The router scores **only slot 0 (`blocks[:, 0, :]`)** once per block (`router: D -> E`). Because Layer 0's SWA runs *before* Layer 0's FFN, slot 0 already carries both the verified anchor token and attended verifier context.
  2. **Coalesced Block Execution**: All `block_size` tokens in block `m` share the block's `top_k` selected experts (`topk_weights` renormalized across `top_k` when `top_k > 1`, or raw `topk_probs` when `top_k == 1` so router task-loss gradients remain non-zero). At GB10 inference, each `(request, k)` pair executes a dense coalesced `[block_size, D]` Blackwell Tensor Core MMA tile with zero token permutation (`2.75x-3.21x` faster trunk at `B = 1`).
  3. **Optional Shared Expert (`--moe-shared-intermediate-size > 0`) for EAL Preservation**: Following DeepSeek-MoE / Inkling-2, adding 1 always-on `shared_expert` (`Qwen3MLP`) alongside `E` block-routed experts ensures universal token transitions (syntax, whitespace, punctuation) always have dedicated dense capacity, while routed experts specialize by block regime (code, math, JSON, prose) at equal total parameter count.
  4. **B300 Training Stability (Load Balancing, `torch.compile`, DDP/FSDP2, Muon)**:
     - Switch-style load-balancing loss `E * sum_e (f_e * p_e)` is computed strictly over **valid (`loss_mask > 0`) blocks** (ignoring padded dummy anchors) and scaled by `unary.token_count` so `--moe-aux-loss-alpha 0.01` maintains a consistent 1% relative weight under `Trainer`'s `total_seq_len * gradient_accumulation_steps` loss denominator.
     - Expert weights are stored as standard 2D `Qwen3MLP` `nn.Linear` matrices (`experts.{e}.{gate_proj,up_proj,down_proj}.weight`), so **Muon** (`--optimizer muon --muon-fsdp-whole-matrix`) orthogonalizes every 2D expert matrix while `split_named_params_for_muon` routes `router.weight`, `context_mixer.mix_logits`, `short_conv.conv.weight`, norms, and `CandidateSelector` codebooks to **AdamW**.

### 2.4 Mechanisms Tested and Rejected for GB10

| Mechanism                                     | GB10 Result                                             | Reason for Rejection                                                                                                                                                                                       |
| --------------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Inkling-2 DSpark `rnn_hidden` Markov Head** | `6,561.8 us` E2E vs. `4,029.4 us` (`CandidateSelector`) | 7 sequential `[V, 256]` logit-bias steps add `+2,440 us` on GB10 vs. `34.6 us` for DFlash2's parallel Top-16 `CandidateSelector`.                                                                          |
| **Inkling-2 `3x` Looped Core at `D >= 1536`** | `2,864.2 us` (`0.60x`, slower than baseline!)           | At `D = 2048`, 1 physical layer is `96.5 MB` BF16 (`> 24 MB` GB10 L2), thrashing LPDDR5X on every loop visit. Looping only wins on GB10 when 1 layer `< 22 MB` (`D <= 1024`, `1.21x-1.26x` at 1/3 params). |
| **LFM3 Sandwich Norms & Attention Gate**      | `1,608.7 us` (49 kernels) vs. `1,527.8 us` (32 kernels) | Pretraining stabilization norms (`post_op_norm`, `post_ffn_norm`) are unnecessary for 3-5L distillation and add `+17-28` serial kernel launches.                                                           |

______________________________________________________________________

## 3. Measured GB10 Simulation Benchmark Results

All drafter trunk numbers below are **Cold-L2 one-shot CUDA-graph medians** on NVIDIA GB10 (64 MB L2 flush executed immediately before every graph replay to match post-verifier cache state) at `S = 4096`, `block_size = 8` (`1` anchor + `7` draft tokens), `M = 4` verifier hidden layers, BF16 unless noted. Reproduce directly via `python scripts/dflash2_gb10_drafter_sim.py`.

### 3.1 `D = 2048` (`~1.7B` Target Tier: `Qwen3-1.7B` / `LFM3-1.7B`)

#### 3-Layer Iso-Parameter Comparison (`~165M` Trunk Parameters)

| Architecture                                                                       | Trunk Params | Active Weights (`B=1`) | Trunk Kernels | Context Fusion (`B=1`) | Trunk `B=1` (us) | Trunk `B=4` (us) | Trunk `B=16` (us) | Speedup vs. Stock (`B=1` / `B=16`) |
| ---------------------------------------------------------------------------------- | -----------: | ---------------------: | ------------: | ---------------------: | ---------------: | ---------------: | ----------------: | ---------------------------------- |
| `qwen3_swa_stock` (`3x SWA-1024 + FC + DynConv`)                                   |       167.8M |               335.7 MB |            60 |               216.2 us |          1,717.1 |          1,856.5 |           2,456.6 | `1.00x` / `1.00x`                  |
| `qwen3_swa_opt` (Fused Conv+Norm)                                                  |       167.8M |               335.7 MB |            48 |               208.1 us |          1,666.2 |          1,846.3 |           2,445.3 | `1.03x` / `1.00x`                  |
| `lfm3_hybrid_fast` (`1x SWA-256 + 2x BiShortConv + FC`)                            |       168.2M |               336.4 MB |            32 |               172.0 us |          1,527.8 |          1,660.9 |           1,885.2 | `1.12x` / `1.30x`                  |
| **`hybrid_lfm3_dflare_dense`** (`DFlare + 1x SWA + 2x BiShortConv`)                |       157.3M |               314.7 MB |        **31** |            **26.1 us** |      **1,466.4** |      **1,568.9** |           1,982.6 | **`1.17x` / `1.24x`**              |
| `inkling2_moe_token_e16k2` (`DFlare + 3x SWA + Token-MoE`)                         |       163.7M |               183.3 MB |            56 |                63.6 us |          1,120.3 |          1,659.9 |           2,533.5 | `1.53x` / `0.97x`                  |
| **`inkling2_moe_block_e16k2`** (`DFlare + 3x SWA + Block-MoE`)                     |       163.7M |            **96.2 MB** |            47 |                62.5 us |        **611.7** |          1,030.6 |           1,970.2 | **`2.81x` / `1.25x`**              |
| **`hybrid_lfm3_dflare_blockmoe`** (`DFlare + 1x SWA + 2x BiShortConv + Block-MoE`) |       176.3M |           **121.4 MB** |            43 |            **26.6 us** |        **624.7** |        **944.4** |       **1,577.3** | **`2.75x` / `1.56x`**              |
| `inkling2_loop_3p5v_isop` (`3L Phys -> 5 Visits`, Iso-Param)                       |       167.7M |               335.3 MB |            85 |                62.4 us |          2,864.2 |          3,318.1 |           4,299.8 | `0.60x` / `0.57x`                  |

#### 5-Layer Iso-Parameter Comparison (`~268M` Trunk Parameters, `D = 2048`)

| Architecture                                                                  | Trunk Params | Active Weights (`B=1`) | Trunk Kernels | Context Fusion (`B=1`) | Trunk `B=1` (us) | Trunk `B=4` (us) | Trunk `B=16` (us) | Speedup vs. Stock (`B=1` / `B=16`) |
| ----------------------------------------------------------------------------- | -----------: | ---------------------: | ------------: | ---------------------: | ---------------: | ---------------: | ----------------: | ---------------------------------- |
| `qwen3_swa_stock` (`5x SWA-1024 + FC + DynConv`)                              |       268.5M |               537.1 MB |            96 |               248.9 us |          2,772.0 |          3,200.8 |           4,226.1 | `1.00x` / `1.00x`                  |
| **`hybrid_lfm3_dflare_dense`** (`5L DFlare + SWA/BiShortConv`)                |       266.4M |               532.8 MB |        **47** |            **27.6 us** |      **2,393.1** |      **2,754.8** |       **3,246.1** | **`1.16x` / `1.30x`**              |
| `inkling2_moe_token_e16k2` (`5L Token-MoE`)                                   |       272.9M |               305.5 MB |            90 |                97.3 us |          1,815.5 |          2,874.4 |           4,076.5 | `1.53x` / `1.04x`                  |
| **`inkling2_moe_block_e16k2`** (`5L Block-MoE`)                               |       272.9M |           **160.4 MB** |            75 |                96.3 us |      **1,019.9** |      **1,657.0** |           3,523.5 | **`2.72x` / `1.20x`**              |
| **`hybrid_lfm3_dflare_blockmoe`** (`5L DFlare + SWA/BiShortConv + Block-MoE`) |       266.6M |           **202.9 MB** |            67 |            **27.6 us** |      **1,032.2** |      **1,711.3** |       **2,378.1** | **`2.69x` / `1.78x`**              |

### 3.2 Scaling Across Model Widths (`D = 1024` ~0.8B up to `D = 5120` ~27B)

| Width & Depth                              | `qwen3_swa_stock` (`B=1` / `B=4` or `16`) | `hybrid_lfm3_dflare_dense` (`B=1` / `B=4` or `16`) |        `inkling2_moe_block` (`B=1` / `B=4`) |       `hybrid_lfm3_dflare_blockmoe` (`B=1` / `B=4` or `16`) |
| ------------------------------------------ | ----------------------------------------: | -------------------------------------------------: | ------------------------------------------: | ----------------------------------------------------------: |
| **`D = 1024, 3L`** (~50M, ~0.8B)           |               642.2 / 1,242.1 us (`B=16`) |             **425.0 / 575.0 us (`1.51x / 2.16x`)** |                                           — |                      **260.2 / 582.7 us (`2.47x / 2.13x`)** |
| **`D = 1024, 5L`** (~80M, ~0.8B)           |             1,040.5 / 2,014.9 us (`B=16`) |             **681.1 / 901.1 us (`1.53x / 2.24x`)** |                                           — |                      **407.6 / 923.6 us (`2.55x / 2.18x`)** |
| **`D = 2560, 3L`** (~295M, ~4B)            |             3,099.0 / 4,074.7 us (`B=16`) |         **2,545.6 / 3,171.3 us (`1.22x / 1.28x`)** |                   914.0 us (`3.39x`, `B=1`) |                    **964.6 / 2,983.0 us (`3.21x / 1.37x`)** |
| **`D = 2560, 5L`** (~475M, ~4B)            |             4,898.8 / 6,782.1 us (`B=16`) |         **4,362.0 / 5,148.1 us (`1.12x / 1.32x`)** |                                           — |                  **1,587.3 / 4,702.2 us (`3.09x / 1.44x`)** |
| **`D = 4096, 3L`** (~630M, `Qwen3-8B`)     |              6,969.4 / 7,707.6 us (`B=4`) |             6,082.5 / 6,374.3 us (`1.15x / 1.21x`) |  **2,458.8 / 4,026.3 us (`2.83x / 1.91x`)** | **2,509.6 / 3,721.4 us (`2.07x` @ `B=4`, `2.78x` @ `B=1`)** |
| **`D = 4096, 5L`** (~1.04B, `Qwen3-8B`)    |            11,931.5 / 13,364.4 us (`B=4`) |           11,055.3 / 11,556.9 us (`1.08x / 1.16x`) |  **3,952.8 / 6,702.9 us (`3.02x / 1.99x`)** |                  **4,290.0 / 6,268.0 us (`2.78x / 2.13x`)** |
| **`D = 5120, 3L`** (~980M, `Qwen3.8-27B`)  |            11,341.7 / 12,878.8 us (`B=4`) |           10,305.6 / 11,137.0 us (`1.10x / 1.16x`) |  **3,362.8 / 5,887.9 us (`3.37x / 2.19x`)** |                  **3,631.0 / 5,772.4 us (`3.12x / 2.23x`)** |
| **`D = 5120, 5L`** (~1.62B, `Qwen3.8-27B`) |            17,362.3 / 19,535.8 us (`B=4`) |           16,442.8 / 17,483.7 us (`1.06x / 1.12x`) | **5,494.6 / 10,886.1 us (`3.16x / 1.79x`)** |                 **6,156.6 / 10,600.4 us (`2.82x / 1.84x`)** |

**Amdahl's Law & EAL-Tolerance Note:**

- On *unquantized BF16* `Qwen3-1.7B` (`21.0 ms` verify + `2.4 ms` BF16 152K `lm_head`), saving `1.1 ms` on the 3L trunk is only **`~4.3%` of total step time**, so any lever that drops EAL by `> 4%` loses net throughput.
- On **quantized targets (`NVFP4` / `FP8` / `AWQ`)** or small-active MoEs (`Inkling-2-Mini` `27.9 ms` verify, `Qwen3-8B-NVFP4` `~24 ms` verify saving `7.6 ms` at 5L, `Qwen3.8-27B-NVFP4` `~70 ms` verify saving `11.2 ms` at 5L), the trunk savings represent **`10%-22%` of total step time**.
- Crucially, at `B = 1`, **`inkling2_moe_block` (`L x SWA-1024 + Block-MoE`, keeping verifier cross-attention on every layer)** matches or slightly beats `hybrid_lfm3_dflare_blockmoe` (`612 vs. 625 us` at `D=2048`, `3,953 vs. 4,290 us` at `D=4096 5L`) while avoiding the EAL risk of `ShortConv` layers not reading `target_hidden`. Always ablate **one lever at a time** on B300 before combining them.

### 3.3 Key Hardware Ablations on GB10

1. **Token-Routed vs. Block-Routed MoE Granularity (`D = 2048, 3L` Iso-Param)**:

   - `E=8, K=2`: Token-Routed `1,266.8 us` vs. **Block-Routed `754.8 us`** (`B=1`)
   - `E=16, K=2`: Token-Routed `1,126.9 us` vs. **Block-Routed `620.0 us`** (`B=1`), `1,684.5 vs. 1,006.6 us` (`B=4`)
   - `E=32, K=2`: Token-Routed `902.9 us` vs. **Block-Routed `549.4 us`** (`B=1`, **`3.13x` faster than stock Qwen3-SWA**), `1,444.4 vs. 808.1 us` (`B=4`)

2. **Blackwell Native FP8 (`torch._scaled_mm` E4M3, `D = 2048, 3L` Dense)**:

   - `B=2`: Qwen3-SWA FP8 `997.4 us` vs. **`hybrid_lfm3_dflare_dense` FP8 `805.1 us` (`1.24x`)**
   - `B=8`: Qwen3-SWA FP8 `1,261.9 us` vs. **`hybrid_lfm3_dflare_dense` FP8 `897.0 us` (`1.41x`)**
   - `B=16`: Qwen3-SWA FP8 `1,648.5 us` vs. **`hybrid_lfm3_dflare_dense` FP8 `1,045.3 us` (`1.58x`)**

3. **Long-Context SWA Window Scaling (`D = 2048, 5L, B = 8`)**:

   - At `S = 8,192`: `5x SWA-4096` = `4,614.1 us`, `5x SWA-1024` = `3,362.6 us`, **`1x SWA-256 + 4x BiShortConv` = `2,820.9 us` (`1.64x` faster, remaining flat at `2,885.5 us` at `S = 32,768`)**.

4. **Shared LM-Head Amdahl's Law & `block_size = 16` Tensor Core Freebie (`D = 2048, 3L, B = 1`)**:

   - An unquantized `128K x 2048` BF16 `lm_head` costs `2,335-2,427 us` alone on GB10 (exceeding the `624.7 us` hybrid Block-MoE trunk by `3.8x`). Note that `DFlash2DraftModel` currently trains against the full verifier vocabulary (`CandidateSelector` indexes full verifier IDs); for GB10 deployment, quantizing the shared verifier/draft `lm_head` to FP8/NVFP4 (or adding `d2t` pruned-vocab remapping in `CandidateSelector`, measured at `629 us` for `32K` -> `1,265 us` full E2E = **`3.23x` E2E speedup**) unlocks the full trunk speedup end-to-end.
   - Because Blackwell Tensor Core `mma` minimum M-tile is `BM = 16`, increasing `block_size` from `8` (`7` draft tokens) to `16` (`15` draft tokens) adds only **`+2.2%`** `B = 1` trunk latency (`635.4 -> 649.3 us`).

______________________________________________________________________

## 4. B300 Ablation Matrix and Checkpoint Contract

### 4.1 Recommended 1-Lever-at-a-Time B300 Ablation Matrix

Because `speculators` logs realized greedy `CandidateSelector` accepted length (`eal`) on held-out validation batches directly during training, validate each architectural lever **independently** against a matched stock DFlash2 baseline (identical data, seed, steps, and LR) and retain only levers whose relative EAL delta is smaller than their GB10 step-time savings:

| Run        | Lever Under Test                 | Diff vs. Run 0 CLI Flags                                                                                     | Why This Order                                                                                                                               |
| ---------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Run 0**  | **Stock DFlash2 Baseline**       | `--num-layers 3 --sliding-window 1024 --conv-kernel-size 2 --context-fusion fc --moe-num-experts 0`          | Ground-truth validation `eal` reference                                                                                                      |
| **Run 1a** | **Block-MoE Only (Iso-Param)**   | `+ --moe-num-experts 16 --moe-top-k 2 --moe-expert-intermediate-size 360 --moe-shared-intermediate-size 384` | Keeps `fc` + `SWA-1024` verifier K/V on **every** layer while capturing `~2.8x` GB10 trunk speedup                                           |
| **Run 1b** | **Block-MoE Only (2x Capacity)** | `+ --moe-num-experts 16 --moe-top-k 2 --moe-expert-intermediate-size 768 --moe-shared-intermediate-size 768` | GB10 has 128 GB RAM; `2x` total capacity still streams `2.7x` fewer FFN bytes than dense (`~2.0x` faster trunk) and can boost `eal`          |
| **Run 2**  | **`DFlare` Context Only**        | `+ --context-fusion dflare`                                                                                  | Measures exact `eal` cost of replacing channel-mixing `fc` with per-layer scalar mixing (`0.19 ms` saved at `D=2048`, `~1.0 ms` at `D=5120`) |
| **Run 3**  | **`ShortConv` Hybrid Only**      | `+ --sliding-window 256 --short-conv-layer-indices 1 2 --conv-kernel-size 0`                                 | Measures `eal` impact of restricting verifier K/V attention to Layer 0 (`B >= 8` / `32K` optimization)                                       |
| **Run 4**  | **Combined Winning Levers**      | Combine only levers from Runs 1-3 that meet the EAL threshold                                                | Final checkpoint candidate for companion vLLM GB10 serving                                                                                   |

#### Baseline Template Command (Run 0 -> Add One Row's Flags Above)

```bash
torchrun --standalone --nproc_per_node=8 -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-1.7B \
  --speculator-type dflash2 \
  --data-path ./data/qwen3_1p7b_regen \
  --save-path ./checkpoints/qwen3_1p7b_dflash2_run0_baseline \
  --num-layers 3 \
  --sliding-window 1024 \
  --conv-kernel-size 2 \
  --context-fusion fc \
  --block-size 8 \
  --max-anchors 3072 \
  --total-seq-len 8192 \
  --optimizer muon \
  --muon-fsdp-whole-matrix \
  --fsdp-shard \
  --lr 3e-4 \
  --epochs 10
```

*(For `Qwen3-4B` / `D = 2560, I = 9728`, iso-param Run 1a uses `--moe-expert-intermediate-size 576 --moe-shared-intermediate-size 512`; for `Qwen3-8B` / `D = 4096, I = 12288`, `--moe-expert-intermediate-size 720 --moe-shared-intermediate-size 768`; for `Qwen3.8-27B` / `D = 5120, I = 17408`, `--moe-expert-intermediate-size 1024 --moe-shared-intermediate-size 1024` with `--block-size 8` for ReplaySSM compatibility.)*

### 4.2 Exported Checkpoint Weight Contract (`model.safetensors` & `config.json`)

When any non-default hybrid option is active (`uses_hybrid_backbone == True`), `DFlash2SpeculatorConfig` exports `"architectures": ["DFlash2HybridDraftModel"]` (while keeping `"speculators_model_type": "dflash2"` for seamless `speculators --from-pretrained` reload) so stock vLLM 0.34 fails fast with a clear unsupported-architecture message rather than attempting a mismatched `DFlash2DraftModel` weight load. Stock configs keep `"architectures": ["DFlash2DraftModel"]`.

`DFlash2DraftModel.save_pretrained` strips the internal `backbone.` prefix so checkpoints export flat decoder layer keys:

- **Attention layers (`i not in short_conv_layer_indices`)**:
  - `layers.{i}.context_mixer.mix_logits` (`[num_target_layers]`, when `context_fusion="dflare"`)
  - `layers.{i}.context_mixer.norm.weight` (`[D]`, when `context_fusion="dflare"`)
  - `layers.{i}.input_layernorm.weight`, `layers.{i}.post_attention_layernorm.weight` (`[D]`)
  - `layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`, `layers.{i}.self_attn.{q_norm,k_norm}.weight`
  - *(only if `conv_kernel_size > 0`)*: `layers.{i}.{attention_conv,mlp_conv}.{base_kernel,kernel_projection.weight}`
- **ShortConv layers (`i in short_conv_layer_indices`)**:
  - `layers.{i}.input_layernorm.weight`, `layers.{i}.post_attention_layernorm.weight` (`[D]`)
  - `layers.{i}.short_conv.in_proj.weight` (`[3 * D, D]`)
  - `layers.{i}.short_conv.conv.weight` (`[D, 1, K]`)
  - `layers.{i}.short_conv.out_proj.weight` (`[D, D]`)
- **FFN (`moe_num_experts == 0` vs. `moe_num_experts > 0`)**:
  - Dense: `layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight`
  - Block-Routed MoE:
    - `layers.{i}.mlp.router.weight` (`[E, D]`)
    - `layers.{i}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight` (`[I_e, D]` / `[D, I_e]`)
    - *(if `moe_shared_intermediate_size > 0`)*: `layers.{i}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight`
- **Top-level**:
  - *(only if `context_fusion == "fc"`)*: `fc.weight` (`[D, M * D]`), `hidden_norm.weight` (`[D]`)
  - `norm.weight` (`[D]`)
  - `candidate_selector.{predecessor_codebook,successor_codebook}` (`[V, R]`), `candidate_selector.hidden_projection.weight` (`[R, D]`)
