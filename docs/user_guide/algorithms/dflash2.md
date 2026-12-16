# DFlash2

DFlash2 extends [DFlash](dflash.md) with local dynamic convolutions and a candidate selector. The convolution lets neighboring positions exchange local information while the draft block remains parallel. The selector then adds a low-rank, predecessor-conditioned transition score to the draft model's unary token scores.

## How It Works

### Local Convolution

Each draft layer wraps both attention and the MLP with a grouped causal convolution. A projection of the current hidden state produces two dynamic kernels: one for the sublayer input and one for its output. A learned base kernel is shared across positions, while channels in each group share the dynamic component.

Convolution never crosses an anchor-block boundary. This matters during training because Speculators flattens multiple anchored blocks into one token dimension.

### Candidate Selector

The unary draft logits first select `selector_top_k` candidates at each position. The selector scores each transition as

```text
unary(candidate)
  + dot(predecessor_codebook(previous) * hidden_projection(hidden),
        successor_codebook(candidate))
```

Inference starts with the anchor token and then conditions each position on the token selected at the preceding position. This preserves one parallel draft-model forward pass: only the small selector walks the candidate path.

### Block-Routed MoE (Experimental)

`--moe-num-experts` replaces each draft layer's dense MLP with routed SwiGLU experts plus an optional always-on shared expert. The router reads each draft block's anchor slot and picks `--moe-top-k` experts for the whole block, so a block reads only those experts rather than the full MLP. This targets low-batch serving on bandwidth-bound devices, where draft time scales with the weights read per step. A Switch Transformer load-balancing loss, weighted by `--moe-aux-loss-alpha`, keeps the experts in use.

Training runs every expert and zeroes the unselected ones, so it saves no training compute.

## Training Objective

The public DFlash2 implementation specifies inference but does not publish its training objective. The current Speculators implementation is therefore an experimental split objective:

1. The configured DFlash-family compound loss trains the unary logits.
2. A separate hard cross-entropy term trains the selector over the unary top-K candidates while teacher-forcing the previous sequence token. When the target is outside that set, `--selector-miss-policy` controls how the miss is handled: `replace` swaps the weakest unary candidate for the target so the K-way loss remains defined at every position; `strict` (default) leaves the top-K candidates untouched and excludes that position from the selector CE instead, so the selector is only ever trained on candidate sets it can actually see at serving time. The unary loss term is unaffected by this choice. Validation loss uses the same policy; serving and strict validation candidate/path metrics do not.

`--selector-loss-alpha` controls the weight of the second term. Both terms use the configured fixed exponential or D-PACE position weighting. The selector is never trained against a full-vocabulary corrected distribution, matching the candidate set it can rerank at serving time.

Validation reports clearly separated unary candidate recall and target mass, teacher-forced selector accuracy, and an actual greedy self-conditioned path. The path begins at the verified anchor and feeds each selected token to the next edge score. Its per-position accuracy is conditioned on the earlier path being correct. The accepted-length metrics include the verified anchor and report both the realized selector path and the oracle unary-top-K path.

DFlash2 currently requires the full verifier vocabulary. Pruned draft vocabularies are rejected because current serving implementations select candidates before any draft-to-target vocabulary mapping.

This experimental implementation directly trains full-vocabulary predecessor and successor codebooks. That is an expanded free-codebook parameterization: the public checkpoint format contains materialized codebooks, but the public sources do not disclose whether those tensors were free parameters during training. In particular, this prototype should not be interpreted as reproducing the selector parameter count reported in the DFlash2 blog.

## Key Parameters

| Parameter                        |  Default | Description                                        |
| -------------------------------- | -------: | -------------------------------------------------- |
| `--conv-kernel-size`             |        2 | Number of causal convolution taps                  |
| `--conv-group-size`              |       16 | Hidden channels sharing a dynamic kernel           |
| `--moe-num-experts`              |        0 | Routed experts per layer (`0` keeps the dense MLP) |
| `--moe-top-k`                    |        2 | Experts each draft block uses                      |
| `--moe-expert-intermediate-size` |     auto | Intermediate size of each routed expert            |
| `--moe-shared-intermediate-size` |        0 | Shared expert intermediate size (`0` disables it)  |
| `--moe-aux-loss-alpha`           |     0.01 | Weight of the load-balancing loss                  |
| `--selector-rank`                |      256 | Rank of the transition factorization               |
| `--selector-top-k`               |       16 | Unary candidates reranked per position             |
| `--selector-loss-alpha`          |      1.0 | Weight of the selector K-way CE term               |
| `--selector-miss-policy`         | `strict` | Gold-miss handling: `replace` or `strict`          |

All [DFlash](dflash.md) backbone parameters also apply. DFlash2 defaults to five draft layers, block size 8, `sample_from_anchor: False`, fixed exponential position weighting, and KL divergence loss. Set all shared knobs explicitly when comparing it with another algorithm.

To train your own, see `examples/train/dflash2_qwen3_8b_ultrachat_online_5k.sh`.

## Serving

Checkpoints emitted here follow the public Z Lab weight contract but use a speculators config. They can be served in vLLM using `vllm serve ./checkpoint`.

vLLM cannot serve Block-MoE checkpoints yet: its DFlash2 loader rejects the expert weights.

## Research and Implementation Reference

The architecture follows Z Lab's [DFlash2 implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) and the [DFlash2 technical blog](https://inco.ai/blog/dflash2/). The pinned source revision defines the inference architecture and checkpoint contract; the experimental training objective above is specific to this implementation.

## See Also

- [DFlash](dflash.md) -- The block-parallel draft backbone
- [DSpark](dspark.md) -- Adds a Markov head and confidence scheduling
- [Train a Speculator](../tutorials/train.md) -- End-to-end training workflow
