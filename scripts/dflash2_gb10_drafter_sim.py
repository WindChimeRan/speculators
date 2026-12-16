"""Standalone GB10 / Blackwell DFlash2 small-model drafter simulation benchmark.

Benchmarks Cold-L2 one-shot CUDA-graph drafting latency across iso-parameter
DFlash2 trunk architectures using pure PyTorch + Triton (no vLLM runtime needed):
  1. qwen3_swa_stock: FC + L x (2-tap DynConv + SWA + 2-tap DynConv + Dense SwiGLU)
  2. hybrid_lfm3_dflare_dense: DFlare + 1x SWA + (L-1)x Bi-ShortConv(7) + Dense SwiGLU
  3. inkling2_moe_token: DFlare + L x (SWA + Token-Routed Sparse MoE)
  4. inkling2_moe_block: DFlare + L x (SWA + Block-Routed Sparse MoE)
  5. hybrid_lfm3_dflare_blockmoe: DFlare + 1x SWA + (L-1)x Bi-ShortConv(7) + Block-MoE

Usage:
  python scripts/dflash2_gb10_drafter_sim.py --widths 2048 --layers 3 --batches 1,4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional

MIN_MMA_TILE_M = 16
MIN_INTER_TILE = 64
WIDE_DIM_THRESHOLD = 512
DEFAULT_L2_FLUSH_BYTES = 64 * 1024 * 1024
ZIPF_EXPONENT = 1.25
FIVE_LAYER_STACK = 5
MID_ATTN_LAYER_IDX = 2
WIDTH_0P8B = 1024
WIDTH_4B = 2560


# ---------------------------------------------------------------------------
# Fused Triton Kernels (DFlare Mix+RMSNorm, LFM3 Bi-ShortConv, Block-Coalesced MoE)
# ---------------------------------------------------------------------------


@triton.jit
def _dflare_mix_rmsnorm_kernel(
    aux_ptr,
    weights_ptr,
    norm_w_ptr,
    out_ptr,
    num_aux: tl.constexpr,
    dim: tl.constexpr,
    eps: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, block_d)
    mask = cols < dim
    acc = tl.zeros((block_d,), dtype=tl.float32)
    base = row * num_aux * dim
    for m in tl.static_range(num_aux):
        alpha = tl.load(weights_ptr + m).to(tl.float32)
        val = tl.load(aux_ptr + base + m * dim + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        acc = tl.fma(alpha, val, acc)
    var = tl.sum(acc * acc, axis=0) / dim
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (acc * tl.rsqrt(var + eps) * nw).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * dim + cols, out, mask=mask)


def fused_dflare_mix_rmsnorm(
    aux_stacked: torch.Tensor,
    mix_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    rows, num_aux, dim = aux_stacked.shape
    weights = torch.softmax(mix_logits, dim=0, dtype=torch.float32)
    out = torch.empty((rows, dim), dtype=aux_stacked.dtype, device=aux_stacked.device)
    block_d = triton.next_power_of_2(dim)
    _dflare_mix_rmsnorm_kernel[(rows,)](
        aux_stacked,
        weights,
        norm_weight,
        out,
        num_aux=num_aux,
        dim=dim,
        eps=eps,
        block_d=block_d,
        num_warps=8,
    )
    return out


@triton.jit
def _lfm3_gated_block_conv_kernel(
    bcx_ptr,
    conv_w_ptr,
    out_ptr,
    stride_bcx_row,
    dim: tl.constexpr,
    block_q: tl.constexpr,
    kernel_size: tl.constexpr,
    elem_block: tl.constexpr,
):
    num_col_blocks = tl.cdiv(dim, elem_block)
    pid = tl.program_id(0).to(tl.int64)
    row = pid // num_col_blocks
    col_blk = pid % num_col_blocks

    cols = col_blk * elem_block + tl.arange(0, elem_block)
    mask = cols < dim

    req = row // block_q
    pos = row % block_q
    req_base_row = req * block_q

    c_gate = tl.load(
        bcx_ptr + row * stride_bcx_row + dim + cols, mask=mask, other=0.0
    ).to(tl.float32)

    acc = tl.zeros((elem_block,), dtype=tl.float32)
    half_k: tl.constexpr = (kernel_size - 1) // 2

    for k in tl.static_range(kernel_size):
        w = tl.load(conv_w_ptr + cols * kernel_size + k, mask=mask, other=0.0).to(
            tl.float32
        )
        src_pos = pos + (k - half_k)
        in_block = (src_pos >= 0) & (src_pos < block_q)
        src_row = req_base_row + tl.minimum(tl.maximum(src_pos, 0), block_q - 1)
        b_val = tl.load(
            bcx_ptr + src_row * stride_bcx_row + cols,
            mask=mask & in_block,
            other=0.0,
        ).to(tl.float32)
        x_val = tl.load(
            bcx_ptr + src_row * stride_bcx_row + 2 * dim + cols,
            mask=mask & in_block,
            other=0.0,
        ).to(tl.float32)
        acc = tl.fma(w, b_val * x_val, acc)

    out = (c_gate * acc).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * dim + cols, out, mask=mask)


def fused_lfm3_gated_block_conv(
    bcx: torch.Tensor,
    conv_weight: torch.Tensor,
    block_q: int,
) -> torch.Tensor:
    rows = bcx.shape[0]
    dim, ksize = conv_weight.shape
    out = torch.empty((rows, dim), dtype=bcx.dtype, device=bcx.device)
    elem_block = 512 if dim >= WIDE_DIM_THRESHOLD else 256
    grid = (rows * triton.cdiv(dim, elem_block),)
    _lfm3_gated_block_conv_kernel[grid](
        bcx,
        conv_weight,
        out,
        bcx.stride(0),
        dim=dim,
        block_q=block_q,
        kernel_size=ksize,
        elem_block=elem_block,
        num_warps=4,
    )
    return out


@triton.jit
def _block_moe_up_swiglu_kernel(
    x_ptr,
    w13_ptr,
    topk_ids_ptr,
    out_ptr,
    block_q: tl.constexpr,
    topk: tl.constexpr,
    hidden: tl.constexpr,
    inter: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_rk = tl.program_id(1).to(tl.int64)
    req = pid_rk // topk
    k_idx = pid_rk % topk

    expert_id = tl.load(topk_ids_ptr + pid_rk).to(tl.int64)
    rows = tl.arange(0, bm)
    row_mask = rows < block_q
    x_base = x_ptr + (req * block_q + rows)[:, None] * hidden

    cols = pid_n * bn + tl.arange(0, bn)
    col_mask = cols < inter

    w_expert_base = w13_ptr + expert_id * (2 * inter * hidden)
    acc_gate = tl.zeros((bm, bn), dtype=tl.float32)
    acc_up = tl.zeros((bm, bn), dtype=tl.float32)

    ks = tl.arange(0, bk)
    for k0 in range(0, hidden, bk):
        k_offs = k0 + ks
        k_mask = k_offs < hidden
        x_tile = tl.load(
            x_base + k_offs[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        wg = tl.load(
            w_expert_base + cols[None, :] * hidden + k_offs[:, None],
            mask=col_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        wu = tl.load(
            w_expert_base + (inter + cols)[None, :] * hidden + k_offs[:, None],
            mask=col_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc_gate = tl.dot(x_tile, wg, acc_gate)
        acc_up = tl.dot(x_tile, wu, acc_up)

    silu = acc_gate * tl.sigmoid(acc_gate)
    act = (silu * acc_up).to(out_ptr.dtype.element_ty)
    out_ptrs = (
        out_ptr
        + ((req * topk + k_idx) * block_q + rows)[:, None] * inter
        + cols[None, :]
    )
    tl.store(out_ptrs, act, mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def _block_moe_down_combine_kernel(
    act_ptr,
    w2_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    out_ptr,
    block_q: tl.constexpr,
    topk: tl.constexpr,
    hidden: tl.constexpr,
    inter: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    pid_n = tl.program_id(0)
    req = tl.program_id(1).to(tl.int64)

    rows = tl.arange(0, bm)
    row_mask = rows < block_q
    cols = pid_n * bn + tl.arange(0, bn)
    col_mask = cols < hidden
    ks = tl.arange(0, bk)

    total = tl.zeros((bm, bn), dtype=tl.float32)
    for k_idx in range(topk):
        expert_id = tl.load(topk_ids_ptr + req * topk + k_idx).to(tl.int64)
        ew = tl.load(topk_w_ptr + req * topk + k_idx).to(tl.float32)
        act_base = act_ptr + ((req * topk + k_idx) * block_q + rows)[:, None] * inter
        w2_base = w2_ptr + expert_id * (hidden * inter)
        acc = tl.zeros((bm, bn), dtype=tl.float32)
        for k0 in range(0, inter, bk):
            k_offs = k0 + ks
            k_mask = k_offs < inter
            a_tile = tl.load(
                act_base + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_tile = tl.load(
                w2_base + cols[None, :] * inter + k_offs[:, None],
                mask=col_mask[None, :] & k_mask[:, None],
                other=0.0,
            )
            acc = tl.dot(a_tile, w_tile, acc)
        total = tl.fma(acc, ew, total)

    out_ptrs = out_ptr + (req * block_q + rows)[:, None] * hidden + cols[None, :]
    tl.store(
        out_ptrs,
        total.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


def run_block_coalesced_moe(
    x: torch.Tensor,
    router_w: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    block_q: int,
    topk: int,
    fixed_topk_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens, hidden = x.shape
    num_reqs = num_tokens // block_q
    inter = w2.shape[2]
    anchor_hidden = x[::block_q].contiguous()
    logits = functional.linear(anchor_hidden, router_w)
    probs = torch.softmax(logits.float(), dim=-1)
    topk_probs, topk_ids = torch.topk(probs, topk, dim=-1)
    if fixed_topk_ids is not None:
        topk_ids = fixed_topk_ids
    topk_weights = (
        topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if topk > 1
        else topk_probs
    )

    bm = max(MIN_MMA_TILE_M, triton.next_power_of_2(block_q))
    bn1 = 64 if inter >= MIN_INTER_TILE else 32
    bk1 = 128 if hidden >= 2 * MIN_INTER_TILE else 64
    act = torch.empty(
        (num_reqs * topk * block_q, inter), dtype=x.dtype, device=x.device
    )
    _block_moe_up_swiglu_kernel[(triton.cdiv(inter, bn1), num_reqs * topk)](
        x,
        w13,
        topk_ids,
        act,
        block_q=block_q,
        topk=topk,
        hidden=hidden,
        inter=inter,
        bm=bm,
        bn=bn1,
        bk=bk1,
        num_warps=4,
    )
    bn2 = 64
    bk2 = 128 if inter >= 2 * MIN_INTER_TILE else 64
    out = torch.empty_like(x)
    _block_moe_down_combine_kernel[(triton.cdiv(hidden, bn2), num_reqs)](
        act,
        w2,
        topk_ids,
        topk_weights,
        out,
        block_q=block_q,
        topk=topk,
        hidden=hidden,
        inter=inter,
        bm=bm,
        bn=bn2,
        bk=bk2,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Reference Verification for Custom Triton Kernels
# ---------------------------------------------------------------------------


def verify_triton_kernels(device: torch.device) -> None:
    torch.manual_seed(0)
    rows, num_aux, dim, block_q, ksize = 16, 4, 256, 8, 7
    aux = torch.randn((rows, num_aux, dim), device=device, dtype=torch.bfloat16)
    mix_logits = torch.randn((num_aux,), device=device, dtype=torch.float32)
    norm_w = torch.ones((dim,), device=device, dtype=torch.bfloat16)
    actual_dflare = fused_dflare_mix_rmsnorm(aux, mix_logits, norm_w)
    alpha = torch.softmax(mix_logits, dim=0)
    mixed = (aux.float() * alpha.view(1, num_aux, 1)).sum(dim=1)
    ref_dflare = (
        mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ).to(torch.bfloat16) * norm_w
    torch.testing.assert_close(actual_dflare, ref_dflare, rtol=2e-2, atol=2e-2)

    bcx = torch.randn((rows, 3 * dim), device=device, dtype=torch.bfloat16)
    conv_w = torch.randn((dim, ksize), device=device, dtype=torch.bfloat16)
    actual_conv = fused_lfm3_gated_block_conv(bcx, conv_w, block_q)
    b_g, c_g, x_v = bcx.float().chunk(3, dim=-1)
    bx = (b_g * x_v).view(-1, block_q, dim).transpose(1, 2)
    padded = functional.pad(bx, ((ksize - 1) // 2, ksize // 2))
    conv_ref = functional.conv1d(padded, conv_w.float().unsqueeze(1), groups=dim)
    ref_conv = (c_g * conv_ref.transpose(1, 2).reshape(-1, dim)).to(torch.bfloat16)
    torch.testing.assert_close(actual_conv, ref_conv, rtol=2e-2, atol=2e-2)

    num_experts, topk, inter = 8, 2, 128
    x = torch.randn((rows, dim), device=device, dtype=torch.bfloat16) * 0.2
    router_w = torch.randn((num_experts, dim), device=device, dtype=torch.bfloat16)
    w13 = (
        torch.randn((num_experts, 2 * inter, dim), device=device, dtype=torch.bfloat16)
        * 0.1
    )
    w2 = torch.randn((num_experts, dim, inter), device=device, dtype=torch.bfloat16) * (
        0.1
    )
    actual_moe = run_block_coalesced_moe(x, router_w, w13, w2, block_q, topk)
    anchor_h = x[::block_q]
    probs = torch.softmax(functional.linear(anchor_h, router_w).float(), dim=-1)
    tp, ti = torch.topk(probs, topk, dim=-1)
    tw = tp / tp.sum(dim=-1, keepdim=True)
    x_blk = x.view(-1, block_q, dim)
    ref_moe = torch.zeros_like(x_blk, dtype=torch.float32)
    for req_idx in range(x_blk.shape[0]):
        for slot in range(topk):
            eid = int(ti[req_idx, slot].item())
            gu = functional.linear(x_blk[req_idx].float(), w13[eid].float())
            g, u = gu.chunk(2, dim=-1)
            act = functional.silu(g) * u
            ref_moe[req_idx] += float(tw[req_idx, slot].item()) * functional.linear(
                act, w2[eid].float()
            )
    torch.testing.assert_close(
        actual_moe, ref_moe.view_as(x).to(torch.bfloat16), rtol=3e-2, atol=3e-2
    )


# ---------------------------------------------------------------------------
# Simulated GB10 Drafter Trunks & CUDA-Graph Cold-L2 Benchmark Harness
# ---------------------------------------------------------------------------


@dataclass
class SimSpec:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_layers: int = 3
    num_q_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    block_q: int = 8
    num_aux_layers: int = 4
    swa_window: int = 1024
    moe_num_experts: int = 16
    moe_top_k: int = 2
    moe_shared_inter: int = 0


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(
        x.dtype
    ) * w


class _SimSWA(nn.Module):
    def __init__(self, spec: SimSpec, window: int) -> None:
        super().__init__()
        self.num_q = spec.num_q_heads
        self.num_kv = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.q_size = self.num_q * self.head_dim
        self.kv_size = self.num_kv * self.head_dim
        self.window = window
        self.block_q = spec.block_q
        self.qkv_w = nn.Parameter(
            torch.randn(self.q_size + 2 * self.kv_size, spec.hidden_size) * 0.02
        )
        self.ctx_kv_w = nn.Parameter(
            torch.randn(2 * self.kv_size, spec.hidden_size) * 0.02
        )
        self.o_w = nn.Parameter(torch.randn(spec.hidden_size, self.q_size) * 0.02)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        ctx_new: torch.Tensor,
        kv_cache_k: torch.Tensor,
        kv_cache_v: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = x.shape[0] // self.block_q
        ctx_kv = functional.linear(ctx_new, self.ctx_kv_w)
        ck, cv = ctx_kv.split(self.kv_size, dim=-1)
        ck = _rms_norm(
            ck.view(num_reqs, self.block_q, self.num_kv, self.head_dim), self.k_norm_w
        )
        cv = cv.view(num_reqs, self.block_q, self.num_kv, self.head_dim)

        qkv = functional.linear(x, self.qkv_w)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = _rms_norm(
            q.view(num_reqs, self.block_q, self.num_q, self.head_dim), self.q_norm_w
        ).transpose(1, 2)
        k = _rms_norm(
            k.view(num_reqs, self.block_q, self.num_kv, self.head_dim), self.k_norm_w
        )
        v = v.view(num_reqs, self.block_q, self.num_kv, self.head_dim)

        win = min(self.window, kv_cache_k.shape[1])
        k_all = torch.cat([kv_cache_k[:, -win:], ck, k], dim=1).transpose(1, 2)
        v_all = torch.cat([kv_cache_v[:, -win:], cv, v], dim=1).transpose(1, 2)
        out = functional.scaled_dot_product_attention(
            q, k_all, v_all, enable_gqa=self.num_q != self.num_kv
        )
        out_flat = out.transpose(1, 2).reshape(x.shape[0], self.q_size)
        return functional.linear(out_flat, self.o_w)


class _SimDynConv2Tap(nn.Module):
    def __init__(self, hidden_size: int, block_q: int, group_size: int = 16) -> None:
        super().__init__()
        self.block_q = block_q
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_k = nn.Parameter(torch.randn(2, 2, hidden_size) * 0.02)
        self.proj_w = nn.Parameter(torch.randn(4 * self.num_groups, hidden_size) * 0.02)

    def _convolve(
        self, x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        xb = x.view(-1, self.block_q, self.num_groups, self.group_size)
        db = delta.view(-1, self.block_q, 2, self.num_groups, 1)
        c0 = base[0].view(1, 1, self.num_groups, self.group_size) + db[:, :, 0]
        c1 = base[1].view(1, 1, self.num_groups, self.group_size) + db[:, :, 1]
        prev = torch.cat([torch.zeros_like(xb[:, :1]), xb[:, :-1]], dim=1)
        return (xb * c0 + prev * c1).reshape_as(x)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = functional.linear(x, self.proj_w).view(
            x.shape[0], 2, 2, self.num_groups
        )
        return self._convolve(x, coeff[:, 0], self.base_k[0]), coeff[:, 1]

    def finish(self, x: torch.Tensor, coeff1: torch.Tensor) -> torch.Tensor:
        return self._convolve(x, coeff1, self.base_k[1])


class _SimSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.gate_up_w = nn.Parameter(torch.randn(2 * inter_size, hidden_size) * 0.02)
        self.down_w = nn.Parameter(torch.randn(hidden_size, inter_size) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = functional.linear(x, self.gate_up_w).chunk(2, dim=-1)
        return functional.linear(functional.silu(g) * u, self.down_w)


class _SimShortConv(nn.Module):
    def __init__(self, hidden_size: int, block_q: int, kernel_size: int = 7) -> None:
        super().__init__()
        self.block_q = block_q
        self.in_proj_w = nn.Parameter(torch.randn(3 * hidden_size, hidden_size) * 0.02)
        self.conv_w = nn.Parameter(torch.randn(hidden_size, kernel_size) * 0.02)
        self.out_proj_w = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bcx = functional.linear(x, self.in_proj_w)
        gated = fused_lfm3_gated_block_conv(bcx, self.conv_w, self.block_q)
        return functional.linear(gated, self.out_proj_w)


class _SimBlockMoE(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        expert_inter: int,
        block_q: int,
        shared_inter: int = 0,
    ) -> None:
        super().__init__()
        self.block_q = block_q
        self.top_k = top_k
        self.num_experts = num_experts
        self.router_w = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.02)
        self.w13 = nn.Parameter(
            torch.randn(num_experts, 2 * expert_inter, hidden_size) * 0.02
        )
        self.w2 = nn.Parameter(
            torch.randn(num_experts, hidden_size, expert_inter) * 0.02
        )
        self.shared = (
            _SimSwiGLU(hidden_size, shared_inter) if shared_inter > 0 else None
        )
        self.fixed_ids: torch.Tensor | None = None

    def seed_zipf_routing(self, num_reqs: int, device: torch.device) -> None:
        gen = torch.Generator(device="cpu").manual_seed(123)
        ranks = torch.arange(1, self.num_experts + 1, dtype=torch.float64)
        probs = 1.0 / (ranks**ZIPF_EXPONENT)
        probs = probs / probs.sum()
        self.fixed_ids = torch.multinomial(
            probs.expand(num_reqs, -1), self.top_k, replacement=False, generator=gen
        ).to(device=device, dtype=torch.int32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        routed = run_block_coalesced_moe(
            x,
            self.router_w,
            self.w13,
            self.w2,
            self.block_q,
            self.top_k,
            self.fixed_ids,
        )
        if self.shared is not None:
            routed = routed + self.shared(x)
        return routed


class SimulatedDrafterTrunk(nn.Module):
    def __init__(self, arch: str, spec: SimSpec) -> None:
        super().__init__()
        self.arch = arch
        self.spec = spec
        self.use_dflare = arch != "qwen3_swa_stock"
        self.use_dyn_conv = arch == "qwen3_swa_stock"
        self.use_block_moe = "blockmoe" in arch or arch == "inkling2_moe_block"
        if "lfm3" in arch:
            self.layer_types = [
                "swa"
                if i == 0
                or (spec.num_layers >= FIVE_LAYER_STACK and i == MID_ATTN_LAYER_IDX)
                else "short_conv"
                for i in range(spec.num_layers)
            ]
        else:
            self.layer_types = ["swa"] * spec.num_layers

        swa_win = 256 if "lfm3" in arch else spec.swa_window
        self.fc_w = (
            None
            if self.use_dflare
            else nn.Parameter(
                torch.randn(spec.hidden_size, spec.num_aux_layers * spec.hidden_size)
                * 0.02
            )
        )
        self.fc_norm_w = (
            None if self.use_dflare else nn.Parameter(torch.ones(spec.hidden_size))
        )

        self.mixers = nn.ModuleList()
        self.dflare_logits = nn.ParameterList()
        self.dflare_norms = nn.ParameterList()
        for lt in self.layer_types:
            if lt == "swa":
                self.mixers.append(_SimSWA(spec, window=swa_win))
                if self.use_dflare:
                    self.dflare_logits.append(
                        nn.Parameter(
                            torch.zeros(spec.num_aux_layers, dtype=torch.float32)
                        )
                    )
                    self.dflare_norms.append(nn.Parameter(torch.ones(spec.hidden_size)))
            else:
                self.mixers.append(_SimShortConv(spec.hidden_size, spec.block_q))

        self.attn_convs = (
            nn.ModuleList(
                [
                    _SimDynConv2Tap(spec.hidden_size, spec.block_q)
                    for _ in self.layer_types
                ]
            )
            if self.use_dyn_conv
            else None
        )
        self.mlp_convs = (
            nn.ModuleList(
                [
                    _SimDynConv2Tap(spec.hidden_size, spec.block_q)
                    for _ in self.layer_types
                ]
            )
            if self.use_dyn_conv
            else None
        )

        rem_inter = max(MIN_INTER_TILE, spec.intermediate_size - spec.moe_shared_inter)
        expert_inter = max(MIN_INTER_TILE, rem_inter // spec.moe_num_experts)
        self.ffns = nn.ModuleList(
            [
                _SimBlockMoE(
                    spec.hidden_size,
                    spec.moe_num_experts,
                    spec.moe_top_k,
                    expert_inter,
                    spec.block_q,
                    spec.moe_shared_inter,
                )
                if self.use_block_moe
                else _SimSwiGLU(spec.hidden_size, spec.intermediate_size)
                for _ in self.layer_types
            ]
        )
        self.in_norms = nn.ParameterList(
            [nn.Parameter(torch.ones(spec.hidden_size)) for _ in self.layer_types]
        )
        self.post_norms = nn.ParameterList(
            [nn.Parameter(torch.ones(spec.hidden_size)) for _ in self.layer_types]
        )
        self.final_norm_w = nn.Parameter(torch.ones(spec.hidden_size))

    def prepare_batch(self, num_reqs: int, device: torch.device) -> None:
        for ffn in self.ffns:
            if isinstance(ffn, _SimBlockMoE):
                ffn.seed_zipf_routing(num_reqs, device)

    def forward(
        self,
        input_embeds: torch.Tensor,
        aux_concat: torch.Tensor,
        aux_stacked: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
    ) -> torch.Tensor:
        shared_ctx = None
        if not self.use_dflare and self.fc_w is not None and self.fc_norm_w is not None:
            shared_ctx = _rms_norm(
                functional.linear(aux_concat, self.fc_w), self.fc_norm_w
            )

        h = input_embeds
        attn_idx = 0
        for idx, lt in enumerate(self.layer_types):
            residual = h
            h = _rms_norm(h, self.in_norms[idx])
            c1 = None
            if self.attn_convs is not None:
                h, c1 = self.attn_convs[idx].prepare(h)
            if lt == "swa":
                ctx = (
                    fused_dflare_mix_rmsnorm(
                        aux_stacked,
                        self.dflare_logits[attn_idx],
                        self.dflare_norms[attn_idx],
                    )
                    if self.use_dflare
                    else shared_ctx
                )
                h = self.mixers[idx](h, ctx, kv_k, kv_v)
                attn_idx += 1
            else:
                h = self.mixers[idx](h)
            if self.attn_convs is not None and c1 is not None:
                h = self.attn_convs[idx].finish(h, c1)
            h = residual + h

            residual = h
            h = _rms_norm(h, self.post_norms[idx])
            c2 = None
            if self.mlp_convs is not None:
                h, c2 = self.mlp_convs[idx].prepare(h)
            h = self.ffns[idx](h)
            if self.mlp_convs is not None and c2 is not None:
                h = self.mlp_convs[idx].finish(h, c2)
            h = residual + h
        return _rms_norm(h, self.final_norm_w)


def measure_cold_l2_cudagraph_us(
    fn,
    device: torch.device,
    *,
    warmup: int = 10,
    iters: int = 40,
    l2_flush_bytes: int = DEFAULT_L2_FLUSH_BYTES,
) -> float:
    flush_buf = torch.zeros(l2_flush_bytes // 4, dtype=torch.int32, device=device)
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize(device)

    for _ in range(warmup):
        flush_buf.add_(1)
        graph.replay()
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for idx in range(iters):
        flush_buf.add_(1)
        starts[idx].record()
        graph.replay()
        ends[idx].record()
    torch.cuda.synchronize(device)

    times_us = sorted(
        s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True)
    )
    return times_us[len(times_us) // 2]


def _default_geometry(width: int) -> tuple[int, int, int]:
    if width == WIDTH_0P8B:
        return 3072, 8, 2
    if width == WIDTH_4B:
        return 9728, 20, 4
    return width * 3, max(4, width // 128), 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=str, default="2048")
    parser.add_argument("--layers", type=str, default="3")
    parser.add_argument("--batches", type=str, default="1,4")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--moe-experts", type=int, default=16)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--moe-shared-inter", type=int, default=384)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--output-json", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run the GB10 drafter simulation.")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print(f"Verifying Triton kernels on {torch.cuda.get_device_name(device)}...")
    verify_triton_kernels(device)
    print("Triton kernel reference checks passed.")

    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    layer_counts = [int(x) for x in args.layers.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    archs = (
        "qwen3_swa_stock",
        "hybrid_lfm3_dflare_dense",
        "inkling2_moe_block",
        "hybrid_lfm3_dflare_blockmoe",
    )

    records: list[dict] = []
    for width in widths:
        inter, n_q, n_kv = _default_geometry(width)
        for num_layers in layer_counts:
            spec = SimSpec(
                hidden_size=width,
                intermediate_size=inter,
                num_layers=num_layers,
                num_q_heads=n_q,
                num_kv_heads=n_kv,
                head_dim=width // n_q,
                block_q=args.block_size,
                moe_num_experts=args.moe_experts,
                moe_top_k=args.moe_top_k,
                moe_shared_inter=args.moe_shared_inter,
            )
            models = {
                arch: SimulatedDrafterTrunk(arch, spec)
                .to(device=device, dtype=torch.bfloat16)
                .eval()
                for arch in archs
            }
            for batch_size in batches:
                num_tokens = batch_size * spec.block_q
                embeds = torch.randn(
                    (num_tokens, width), device=device, dtype=torch.bfloat16
                )
                aux_concat = torch.randn(
                    (num_tokens, spec.num_aux_layers * width),
                    device=device,
                    dtype=torch.bfloat16,
                )
                aux_stacked = aux_concat.view(num_tokens, spec.num_aux_layers, width)
                kv_k = torch.randn(
                    (batch_size, args.seq_len, n_kv, spec.head_dim),
                    device=device,
                    dtype=torch.bfloat16,
                )
                kv_v = torch.randn_like(kv_k)

                baseline_us = 0.0
                for arch, model in models.items():
                    model.prepare_batch(batch_size, device)
                    params_m = sum(p.numel() for p in model.parameters()) / 1e6
                    with torch.no_grad():
                        median_us = measure_cold_l2_cudagraph_us(
                            partial(
                                model,
                                embeds,
                                aux_concat,
                                aux_stacked,
                                kv_k,
                                kv_v,
                            ),
                            device,
                            iters=args.iters,
                        )
                    if arch == "qwen3_swa_stock":
                        baseline_us = median_us
                    speedup = baseline_us / median_us if median_us > 0 else 0.0
                    print(
                        f"D={width} L={num_layers} B={batch_size:<2d} | "
                        f"{arch:30s} | {params_m:6.1f}M | "
                        f"{median_us:8.1f} us ({speedup:.2f}x)"
                    )
                    records.append(
                        {
                            "arch": arch,
                            "batch_size": batch_size,
                            "cold_l2_median_us": round(median_us, 2),
                            "params_m": round(params_m, 2),
                            "seq_len": args.seq_len,
                            "speedup_vs_stock": round(speedup, 3),
                            "spec": asdict(spec),
                        }
                    )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
