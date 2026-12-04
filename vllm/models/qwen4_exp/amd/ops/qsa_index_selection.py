# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select ROCm QSA logical indices with stable ties and attention order."""

import torch

from vllm.triton_utils import tl, triton

MAX_CANONICAL_COLUMNS = 16384


@triton.jit
def _threshold_from_scores(scores, rank, TOP_K: tl.constexpr, BLOCK_K: tl.constexpr):
    winners = tl.topk(scores, BLOCK_K)
    return tl.min(tl.where(rank < TOP_K, winners, float("inf")), axis=0)


@triton.jit
def _canonical_blocks_kernel(
    logits_ptr,
    visible_blocks_ptr,
    native_indices_ptr,
    output_ptr,
    logits_stride,
    COLUMNS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    visible = tl.minimum(tl.maximum(tl.load(visible_blocks_ptr + row), 0), COLUMNS)
    rank = tl.arange(0, BLOCK_K)
    row_output = output_ptr + row * TOP_K
    if visible <= TOP_K:
        tl.store(
            row_output + rank,
            tl.where(rank < visible, rank, -1),
            mask=rank < TOP_K,
        )
    else:
        columns = tl.arange(0, BLOCK_COLUMNS)
        row_logits = logits_ptr + row * logits_stride
        valid = columns < visible
        scores = tl.load(row_logits + columns, mask=valid, other=-float("inf"))
        scores = tl.where(scores == scores, scores, -float("inf"))
        native = tl.load(
            native_indices_ptr + row * TOP_K + rank, mask=rank < TOP_K, other=-1
        )
        valid_native = (rank < TOP_K) & (native >= 0) & (native < visible)
        cutoff_samples = tl.load(
            row_logits + native, mask=valid_native, other=float("inf")
        )
        cutoff_samples = tl.where(
            cutoff_samples == cutoff_samples, cutoff_samples, -float("inf")
        )
        cutoff = tl.min(cutoff_samples, axis=0)
        above = valid & (scores > cutoff)
        tied = valid & (scores == cutoff)
        above_count = tl.sum(above.to(tl.int32), axis=0)
        tied_count = tl.sum(tied.to(tl.int32), axis=0)
        if above_count >= TOP_K or above_count + tied_count < TOP_K:
            cutoff = _threshold_from_scores(scores, rank, TOP_K, BLOCK_K)
            above = valid & (scores > cutoff)
            tied = valid & (scores == cutoff)
            above_count = tl.sum(above.to(tl.int32), axis=0)

        tied_rank = tl.cumsum(tied.to(tl.int32), axis=0)
        keep = above | (tied & (tied_rank <= TOP_K - above_count))
        output_rank = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(row_output + output_rank, columns, mask=keep)


def canonicalize(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    native_indices: torch.Tensor,
) -> torch.Tensor:
    rows, columns = logits.shape
    output = torch.empty((rows, block_topk), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return output
    column_tile = triton.next_power_of_2(columns)
    _canonical_blocks_kernel[(rows,)](
        logits,
        visible_blocks,
        native_indices,
        output,
        logits.stride(0),
        columns,
        block_topk,
        column_tile,
        triton.next_power_of_2(block_topk),
        num_warps=8 if column_tile >= 8192 else 4,
    )
    return output


def select_wide_blocks(
    logits: torch.Tensor, visible_blocks: torch.Tensor, block_topk: int
) -> torch.Tensor:
    """Use stable sorting when a score row exceeds the Triton tile limit."""
    scores = logits.nan_to_num(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
    picked = torch.argsort(scores, dim=1, descending=True, stable=True)
    ranked = picked[:, :block_topk].sort(dim=1).values.to(torch.int32)
    natural = torch.arange(block_topk, dtype=torch.int32, device=logits.device)
    visible = visible_blocks[:, None]
    selected = torch.where(visible <= block_topk, natural, ranked)
    return torch.where(selected < visible, selected, -1)
