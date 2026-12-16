# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from contextlib import contextmanager
from functools import lru_cache
from threading import RLock

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.ops.fused_moe import (
    _per_token_int8_values,
    _round_to_int8_even,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
    _moe_align_chunkcount_kernel,
    _moe_align_chunkmeta_kernel,
    _moe_align_parallel,
    _moe_keyed_add,
)
from flaggems_vllm.runtime.backend._ascend.ops.grouped_matmul import (
    _block_indexer,
    _get_aic_core_num,
)


_TINY_LAUNCHERS = {}


@triton.jit
def _round_to_int8_even_magic(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    return ((x + 12582912.0) - 12582912.0).to(tl.int8)


@tl.core.builtin
def _cast_integral_half_to_int8(value, _semantic=None):
    dtype = value.type.with_element_ty(tl.int8)
    handle = _semantic.builder.create_fp_to_si(
        value.handle, dtype.to_ir(_semantic.builder)
    )
    return tl.tensor(handle, dtype)


@triton.jit
def _round_to_int8_even_magic_direct(x):
    # Only for dynamic quantization with a scale from the same rounded row.
    # |x| <= 127 up to FP32 roundoff, well below the 127.5 RNE boundary.
    # Zero scales, Inf/Inf and NaN rows can still produce NaN quotients.
    x = tl.where(x == x, x, 0.0)
    rounded = (x + 12582912.0) - 12582912.0
    return _cast_integral_half_to_int8(rounded.to(tl.float16))


_PERSISTENT_LAUNCH_LOCK = RLock()


@contextmanager
def _manual_persistent_schedule():
    with _PERSISTENT_LAUNCH_LOCK:
        previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "0"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
            else:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


@lru_cache(maxsize=None)
def _vector_core_count(device_index):
    return get_device_core_counts(device_index)[1]


def _launch_tiny(args, key):
    runner = _TINY_LAUNCHERS.get(key)
    if runner is not None:
        try:
            runner(*args)
            return
        except Exception:
            _TINY_LAUNCHERS.pop(key, None)
    compiled = _tiny_decode_moe_int8_kernel[(1,)](*args, num_warps=4)
    if compiled is not None:
        if len(_TINY_LAUNCHERS) >= 64:
            _TINY_LAUNCHERS.clear()
        _TINY_LAUNCHERS[key] = compiled[(1, 1, 1)]


@triton.jit
def _moe_align_single_kernel(
    topk_ids,
    sorted_token_ids,
    counts,
    numel,
    num_experts,
    NUM_EXPERTS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    expert_offsets = tl.arange(0, NUM_EXPERTS_PAD)
    histogram = tl.histogram(ids, NUM_EXPERTS_PAD)
    histogram = tl.where(
        expert_offsets == 0,
        histogram - BLOCK + numel,
        histogram,
    )
    tl.store(counts + expert_offsets, histogram, mask=expert_offsets < num_experts)
    keys = ids.to(tl.float32) * 4096.0 + offsets.to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32) & 4095
    tl.store(sorted_token_ids + offsets, sorted_ids, mask=valid)


@triton.jit
def _decode_align_gather_quant_kernel(
    X,
    topk_ids,
    sorted_token_ids,
    counts,
    Q,
    scales,
    inverse_permutation,
    numel,
    num_experts,
    K: tl.constexpr,
    top_k: tl.constexpr,
    NUM_EXPERTS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    expert_offsets = tl.arange(0, NUM_EXPERTS_PAD)
    histogram = tl.histogram(ids, NUM_EXPERTS_PAD)
    histogram = tl.where(
        expert_offsets == 0,
        histogram - BLOCK + numel,
        histogram,
    )
    tl.store(counts + expert_offsets, histogram, mask=expert_offsets < num_experts)
    keys = ids.to(tl.float32) * 4096.0 + offsets.to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32) & 4095
    tl.store(sorted_token_ids + offsets, sorted_ids, mask=valid)

    columns = tl.arange(0, BLOCK_K).to(tl.int64)
    column_mask = columns < K
    for row in range(0, numel):
        flat_id = tl.sum(tl.where(offsets == row, sorted_ids, 0), axis=0)
        source_row = (flat_id // top_k).to(tl.int64)
        x = tl.load(X + source_row * K + columns, mask=column_mask, other=0.0)
        q, scale = _per_token_int8_values(x, column_mask, X.dtype.element_ty)
        tl.store(Q + row * K + columns, q, mask=column_mask)
        tl.store(scales + row, scale)
        tl.store(inverse_permutation + flat_id, row)


@triton.jit
def _build_down_tiles_kernel(counts_ptr, table, BM: tl.constexpr):
    # Each expert contributes ceil(rows / BM) tasks. Find their owners
    # without host synchronization, including when some experts are empty.
    expert = tl.arange(0, 256)
    counts = tl.load(counts_ptr + expert)
    rows = tl.cumsum(counts, 0)
    ends = tl.cumsum(tl.cdiv(counts, BM), 0)
    idx = tl.program_id(0) * 256 + expert
    group = tl.zeros((256,), tl.int32)
    for s in tl.static_range(7, -1, -1):
        mid = group + (1 << s)
        end = tl.gather(ends.to(tl.float32), mid - 1, axis=0)
        group = tl.where(end <= idx, mid, group)
    group_end = tl.gather(rows.to(tl.float32), group, axis=0).to(tl.int32)
    tiles_end = tl.gather(ends.to(tl.float32), group, axis=0).to(tl.int32)
    count = tl.gather(counts.to(tl.float32), group, axis=0).to(tl.int32)
    start = group_end - count + (idx - tiles_end + tl.cdiv(count, BM)) * BM
    # Pack expert (8 bits), row offset (17 bits) and valid rows minus one
    # (7 bits). Entries past the total task count are never consumed.
    length = tl.minimum(group_end - start, BM)
    info = group | (start << 8) | ((length - 1) << 25)
    tl.store(table + 1 + idx, info)
    if tl.program_id(0) == 0:
        tl.store(table, tl.max(ends, axis=0))


@triton.jit
def _down_tile(
    A,
    B,
    C,
    A_scale,
    B_scale,
    group_idx,
    group_start,
    group_end,
    tile_m,
    tile_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    offsets_m = offsets_m.to(tl.int64)
    offsets_k = offsets_k.to(tl.int64)
    group_base = group_idx.to(tl.int64) * K * N
    a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
    b_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
    mask_m = offsets_m < group_end
    mask_n = offsets_n < N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for k_idx in tl.range(num_k_tiles):
        rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
        mask_k = offsets_k < K - rotated_k * BLOCK_K
        a = tl.load(
            a_base + rotated_k * BLOCK_K,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0,
        )
        b = tl.load(
            b_base + rotated_k * BLOCK_K,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0,
        )
        accumulator += tl.dot(a, tl.trans(b), out_dtype=tl.int32)

    a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(tl.float32)
    b_scale = tl.load(
        B_scale + group_idx.to(tl.int64) * N + offsets_n,
        mask=mask_n,
        other=0.0,
    ).to(tl.float32)
    output = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    tl.store(
        C + offsets_m[:, None] * N + offsets_n[None, :],
        output.to(C.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _scheduled_down_kernel(
    A,
    B,
    C,
    A_scale,
    B_scale,
    table,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    total_tiles = tl.load(table)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    for block in range(tl.program_id(0), total_tiles * num_n_tiles, tl.num_programs(0)):
        info = tl.load(table + 1 + block // num_n_tiles)
        group_idx = info & 255
        start = (info >> 8) & 131071
        end = start + ((info >> 25) & 127) + 1
        _down_tile(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_idx,
            start,
            end,
            0,
            block % num_n_tiles,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )


@triton.jit
def _grouped_matmul_int8_kernel(
    A,
    B,
    C,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr = False,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    last_count = 0
    group_start = 0
    group_end = 0

    for slot in range(GROUPS):
        if DIRECT_ROUTES:
            group_idx = tl.load(group_list + slot).to(tl.int32)
            group_m = 1
        else:
            group_idx = slot
            group_m = tl.load(group_list + slot).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _block_indexer(
                block_idx - last_count,
                num_m_tiles,
                num_n_tiles,
                8,
            )
            _down_tile(
                A,
                B,
                C,
                A_scale,
                B_scale,
                group_idx,
                group_start,
                group_end,
                tile_m,
                tile_n,
                N,
                K,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _grouped_matmul_silu_int8_kernel(
    A,
    B,
    C,
    C_scale,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSE_QUANT: tl.constexpr,
    storage_dtype: tl.constexpr,
    DIRECT_QUANT: tl.constexpr = False,
    DIRECT_ROUTES: tl.constexpr = False,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    last_count = 0
    group_start = 0
    group_end = 0

    for slot in range(GROUPS):
        if DIRECT_ROUTES:
            group_idx = tl.load(group_list + slot).to(tl.int32)
            group_m = 1
        else:
            group_idx = slot
            group_m = tl.load(group_list + slot).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _block_indexer(
                block_idx - last_count,
                num_m_tiles,
                num_n_tiles,
                8,
            )
            offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offsets_k = tl.arange(0, BLOCK_K)
            offsets_m = offsets_m.to(tl.int64)
            offsets_k = offsets_k.to(tl.int64)
            group_base = group_idx.to(tl.int64) * (2 * N) * K
            a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
            gate_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
            up_base = gate_base + N * K
            mask_m = offsets_m < group_end
            mask_n = offsets_n < N
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

            for k_idx in tl.range(num_k_tiles):
                rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
                mask_k = offsets_k < K - rotated_k * BLOCK_K
                a = tl.load(
                    a_base + rotated_k * BLOCK_K,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0,
                )
                gate = tl.load(
                    gate_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                up = tl.load(
                    up_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                gate_acc += tl.dot(a, tl.trans(gate), out_dtype=tl.int32)
                up_acc += tl.dot(a, tl.trans(up), out_dtype=tl.int32)

            a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            scale_base = B_scale + group_idx.to(tl.int64) * (2 * N) + offsets_n
            gate_scale = tl.load(scale_base, mask=mask_n, other=0.0).to(tl.float32)
            up_scale = tl.load(scale_base + N, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate_acc.to(tl.float32) * a_scale[:, None] * gate_scale[None, :]
            up = up_acc.to(tl.float32) * a_scale[:, None] * up_scale[None, :]
            output = gate * tl.sigmoid(gate) * up
            output_mask = mask_m[:, None] & mask_n[None, :]
            if FUSE_QUANT:
                value = output.to(storage_dtype).to(tl.float32)
                amax = tl.max(tl.where(output_mask, tl.abs(value), 0.0), axis=1)
                nan_term = tl.sum(
                    tl.where(output_mask & (value != value), value, 0.0),
                    axis=1,
                )
                eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
                amax = tl.maximum(amax, eps) + nan_term
                scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
                quotient = tl.div_rn(value, scale[:, None])
                if DIRECT_QUANT:
                    q = _round_to_int8_even_magic_direct(quotient)
                else:
                    q = _round_to_int8_even(quotient)
                tl.store(
                    C + offsets_m[:, None] * N + offsets_n[None, :],
                    q,
                    mask=output_mask,
                )
                tl.store(C_scale + offsets_m, scale, mask=mask_m)
            else:
                tl.store(
                    C + offsets_m[:, None] * N + offsets_n[None, :],
                    output.to(C.dtype.element_ty),
                    mask=output_mask,
                )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _grouped_matmul_silu_stats_int8_kernel(
    A,
    B,
    C,
    Tile_amax,
    Tile_nan,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    storage_dtype: tl.constexpr,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    last_count = 0
    group_start = 0
    group_end = 0

    for group_idx in range(GROUPS):
        group_m = tl.load(group_list + group_idx).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _block_indexer(
                block_idx - last_count,
                num_m_tiles,
                num_n_tiles,
                8,
            )
            offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offsets_k = tl.arange(0, BLOCK_K)
            offsets_m = offsets_m.to(tl.int64)
            offsets_k = offsets_k.to(tl.int64)
            group_base = group_idx.to(tl.int64) * (2 * N) * K
            a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
            gate_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
            up_base = gate_base + N * K
            mask_m = offsets_m < group_end
            mask_n = offsets_n < N
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

            for k_idx in tl.range(num_k_tiles):
                rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
                mask_k = offsets_k < K - rotated_k * BLOCK_K
                a = tl.load(
                    a_base + rotated_k * BLOCK_K,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0,
                )
                gate = tl.load(
                    gate_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                up = tl.load(
                    up_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                gate_acc += tl.dot(a, tl.trans(gate), out_dtype=tl.int32)
                up_acc += tl.dot(a, tl.trans(up), out_dtype=tl.int32)

            a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            scale_base = B_scale + group_idx.to(tl.int64) * (2 * N) + offsets_n
            gate_scale = tl.load(scale_base, mask=mask_n, other=0.0).to(tl.float32)
            up_scale = tl.load(scale_base + N, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate_acc.to(tl.float32) * a_scale[:, None] * gate_scale[None, :]
            up = up_acc.to(tl.float32) * a_scale[:, None] * up_scale[None, :]
            output = gate * tl.sigmoid(gate) * up
            output_mask = mask_m[:, None] & mask_n[None, :]
            value = output.to(storage_dtype).to(tl.float32)
            amax = tl.max(tl.where(output_mask, tl.abs(value), 0.0), axis=1)
            nan_term = tl.sum(
                tl.where(output_mask & (value != value), value, 0.0),
                axis=1,
            )
            stat_offsets = offsets_m * num_n_tiles + tile_n
            tl.store(Tile_amax + stat_offsets, amax, mask=mask_m)
            tl.store(Tile_nan + stat_offsets, nan_term, mask=mask_m)
            tl.store(
                C + offsets_m[:, None] * N + offsets_n[None, :],
                output.to(C.dtype.element_ty),
                mask=output_mask,
            )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _int8_quantize_rows_kernel(
    X,
    Q,
    scales,
    M,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None] & mask_k[None, :],
                    other=0.0,
                )
            else:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
        elif MASK_M:
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    if MASK_M:
        tl.store(scales + rows, scale, mask=row_mask)
    else:
        tl.store(scales + rows, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        q = _round_to_int8_even(tl.div_rn(x.to(tl.float32), scale[:, None]))
        if MASK_K or MASK_M:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=mask)
        else:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q)


@triton.jit
def _int8_quantize_rows_resident_magic_kernel(
    X,
    Q,
    scales,
    M,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    offsets = tl.arange(0, BLOCK_K)
    x = tl.load(
        X + row_offsets[:, None] + offsets[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    xf = x.to(tl.float32)
    amax = tl.max(tl.abs(xf), axis=1)
    nan_term = tl.sum(tl.where(xf != xf, xf, 0.0), axis=1)
    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(scales + rows, scale, mask=row_mask)
    q = _round_to_int8_even_magic_direct(tl.div_rn(xf, scale[:, None]))
    tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=row_mask[:, None])


@triton.jit
def _int8_quantize_row_flat_magic_kernel(
    X,
    Q,
    scales,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    OVERLAP: tl.constexpr,
    RESIDENT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_K)
    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    if RESIDENT:
        x = tl.load(X + row * K + columns).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        nan_term = tl.sum(tl.where(x != x, x, 0.0), axis=0)
        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        tl.store(scales + row, scale)
        q = _round_to_int8_even_magic(tl.div_rn(x, scale))
        tl.store(Q + row * K + columns, q)
    else:
        amax = tl.zeros((), tl.float32)
        nan_term = tl.zeros((), tl.float32)
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            x = tl.load(X + row * K + offsets).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
            nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=0)

        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        tl.store(scales + row, scale)
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            x = tl.load(X + row * K + offsets)
            q = _round_to_int8_even_magic_direct(tl.div_rn(x.to(tl.float32), scale))
            tl.store(Q + row * K + offsets, q)


@triton.jit
def _int8_quantize_rows_stats_kernel(
    X,
    Q,
    scales,
    Tile_amax,
    Tile_nan,
    M,
    K: tl.constexpr,
    NUM_STAT_TILES: tl.constexpr,
    BLOCK_STATS: tl.constexpr,
    USE_STATS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    if USE_STATS:
        stat_columns = tl.arange(0, BLOCK_STATS)
        stat_mask = stat_columns < NUM_STAT_TILES
        stat_offsets = rows[:, None] * NUM_STAT_TILES + stat_columns[None, :]
        if MASK_M:
            stat_mask = row_mask[:, None] & stat_mask[None, :]
        else:
            stat_mask = tl.broadcast_to(stat_mask[None, :], (ROWS, BLOCK_STATS))
        tile_amax = tl.load(Tile_amax + stat_offsets, mask=stat_mask, other=0.0)
        tile_nan = tl.load(Tile_nan + stat_offsets, mask=stat_mask, other=0.0)
        amax = tl.max(tile_amax, axis=1)
        nan_term = tl.sum(tile_nan, axis=1)
    else:
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            if MASK_K:
                mask_k = offsets < K
                if MASK_M:
                    x = tl.load(
                        X + row_offsets[:, None] + offsets[None, :],
                        mask=row_mask[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                else:
                    x = tl.load(
                        X + row_offsets[:, None] + offsets[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                    )
            elif MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                x = tl.load(X + row_offsets[:, None] + offsets[None, :])
            x = x.to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
            nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    if MASK_M:
        tl.store(scales + rows, scale, mask=row_mask)
    else:
        tl.store(scales + rows, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        quotient = tl.div_rn(x.to(tl.float32), scale[:, None])
        if K >= 4096:
            q = _round_to_int8_even_magic_direct(quotient)
        else:
            q = _round_to_int8_even(quotient)
        if MASK_K or MASK_M:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=mask)
        else:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q)


@triton.jit
def _routing_inverse_kernel(
    sorted_token_ids,
    inverse_permutation,
    M,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < M
    flat_ids = tl.load(sorted_token_ids + rows, mask=mask, other=0)
    tl.store(inverse_permutation + flat_ids, rows.to(tl.int32), mask=mask)


@triton.jit
def _moe_align_inverse_chunkscatter_kernel(
    topk_ids,
    inverse_permutation,
    chunk_offs,
    numel,
    num_experts,
    BLOCK_C: tl.constexpr,
):
    c = tl.program_id(0)
    offsets = c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    keys = ids.to(tl.float32) * 4096.0 + tl.arange(0, BLOCK_C).to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32)
    experts = sorted_ids >> 12
    local_ids = sorted_ids & 4095
    run = tl.associative_scan((sorted_ids & 0x7FFFF000) | 1, 0, _moe_keyed_add)
    local_rank = (run - 1) & 4095
    base = tl.load(chunk_offs + c * num_experts + experts, mask=valid, other=0)
    tl.store(
        inverse_permutation + c * BLOCK_C + local_ids,
        base + local_rank,
        mask=valid,
    )


@triton.jit
def _moe_sort_routes_kernel(
    topk_ids,
    counts,
    routes,
    numel,
    EXPERTS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    LOG_C: tl.constexpr,
    SINGLE: tl.constexpr,
):
    c = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_C)
    offsets = c * BLOCK_C + lanes
    ids = tl.load(topk_ids + offsets, mask=offsets < numel, other=EXPERTS)
    # Sort once for both the histogram and the stable local ranks.
    keys = al.sort((ids.to(tl.int32) * BLOCK_C + lanes).to(tl.float32), dim=0)
    e = tl.arange(0, EXPERTS)
    ends = tl.zeros((EXPERTS,), tl.int32)
    for i in tl.static_range(LOG_C, -1, -1):
        idx = ends + (1 << i)
        mid = tl.minimum(idx, BLOCK_C) - 1
        val = tl.gather(keys, mid, axis=0)
        ends = tl.where((idx <= BLOCK_C) & (val < (e + 1) * BLOCK_C), idx, ends)
    starts = tl.gather(
        ends.to(tl.float32), (e + EXPERTS - 1) & (EXPERTS - 1), axis=0
    ).to(tl.int32)
    starts = tl.where(e == 0, 0, starts)
    tl.store(counts + c * EXPERTS + e, ends - starts)

    ordered = keys.to(tl.int32)
    if SINGLE:
        original = ordered & (BLOCK_C - 1)
        perm = al.sort((original * BLOCK_C + lanes).to(tl.float32), dim=0)
        tl.store(routes + lanes, perm.to(tl.int32) & (BLOCK_C - 1), mask=lanes < numel)
    else:
        # At most 11 bits for the lane, 8 for the expert, 11 for rank.
        # The sentinel expert maps to zero for the gather and is never emitted.
        experts = (ordered >> LOG_C) & 255
        rank = lanes - tl.gather(starts.to(tl.float32), experts, axis=0).to(tl.int32)
        tl.store(
            routes + offsets, (ordered & (256 * BLOCK_C - 1)) | (rank << (LOG_C + 8))
        )


@triton.jit
def _moe_align_inverse_contiguous_kernel(
    topk_ids,
    inverse_permutation,
    chunk_offs,
    numel,
    num_experts,
    BLOCK_C: tl.constexpr,
    PACKED: tl.constexpr,
    LOG_C: tl.constexpr,
):
    c = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_C)
    offsets = c * BLOCK_C + lanes
    valid = offsets < numel
    if PACKED:
        data = tl.load(topk_ids + offsets)
        local_ids = data & (BLOCK_C - 1)
        experts = (data >> LOG_C) & 255
        local_rank = data >> (LOG_C + 8)
        bases = tl.load(chunk_offs + c * 256 + tl.arange(0, 256))
        base = tl.gather(bases.to(tl.float32), experts, axis=0).to(tl.int32)
    else:
        ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
        keys = ids.to(tl.float32) * 4096.0 + lanes.to(tl.float32)
        keys = tl.where(valid, keys, 1e30)
        sorted_keys = al.sort(keys, dim=0)
        sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32)
        experts = sorted_ids >> 12
        local_ids = sorted_ids & 4095
        run = tl.associative_scan((sorted_ids & 0x7FFFF000) | 1, 0, _moe_keyed_add)
        local_rank = (run - 1) & 4095
        base = tl.load(chunk_offs + c * num_experts + experts, mask=valid, other=0)
    destinations = base + local_rank
    # Padding follows all valid keys after the first sort. Give each
    # padded lane its own suffix index so the second sort is a permutation.
    local_ids = tl.where(valid, local_ids, lanes)
    restore_keys = (local_ids * BLOCK_C + lanes).to(tl.float32)
    restore_keys = al.sort(restore_keys, dim=0)
    restore_lanes = restore_keys.to(tl.int32) & (BLOCK_C - 1)
    ordered_destinations = tl.gather(
        destinations.to(tl.float32), restore_lanes, axis=0
    ).to(tl.int32)
    tl.store(inverse_permutation + offsets, ordered_destinations, mask=valid)


@triton.jit
def _quantize_scatter_int8_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    M,
    K: tl.constexpr,
    top_k: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None] & mask_k[None, :],
                    other=0.0,
                )
            else:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
        elif MASK_M:
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    flat_ids = rows * top_k
    for index in tl.static_range(top_k):
        if MASK_M:
            destinations = tl.load(
                inverse_permutation + flat_ids + index, mask=row_mask, other=0
            )
            tl.store(scales + destinations, scale, mask=row_mask)
        else:
            destinations = tl.load(inverse_permutation + flat_ids + index)
            tl.store(scales + destinations, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        q = _round_to_int8_even(tl.div_rn(x.to(tl.float32), scale[:, None]))
        for index in tl.static_range(top_k):
            if MASK_M:
                destinations = tl.load(
                    inverse_permutation + flat_ids + index, mask=row_mask, other=0
                )
                destination_offsets = destinations.to(tl.int64) * K
                tl.store(
                    Q + destination_offsets[:, None] + offsets[None, :],
                    q,
                    mask=mask,
                )
            else:
                destinations = tl.load(inverse_permutation + flat_ids + index)
                destination_offsets = destinations.to(tl.int64) * K
                if MASK_K:
                    tl.store(
                        Q + destination_offsets[:, None] + offsets[None, :],
                        q,
                        mask=mask,
                    )
                else:
                    tl.store(
                        Q + destination_offsets[:, None] + offsets[None, :],
                        q,
                        mask=row_mask[:, None],
                    )


@triton.jit
def _quantize_scatter_int8_single_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    USE_MAGIC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = X + row * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((), tl.float32)
    nan_term = tl.zeros((), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            x = tl.load(base + offsets, mask=offsets < K, other=0.0)
        else:
            x = tl.load(base + offsets)
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=0)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    flat_id = tl.program_id(0) * top_k
    for index in tl.static_range(top_k):
        if inverse_permutation is None:
            destination = flat_id + index
        else:
            destination = tl.load(inverse_permutation + flat_id + index)
        tl.store(scales + destination, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask = offsets < K
            x = tl.load(base + offsets, mask=mask, other=0.0)
        else:
            x = tl.load(base + offsets)
        quotient = tl.div_rn(x.to(tl.float32), scale)
        if USE_MAGIC:
            q = _round_to_int8_even_magic_direct(quotient)
        else:
            q = _round_to_int8_even(quotient)
        for index in tl.static_range(top_k):
            if inverse_permutation is None:
                destination64 = (flat_id + index).to(tl.int64)
            else:
                destination64 = tl.load(inverse_permutation + flat_id + index).to(
                    tl.int64
                )
            if MASK_K:
                tl.store(Q + destination64 * K + offsets, q, mask=mask)
            else:
                tl.store(Q + destination64 * K + offsets, q)


@triton.jit
def _quantize_scatter_int8_persistent_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    M,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MASK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_K)
    valid = offsets < K
    for row in range(pid, M, workers):
        row64 = row.to(tl.int64)
        if MASK_K:
            x = tl.load(X + row64 * K + offsets, mask=valid, other=0.0)
        else:
            x = tl.load(X + row64 * K + offsets)
        xf = x.to(tl.float32)
        amax = tl.max(tl.where(valid, tl.abs(xf), 0.0), axis=0)
        nan_term = tl.sum(tl.where(valid & (xf != xf), xf, 0.0), axis=0)
        eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        q = _round_to_int8_even_magic_direct(tl.div_rn(xf, scale))
        flat_id = row * top_k
        for index in tl.static_range(top_k):
            destination = tl.load(inverse_permutation + flat_id + index)
            tl.store(scales + destination, scale)
            destination64 = destination.to(tl.int64)
            if MASK_K:
                tl.store(Q + destination64 * K + offsets, q, mask=valid)
            else:
                tl.store(Q + destination64 * K + offsets, q)


@triton.jit
def _tiny_decode_moe_int8_kernel(
    X,
    W1,
    W2,
    W1_scale,
    W2_scale,
    topk_weights,
    topk_ids,
    Q1,
    A1_scale,
    Q2,
    A2_scale,
    output,
    numel,
    num_tokens,
    H: tl.constexpr,
    I: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offsets_h = tl.arange(0, BLOCK_H)
    offsets_i = tl.arange(0, BLOCK_I)
    mask_h = offsets_h < H
    mask_i = offsets_i < I
    for flat_id in range(0, numel):
        source_row = flat_id // top_k
        expert = tl.load(topk_ids + flat_id).to(tl.int64)
        x = tl.load(X + source_row * H + offsets_h, mask=mask_h, other=0.0)
        q1, a1_scale = _per_token_int8_values(x, mask_h, X.dtype.element_ty)
        tl.store(Q1 + flat_id * H + offsets_h, q1, mask=mask_h)
        tl.store(A1_scale + flat_id, a1_scale)
        tl.debug_barrier()
        gate_acc = tl.zeros((BLOCK_I,), dtype=tl.int32)
        up_acc = tl.zeros((BLOCK_I,), dtype=tl.int32)
        for start in range(0, H, BLOCK_K):
            offsets_k = start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < H
            q = tl.load(Q1 + flat_id * H + offsets_k, mask=mask_k, other=0)
            gate = tl.load(
                W1
                + expert * (2 * I) * H
                + offsets_i[:, None] * H
                + offsets_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
            )
            up = tl.load(
                W1
                + expert * (2 * I) * H
                + (I + offsets_i[:, None]) * H
                + offsets_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
            )
            gate_acc += tl.sum(q[None, :].to(tl.int32) * gate.to(tl.int32), axis=1)
            up_acc += tl.sum(q[None, :].to(tl.int32) * up.to(tl.int32), axis=1)
        gate_scale = tl.load(W1_scale + expert * (2 * I) + offsets_i, mask=mask_i)
        up_scale = tl.load(
            W1_scale + expert * (2 * I) + I + offsets_i,
            mask=mask_i,
        )
        gate = gate_acc.to(tl.float32) * a1_scale * gate_scale
        up = up_acc.to(tl.float32) * a1_scale * up_scale
        value = (gate * tl.sigmoid(gate) * up).to(X.dtype.element_ty).to(tl.float32)
        q2, a2_scale = _per_token_int8_values(value, mask_i, X.dtype.element_ty)
        tl.store(Q2 + flat_id * I + offsets_i, q2, mask=mask_i)
        tl.store(A2_scale + flat_id, a2_scale)
    tl.debug_barrier()

    for token in range(0, num_tokens):
        result = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for index in tl.static_range(top_k):
            flat_id = token * top_k + index
            expert = tl.load(topk_ids + flat_id).to(tl.int64)
            accumulator = tl.zeros((BLOCK_H,), dtype=tl.int32)
            for start in range(0, I, BLOCK_K):
                offsets_k = start + tl.arange(0, BLOCK_K)
                mask_k = offsets_k < I
                q = tl.load(Q2 + flat_id * I + offsets_k, mask=mask_k, other=0)
                weight = tl.load(
                    W2
                    + expert * H * I
                    + offsets_h[:, None] * I
                    + offsets_k[None, :],
                    mask=mask_h[:, None] & mask_k[None, :],
                    other=0,
                )
                accumulator += tl.sum(
                    q[None, :].to(tl.int32) * weight.to(tl.int32),
                    axis=1,
                )
            a2_scale = tl.load(A2_scale + flat_id)
            weight_scale = tl.load(W2_scale + expert * H + offsets_h, mask=mask_h)
            router_weight = tl.load(topk_weights + flat_id).to(tl.float32)
            result += (
                accumulator.to(tl.float32)
                * a2_scale
                * weight_scale
                * router_weight
            )
        tl.store(
            output + token * H + offsets_h,
            result.to(output.dtype.element_ty),
            mask=mask_h,
        )


@triton.jit
def _decode_down_int8_kernel(
    Q,
    W,
    Q_scale,
    W_scale,
    topk_weights,
    topk_ids,
    inverse_permutation,
    output,
    H: tl.constexpr,
    I: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block_n = tl.program_id(1)
    offsets_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offsets_n < H
    result = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for index in tl.static_range(top_k):
        flat_id = token * top_k + index
        expert = tl.load(topk_ids + flat_id).to(tl.int64)
        row = tl.load(inverse_permutation + flat_id).to(tl.int64)
        accumulator = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for start in range(0, I, BLOCK_K):
            offsets_k = start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < I
            q = tl.load(Q + row * I + offsets_k, mask=mask_k, other=0)
            weight = tl.load(
                W
                + expert * H * I
                + offsets_n[:, None] * I
                + offsets_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            accumulator += tl.sum(
                q[None, :].to(tl.int32) * weight.to(tl.int32),
                axis=1,
            )
        activation_scale = tl.load(Q_scale + row)
        weight_scale = tl.load(W_scale + expert * H + offsets_n, mask=mask_n)
        router_weight = tl.load(topk_weights + flat_id).to(tl.float32)
        result += (
            accumulator.to(tl.float32)
            * activation_scale
            * weight_scale
            * router_weight
        )
    tl.store(
        output + token * H + offsets_n,
        result.to(output.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _convert_router_weights_fp32_kernel(W, output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    weights = tl.load(W + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(output + offsets, weights, mask=mask)


@triton.jit
def _moe_unsort_weighted_sum_kernel(
    C,
    inv_perm,
    topk_weights,
    output,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_N: tl.constexpr = True,
):
    pid = tl.program_id(0)
    num_blocks_n: tl.constexpr = tl.cdiv(K, BLOCK_N)
    token = pid // num_blocks_n
    block_n = pid % num_blocks_n
    offsets_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_n = tl.max_contiguous(tl.multiple_of(offsets_n, BLOCK_N), BLOCK_N)
    mask_n = offsets_n < K
    accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for index in tl.static_range(top_k):
        if inv_perm is None:
            position = (token * top_k + index).to(tl.int64)
        else:
            position = tl.load(inv_perm + token * top_k + index).to(tl.int64)
        if MASK_N:
            value = tl.load(
                C + position * K + offsets_n,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
        else:
            value = tl.load(C + position * K + offsets_n).to(tl.float32)
        weight = tl.load(topk_weights + token * top_k + index).to(tl.float32)
        accumulator += value * weight
    if MASK_N:
        tl.store(
            output + token.to(tl.int64) * K + offsets_n,
            accumulator.to(output.dtype.element_ty),
            mask=mask_n,
        )
    else:
        tl.store(
            output + token.to(tl.int64) * K + offsets_n,
            accumulator.to(output.dtype.element_ty),
        )


def _unsort_weighted_sum(cache, inverse, topk_weights, output, top_k):
    tokens, hidden_size = output.shape
    if (
        top_k == 8
        and tokens >= 16
        and hidden_size >= 2048
        and topk_weights.dtype == torch.bfloat16
    ):
        total = topk_weights.numel()
        converted_weights = torch.empty(
            total, dtype=torch.float32, device=topk_weights.device
        )
        block = 1024
        _convert_router_weights_fp32_kernel[(triton.cdiv(total, block),)](
            topk_weights,
            converted_weights,
            total,
            BLOCK=block,
        )
        topk_weights = converted_weights
    block_n = min(4096, triton.next_power_of_2(hidden_size))
    grid = (tokens * triton.cdiv(hidden_size, block_n),)
    _moe_unsort_weighted_sum_kernel[grid](
        cache,
        inverse,
        topk_weights,
        output,
        hidden_size,
        top_k=top_k,
        BLOCK_N=block_n,
        MASK_N=hidden_size % block_n != 0,
    )


def _decode_align_gather_quant(hidden, topk_ids, num_experts):
    numel = topk_ids.numel()
    hidden_size = hidden.shape[1]
    top_k = topk_ids.shape[1]
    sorted_token_ids = torch.empty(numel, dtype=torch.int32, device=hidden.device)
    counts = torch.empty(num_experts, dtype=torch.int32, device=hidden.device)
    quantized = torch.empty(numel, hidden_size, dtype=torch.int8, device=hidden.device)
    scales = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    inverse_permutation = torch.empty(
        numel, dtype=torch.int32, device=hidden.device
    )
    _decode_align_gather_quant_kernel[(1,)](
        hidden,
        topk_ids,
        sorted_token_ids,
        counts,
        quantized,
        scales,
        inverse_permutation,
        numel,
        num_experts,
        hidden_size,
        top_k=top_k,
        NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
        BLOCK=max(16, triton.next_power_of_2(numel)),
        BLOCK_K=triton.next_power_of_2(hidden_size),
        num_warps=4,
    )
    return (
        sorted_token_ids,
        counts,
        quantized,
        scales,
        inverse_permutation,
    )


def _align_experts(topk_ids, num_experts):
    numel = topk_ids.numel()
    if numel > 256:
        return _moe_align_parallel(topk_ids, num_experts)
    sorted_token_ids = torch.empty(numel, dtype=torch.int32, device=topk_ids.device)
    counts = torch.empty(num_experts, dtype=torch.int32, device=topk_ids.device)
    block = max(16, triton.next_power_of_2(numel))
    _moe_align_single_kernel[(1,)](
        topk_ids,
        sorted_token_ids,
        counts,
        numel,
        num_experts,
        NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
        BLOCK=block,
    )
    return sorted_token_ids, counts


def _align_experts_inverse(topk_ids, num_experts, inverse_permutation):
    numel = topk_ids.numel()
    device = topk_ids.device
    counts = torch.empty(num_experts, dtype=torch.int32, device=device)
    if num_experts in (8, 256) and numel <= 2048:
        block_c = max(16, triton.next_power_of_2(numel))
        _moe_sort_routes_kernel[(1,)](
            topk_ids,
            counts,
            inverse_permutation,
            numel,
            EXPERTS=num_experts,
            BLOCK_C=block_c,
            LOG_C=block_c.bit_length() - 1,
            SINGLE=True,
        )
        return counts

    row_start = torch.empty_like(counts)
    # FP32 gather represents every destination exactly below 2**24.
    packed = num_experts == 256 and numel < (1 << 24)
    block_c = 256
    if packed:
        block_c = 2048 if numel >= 16384 else 1024
    num_chunks = triton.cdiv(numel, block_c)
    chunk_counts = torch.empty(
        num_chunks * num_experts, dtype=torch.int32, device=device
    )
    chunk_offs = torch.empty_like(chunk_counts)
    if packed:
        routes = torch.empty(num_chunks * block_c, dtype=torch.int32, device=device)
        _moe_sort_routes_kernel[(num_chunks,)](
            topk_ids,
            chunk_counts,
            routes,
            numel,
            EXPERTS=num_experts,
            BLOCK_C=block_c,
            LOG_C=block_c.bit_length() - 1,
            SINGLE=False,
        )
    else:
        routes = topk_ids
        _moe_align_chunkcount_kernel[(num_chunks,)](
            topk_ids,
            chunk_counts,
            numel,
            num_experts,
            NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
            BLOCK_C=block_c,
        )
    _moe_align_chunkmeta_kernel[(1,)](
        chunk_counts,
        counts,
        row_start,
        chunk_offs,
        num_experts,
        num_chunks,
        BLOCK_E=triton.next_power_of_2(num_experts),
    )
    if packed or 32768 <= numel < (1 << 24):
        _moe_align_inverse_contiguous_kernel[(num_chunks,)](
            routes,
            inverse_permutation,
            chunk_offs,
            numel,
            num_experts,
            BLOCK_C=block_c,
            PACKED=packed,
            LOG_C=block_c.bit_length() - 1,
        )
    else:
        _moe_align_inverse_chunkscatter_kernel[(num_chunks,)](
            topk_ids,
            inverse_permutation,
            chunk_offs,
            numel,
            num_experts,
            BLOCK_C=block_c,
        )
    return counts


def _gather_quantize_int8(
    hidden, topk_ids, sorted_token_ids, inverse_permutation=None
):
    sorted_size = topk_ids.numel()
    num_tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    quantized = torch.empty(
        sorted_size, hidden_size, dtype=torch.int8, device=hidden.device
    )
    scales = torch.empty(sorted_size, 1, dtype=torch.float32, device=hidden.device)
    # With neither permutation, single-token decode keeps the router order.
    if inverse_permutation is None and sorted_token_ids is not None:
        inverse_permutation = torch.empty(
            sorted_size, dtype=torch.int32, device=hidden.device
        )
        _routing_inverse_kernel[(triton.cdiv(sorted_size, 256),)](
            sorted_token_ids,
            inverse_permutation,
            sorted_size,
            BLOCK=256,
        )
    block_k, steps, mask_k, overlap, row_tile, mask_m = _quant_tile_config(
        num_tokens, hidden_size
    )
    if hidden_size == 4096:
        block_k = 4096
        steps = 1
        overlap = False
    elif hidden_size == 7168 and top_k == 8:
        # One masked vector saves six extra passes over the routing indices.
        block_k, steps, mask_k = 8192, 1, True
    if hidden_size <= 2048 and row_tile == 1:
        vector_cores = _vector_core_count(hidden.device.index)
        workers = (
            vector_cores
            if num_tokens >= 4096
            else min(4 * vector_cores, num_tokens)
        )
        with _manual_persistent_schedule():
            _quantize_scatter_int8_persistent_kernel[(workers,)](
                hidden,
                inverse_permutation,
                quantized,
                scales,
                num_tokens,
                K=hidden_size,
                top_k=top_k,
                BLOCK_K=block_k,
                MASK_K=mask_k,
                num_warps=4 if num_tokens >= 4096 else 2,
            )
    elif row_tile == 1:
        _quantize_scatter_int8_single_kernel[(num_tokens,)](
            hidden,
            inverse_permutation,
            quantized,
            scales,
            K=hidden_size,
            top_k=top_k,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            USE_MAGIC=hidden_size == 4096 or (hidden_size == 7168 and top_k == 8),
            num_warps=2 if hidden_size == 4096 else 4,
        )
    else:
        _quantize_scatter_int8_kernel[(triton.cdiv(num_tokens, row_tile),)](
            hidden,
            inverse_permutation,
            quantized,
            scales,
            num_tokens,
            K=hidden_size,
            top_k=top_k,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
        )
    return quantized, scales, inverse_permutation


def _gemm_config(m, n, k, groups):
    average_group_m = (m + groups - 1) // groups
    # Allow for uneven routing near a tile boundary. An extra M tile
    # reloads both large expert panels even for a single overflow row.
    large_experts = groups == 8 and min(n, k) >= 4096 and max(n, k) >= 8192
    if large_experts and 8 < average_group_m <= 32:
        average_group_m += (average_group_m + 7) // 8
    if average_group_m <= 16:
        block_m = 16
    elif average_group_m <= 32:
        block_m = 32
    elif large_experts and 60 <= average_group_m <= 80:
        # Leave headroom for imbalanced routing without padding to 128 rows.
        block_m = 96
    elif average_group_m <= 64:
        block_m = 64
    else:
        block_m = 128
    block_n = max(16, min(128, triton.next_power_of_2(n)))
    if groups == 256 and n == 2048 and k == 7168 and 32 <= m <= 16 * groups:
        # A larger gate/up panel saves A reloads while M fits a 16-row tile.
        block_n = 192
    block_k = 512 if k >= 1024 else max(32, min(128, triton.next_power_of_2(k)))
    return block_m, block_n, block_k


def _grouped_matmul_int8(
    x, weight, x_scale, weight_scale, group_list, out_dtype, direct=False
):
    groups, n, k = weight.shape
    output = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    block_m, block_n, block_k = _gemm_config(x.shape[0], n, k, groups)
    if k >= 512:
        block_k = 512
    if k == 128 and n % 512 == 0 and 64 * groups < x.shape[0] <= 192 * groups:
        block_m, block_n = 64, 512
    elif (k == 512 or k >= 1024 or k <= 256) and n >= 256:
        block_n = 256
    if direct and max(n, k) >= 7168 and k % 1024 == 0:
        block_n, block_k = 64, 1024
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        pipeline = (
            dict(multibuffer=True, unit_flag=True, sync_solver=False)
            if k >= 512
            else {}
        )
        rows = x.shape[0]
        if (
            groups == 256
            and n == 2048
            and rows <= (1 << 17)
            and (
                (k == 128 and rows > 32 * groups)
                or (k == 512 and 64 * groups < rows <= 192 * groups)
            )
        ):
            if k == 128:
                # Allow for modest imbalance without padding 33-36 rows to 64.
                block_m = 48 if rows <= 36 * groups else 64
                block_n = 512
            # Rounding up per expert adds at most one extra tile per group.
            chunks = 1 + triton.cdiv(rows, groups * block_m)
            table = torch.empty(1 + groups * chunks, dtype=torch.int32, device=x.device)
            _build_down_tiles_kernel[(chunks,)](group_list, table, block_m)
            _scheduled_down_kernel[(num_cores,)](
                x,
                weight,
                output,
                x_scale,
                weight_scale,
                table,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                **pipeline,
            )
            return output
        _grouped_matmul_int8_kernel[(num_cores,)](
            x,
            weight,
            output,
            x_scale,
            weight_scale,
            group_list,
            GROUPS=x.shape[0] if direct else groups,
            DIRECT_ROUTES=direct,
            N=n,
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            **pipeline,
        )
    return output


def _grouped_matmul_silu_int8(
    x, weight, x_scale, weight_scale, group_list, out_dtype, direct=False
):
    groups, _, k = weight.shape
    n = weight.shape[1] // 2
    output = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    block_m, block_n, block_k = _gemm_config(x.shape[0], n, k, groups)
    if direct and max(n, k) >= 7168 and k % 1024 == 0:
        # Narrower panels expose more parallel work for one routed row.
        block_n, block_k = 64, 1024
    num_n_tiles = triton.cdiv(n, block_n)
    emit_stats = n >= 4096 and x.shape[0] >= 128
    if emit_stats:
        tile_amax = torch.empty(
            (x.shape[0], num_n_tiles), dtype=torch.float32, device=x.device
        )
        tile_nan = torch.empty_like(tile_amax)
    else:
        tile_amax = None
        tile_nan = None
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        storage = tl.bfloat16 if out_dtype == torch.bfloat16 else tl.float16
        pipeline = (
            dict(multibuffer=True, unit_flag=True, sync_solver=False)
            if k >= 1024
            else {}
        )
        if emit_stats:
            _grouped_matmul_silu_stats_int8_kernel[(num_cores,)](
                x,
                weight,
                output,
                tile_amax,
                tile_nan,
                x_scale,
                weight_scale,
                group_list,
                GROUPS=groups,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                storage_dtype=storage,
                **pipeline,
            )
        else:
            _grouped_matmul_silu_int8_kernel[(num_cores,)](
                x,
                weight,
                output,
                x_scale,
                x_scale,
                weight_scale,
                group_list,
                GROUPS=x.shape[0] if direct else groups,
                DIRECT_ROUTES=direct,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                FUSE_QUANT=False,
                storage_dtype=storage,
                **pipeline,
            )
    return output, tile_amax, tile_nan


def _grouped_matmul_silu_quant_int8(
    x, weight, x_scale, weight_scale, group_list, storage_dtype
):
    groups, _, k = weight.shape
    n = weight.shape[1] // 2
    output = torch.empty((x.shape[0], n), dtype=torch.int8, device=x.device)
    output_scale = torch.empty(
        x.shape[0], 1, dtype=torch.float32, device=x.device
    )
    block_m, _, block_k = _gemm_config(x.shape[0], n, k, groups)
    if k >= 1024:
        block_k = 256
    block_n = triton.next_power_of_2(n)
    # The direct INT8 conversion reduces UB pressure enough for a full
    # 128-column expert tile. Reuse both weight panels across more rows.
    wide_m = n == 128 and k >= 1024 and k % 512 == 0 and x.shape[0] > 32 * groups
    if wide_m:
        block_m, block_k = 128, 512
        pipeline = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    else:
        block_m = min(block_m, max(16, 4096 // block_n))
        pipeline = {}
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        _grouped_matmul_silu_int8_kernel[(num_cores,)](
            x,
            weight,
            output,
            output_scale,
            x_scale,
            weight_scale,
            group_list,
            GROUPS=groups,
            N=n,
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            FUSE_QUANT=True,
            DIRECT_QUANT=wide_m,
            storage_dtype=tl.bfloat16
            if storage_dtype == torch.bfloat16
            else tl.float16,
            **pipeline,
        )
    return output, output_scale


def _quant_tile_config(rows, columns, narrow_stats=False):
    if narrow_stats:
        # Limit the live tile to 16K elements. Smaller batches need
        # enough programs to keep the vector cores busy.
        if columns in (4096, 14336) and rows >= 128:
            block_k = 1024 if rows >= 512 else 2048
            row_tile = 16 if rows >= 512 else (8 if rows >= 256 else 4)
            steps = columns // block_k
            return block_k, steps, False, False, row_tile, rows % row_tile != 0
        block_k = 512
        steps = triton.cdiv(columns, block_k)
        mask_k = False
        overlap = columns % block_k != 0
    elif columns <= 2048:
        block_k = triton.next_power_of_2(columns)
        steps = 1
        mask_k = block_k != columns
        overlap = False
    else:
        block_k = 1024
        steps = triton.cdiv(columns, block_k)
        mask_k = False
        overlap = columns % block_k != 0
    tile_budget = 2048 if narrow_stats or columns <= 1024 else block_k
    row_tile = max(1, min(32, tile_budget // block_k, triton.next_power_of_2(rows)))
    return block_k, steps, mask_k, overlap, row_tile, rows % row_tile != 0


def _quantize_int8(x, tile_amax=None, tile_nan=None):
    rows, columns = x.shape
    use_stats = tile_amax is not None
    quantized = torch.empty((rows, columns), dtype=torch.int8, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows == 0:
        return quantized, scale
    if not use_stats and (columns == 512 or (columns == 2048 and rows >= 128)):
        # Keep up to 16K values resident, with one scale per row.
        row_tile = 16384 // columns
        _int8_quantize_rows_resident_magic_kernel[(triton.cdiv(rows, row_tile),)](
            x,
            quantized,
            scale,
            rows,
            K=columns,
            ROWS=row_tile,
            BLOCK_K=columns,
            num_warps=4,
        )
        return quantized, scale
    if columns >= 2048 and (not use_stats or columns == 2048):
        resident = columns == 2048
        block_k = 2048
        _int8_quantize_row_flat_magic_kernel[(rows,)](
            x,
            quantized,
            scale,
            K=columns,
            BLOCK_K=block_k,
            STEPS=triton.cdiv(columns, block_k),
            OVERLAP=columns % block_k != 0,
            RESIDENT=resident,
            num_warps=4,
            num_stages=1 if resident else 2,
        )
        return quantized, scale
    narrow_stats = use_stats and columns >= 4096
    block_k, steps, mask_k, overlap, row_tile, mask_m = _quant_tile_config(
        rows, columns, narrow_stats
    )
    num_stat_tiles = tile_amax.shape[1] if use_stats else 1
    grid = (triton.cdiv(rows, row_tile),)
    if use_stats:
        _int8_quantize_rows_stats_kernel[grid](
            x,
            quantized,
            scale,
            tile_amax,
            tile_nan,
            rows,
            K=columns,
            NUM_STAT_TILES=num_stat_tiles,
            BLOCK_STATS=triton.next_power_of_2(num_stat_tiles),
            USE_STATS=True,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
            num_stages=2 if narrow_stats else 1,
        )
    else:
        _int8_quantize_rows_kernel[grid](
            x,
            quantized,
            scale,
            rows,
            K=columns,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
        )
    return quantized, scale


def _tiny_decode_moe_int8(
    hidden,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    output,
):
    num_tokens, hidden_size = hidden.shape
    numel = topk_ids.numel()
    intermediate_size = w2.shape[2]
    top_k = topk_ids.shape[1]
    q1 = torch.empty(numel, hidden_size, dtype=torch.int8, device=hidden.device)
    a1_scale = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    q2 = torch.empty(numel, intermediate_size, dtype=torch.int8, device=hidden.device)
    a2_scale = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    args = (
        hidden,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        q1,
        a1_scale,
        q2,
        a2_scale,
        output,
        numel,
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        triton.next_power_of_2(hidden_size),
        triton.next_power_of_2(intermediate_size),
        32,
    )
    key = (
        hidden.device.index,
        tuple(
            (arg.dtype, arg.data_ptr() % 16 == 0)
            if isinstance(arg, torch.Tensor)
            else arg
            for arg in args
        ),
    )
    _launch_tiny(args, key)


def _decode_down_int8(
    quantized,
    weight,
    activation_scale,
    weight_scale,
    topk_weights,
    topk_ids,
    inverse_permutation,
    output,
):
    tokens, hidden_size = output.shape
    intermediate_size = quantized.shape[1]
    top_k = topk_ids.shape[1]
    block_n = min(128, triton.next_power_of_2(hidden_size))
    block_k = min(128, max(32, triton.next_power_of_2(intermediate_size)))
    _decode_down_int8_kernel[(tokens, triton.cdiv(hidden_size, block_n))](
        quantized,
        weight,
        activation_scale,
        weight_scale,
        topk_weights,
        topk_ids,
        inverse_permutation,
        output,
        H=hidden_size,
        I=intermediate_size,
        top_k=top_k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )


def fused_experts_int8(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    inplace,
    w1_scale,
    w2_scale,
):
    num_tokens = hidden_states.shape[0]
    num_experts, n, hidden_size = w1.shape
    top_k = topk_ids.shape[1]
    dtype = hidden_states.dtype
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    w1_scale = w1_scale.view(num_experts, n)
    w2_scale = w2_scale.view(num_experts, hidden_size)

    chunk_size = 16 * 1024
    for begin in range(0, num_tokens, chunk_size):
        end = min(begin + chunk_size, num_tokens)
        current_hidden = hidden_states[begin:end]
        current_topk_ids = topk_ids[begin:end]
        current_topk_weights = topk_weights[begin:end]
        if current_topk_ids.numel() <= 2 and hidden_size <= 512 and n <= 1024:
            _tiny_decode_moe_int8(
                current_hidden,
                w1,
                w2,
                current_topk_weights,
                current_topk_ids,
                w1_scale,
                w2_scale,
                output[begin:end],
            )
            continue
        # A single token already provides one row per selected expert.
        # Both GEMMs can index the weights by top-k ID without sorting.
        direct = (
            end - begin == 1
            and n >= 4096
            and (
                (hidden_size == 4096 and top_k in (2, 8))
                or (hidden_size == 7168 and top_k == 8)
            )
        )
        if direct:
            group_list = current_topk_ids
            quantized_hidden, hidden_scale, inverse_permutation = _gather_quantize_int8(
                current_hidden, current_topk_ids, None
            )
        elif current_topk_ids.numel() <= 32 and hidden_size <= 2048:
            (
                sorted_token_ids,
                group_list,
                quantized_hidden,
                hidden_scale,
                inverse_permutation,
            ) = _decode_align_gather_quant(
                current_hidden,
                current_topk_ids,
                num_experts,
            )
        else:
            if current_topk_ids.numel() > 256 or (
                num_experts in (8, 256) and current_topk_ids.numel() >= 64
            ):
                inverse_permutation = torch.empty(
                    current_topk_ids.numel(),
                    dtype=torch.int32,
                    device=current_hidden.device,
                )
                group_list = _align_experts_inverse(
                    current_topk_ids,
                    num_experts,
                    inverse_permutation,
                )
                sorted_token_ids = None
            else:
                sorted_token_ids, group_list = _align_experts(
                    current_topk_ids,
                    num_experts,
                )
                inverse_permutation = None
            (
                quantized_hidden,
                hidden_scale,
                inverse_permutation,
            ) = _gather_quantize_int8(
                current_hidden,
                current_topk_ids,
                sorted_token_ids,
                inverse_permutation,
            )
        if n <= 512:
            quantized_cache2, cache2_scale = _grouped_matmul_silu_quant_int8(
                quantized_hidden,
                w1,
                hidden_scale,
                w1_scale,
                group_list,
                dtype,
            )
        else:
            cache2, tile_amax, tile_nan = _grouped_matmul_silu_int8(
                quantized_hidden,
                w1,
                hidden_scale,
                w1_scale,
                group_list,
                dtype,
                direct=direct,
            )
            quantized_cache2, cache2_scale = _quantize_int8(
                cache2, tile_amax, tile_nan
            )
        output_chunk = output[begin:end]
        if current_topk_ids.numel() <= 128 and hidden_size <= 512 and n <= 1024:
            _decode_down_int8(
                quantized_cache2,
                w2,
                cache2_scale,
                w2_scale,
                current_topk_weights,
                current_topk_ids,
                inverse_permutation,
                output_chunk,
            )
        else:
            cache3 = _grouped_matmul_int8(
                quantized_cache2,
                w2,
                cache2_scale,
                w2_scale,
                group_list,
                dtype,
                direct=direct,
            )
            _unsort_weighted_sum(
                cache3,
                inverse_permutation,
                current_topk_weights,
                output_chunk,
                top_k,
            )

    return output


__all__ = ["fused_experts_int8"]
