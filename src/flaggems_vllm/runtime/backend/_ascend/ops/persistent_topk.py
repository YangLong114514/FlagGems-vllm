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

"""Ascend persistent_topk using the TLE segment-sort and merge custom ops.

Rows with at most k valid entries write their indices directly. Wider rows
are sorted in 4096-element segments, using half segments for k=2048 to fit
the on-chip sort workspace. Large batches share the same merge kernels and
are split into row batches to limit temporary storage.
"""

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle
except ImportError:
    # The backend imports this module when registering all Ascend operators.
    # The sort bindings are required when persistent_topk actually sorts rows.
    tle = None


@triton.jit
def _write_trivial_rows(
    lengths_ptr, out_ptr, next_n, TOPK: tl.constexpr, BLOCK: tl.constexpr
):
    """Rows with effective length <= TOPK are written directly (grid=num_rows)."""
    row = tl.program_id(0)
    raw = tl.load(lengths_ptr + row)
    if next_n > 1:
        N = raw - next_n + (row % next_n) + 1
    else:
        N = raw
    if N > TOPK:
        return  # The segment-sort kernels handle this row.
    lane = tl.arange(0, BLOCK)
    row_out = out_ptr + row * TOPK
    n_chunks: tl.constexpr = (TOPK + BLOCK - 1) // BLOCK
    for c in tl.static_range(0, n_chunks):
        pos = c * BLOCK + lane
        tl.store(row_out + pos, pos, mask=pos < N)
        tl.store(row_out + pos, -1, mask=(pos >= N) & (pos < TOPK))


_SEGMERGE_SEG = 4096
_SEGMERGE_MAX_SEGS = 4
_SEGMERGE_K = 512


def _segmerge_sort_config(seg: int, k: int) -> tuple[int, int]:
    """Return the sort_1d_pack implementation and its fp32 scratch size."""
    # Only the 4096-element, k=512 case uses the 4x1024 specialization.
    if seg == _SEGMERGE_SEG and k == _SEGMERGE_K:
        return 1, 16 * k + 4096
    return 0, 4 * seg


@triton.jit
def _segmerge_seg_sort(
    x_ptr,
    lengths_ptr,
    props_ptr,
    stride,
    next_n,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
    SEG: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
):
    """One CTA per (row, segment): sort the segment, emit TOPK proposals.

    Lanes beyond the row's effective length load -inf, so the caller's stride
    and max_seq_len need no padding. Trivial rows are written by
    _write_trivial_rows and skipped here.
    """
    pid = tl.program_id(0)
    seg = pid % SEGS
    row = pid // SEGS
    raw = tl.load(lengths_ptr + row)
    if next_n > 1:
        N = raw - next_n + (row % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    seg_off = seg * SEG
    lane = tl.arange(0, SEG)
    offs = seg_off + lane
    m = offs < N
    x = tl.load(x_ptr + row * stride + offs, mask=m, other=float("-inf"))
    src_ub = tle.dsa.alloc([SEG], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(x, space=tle.dsa.ascend.UB, bind_buffer=src_ub)
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    props = tl.zeros([2 * TOPK], dtype=tl.float32)
    props = tle.dsa.ascend.raw(
        "sort_1d_pack",
        tle.dsa.to_tensor(src_ub),
        tmp,
        True,
        TOPK,
        seg_off,
        SORT_IMPL,
        out=props,
    )
    tl.store(props_ptr + pid * 2 * TOPK + tl.arange(0, 2 * TOPK), props)


@triton.jit
def _segmerge_merge_unpack(
    lengths_ptr, props_ptr, out_ptr, next_n, TOPK: tl.constexpr, SEGS: tl.constexpr
):
    row = tl.program_id(0)
    n = tl.load(lengths_ptr + row)
    if next_n > 1:
        n = n - next_n + (row % next_n) + 1
    if n <= TOPK:
        return
    slots: tl.constexpr = triton.next_power_of_2(SEGS) * 2 * TOPK
    src = tle.dsa.alloc([slots], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    dst = tle.dsa.alloc([slots], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    base = props_ptr + row * SEGS * 2 * TOPK
    for w in tl.static_range(0, SEGS):
        view = tle.dsa.subview(src, [w * 2 * TOPK], [2 * TOPK], [1])
        tle.dsa.copy(base + w * 2 * TOPK + tl.arange(0, 2 * TOPK), view, [2 * TOPK])
    tl.debug_barrier()
    tle.dsa.ascend.raw(
        "merge_exhaust_sort4",
        tle.dsa.to_tensor(src),
        SEGS,
        0,
        TOPK,
        2 * TOPK,
        3 * TOPK,
        TOPK,
        TOPK if SEGS > 1 else 0,
        TOPK if SEGS > 2 else 0,
        TOPK if SEGS > 3 else 0,
        out=[tle.dsa.to_tensor(dst), tl.zeros([4], tl.int32)],
    )
    tl.debug_barrier()
    prefix = tle.dsa.to_tensor(tle.dsa.subview(dst, [0], [2 * TOPK], [1]))
    _, indices = tle.dsa.ascend.raw(
        "unpack_sort",
        prefix,
        TOPK,
        out=[tl.zeros([TOPK], tl.float32), tl.zeros([TOPK], tl.int32)],
    )
    tl.store(out_ptr + row * TOPK + tl.arange(0, TOPK), indices)


def _persistent_topk_segmerge(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
) -> None:
    """Run the `segmerge` (segment sort + k-way merge) route for one batch of wide rows."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    sort_impl, tmp_sz = _segmerge_sort_config(_SEGMERGE_SEG, k)
    _segmerge_seg_sort[(num_rows * segs,)](
        logits,
        seq_lens,
        props,
        stride,
        next_n,
        TOPK=k,
        SEGS=segs,
        SEG=_SEGMERGE_SEG,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
    )
    _segmerge_merge_unpack[(num_rows,)](
        seq_lens, props, output, next_n, TOPK=k, SEGS=segs
    )


# ---------------------------------------------------------------------------
# route `segmerge_persistent`: persistent-form segment sort + multi-level merge
#
# Every kernel keeps a FIXED grid equal to the physical core count (40) and
# strides inside the core (`for task in range(pid, total, GRID)`), i.e. the
# persistent form:
#   kernel A          : stride over (row, segment) tasks, sort each 4096 segment
#                       with the native sort_1d_pack op -> TOPK proposals each
#   kernel B (levels) : stride over (row, group) tasks, 4-way exhaustion merge
#                       per group, shrinking segments -> groups -> ... -> 1
#   kernel B (final)  : stride over rows, merge the remaining ways, unpack indices
#
# Levels are separated by kernel boundaries (the do_bench_npu acceptance metric
# counts device kernel time only), which keeps every kernel in the persistent
# form without needing a cross-core barrier.
#
# Every proposal buffer carries a companion int32 "proposal count" (nv) buffer:
# nv[t] is TOPK for a populated slot (including padding) and 0 for a skipped
# slot. This invariant also holds after each merge. The merge op is called with
# per-way lengths taken from nv, so unwritten slack in a level buffer is never
# handed to the op as data.  Feeding uninitialised buffer slack into
# merge_exhaust_sort4 makes the vector core fault (507035) on this stack.
# ---------------------------------------------------------------------------

_PSEGMERGE_GRID = 40
_PSEGMERGE_FANOUT = 4
_PSEGMERGE_PROP_BUDGET = 32768  # max rows * segments kept in the proposal buffer
_PSEGMERGE_BYTE_BUDGET = 2 << 30


@triton.jit
def _psegmerge_seg_sort(
    x_ptr,
    lengths_ptr,
    props_ptr,
    nv_ptr,
    stride,
    next_n,
    row_offset,
    total_tasks,
    nsegs,
    TOPK: tl.constexpr,
    SEG: tl.constexpr,
    GRID: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
):
    """Strided segment sort: one core loops over (row, segment) tasks.

    ``nv_ptr[t]`` publishes how many proposals slot ``t`` really holds: TOPK for
    a sorted segment and 0 for an empty segment or a row written directly.
    """
    pid = tl.program_id(0)
    src_ub = tle.dsa.alloc([SEG], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    seg_out = tle.dsa.alloc(
        [2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    for t in tl.range(pid, total_tasks, GRID):
        row = t // nsegs
        seg = t % nsegs
        raw_len = tl.load(lengths_ptr + row)
        n_eff = tl.where(
            next_n > 1, raw_len - next_n + ((row_offset + row) % next_n) + 1, raw_len
        )
        seg_off = seg * SEG
        if (n_eff > TOPK) & (seg_off < n_eff):
            offs = seg_off + tl.arange(0, SEG)
            valid = offs < n_eff
            xv = tl.load(x_ptr + row * stride + offs, mask=valid, other=float("-inf"))
            tle.dsa.to_buffer(xv, space=tle.dsa.ascend.UB, bind_buffer=src_ub)
            tl.debug_barrier()
            props = tle.dsa.ascend.raw(
                "sort_1d_pack",
                tle.dsa.to_tensor(src_ub),
                tmp,
                True,
                TOPK,
                seg_off,
                SORT_IMPL,
                out=tle.dsa.to_tensor(seg_out),
            )
            tl.store(props_ptr + t * 2 * TOPK + tl.arange(0, 2 * TOPK), props)
            tl.store(nv_ptr + t, TOPK + tl.zeros((), dtype=tl.int32))
        else:
            tl.store(nv_ptr + t, tl.zeros((), dtype=tl.int32))


@triton.jit
def _psegmerge_merge_level(
    src_ptr,
    nv_src_ptr,
    dst_ptr,
    nv_dst_ptr,
    nsrc,
    ngrp,
    total_tasks,
    TOPK: tl.constexpr,
    GRID: tl.constexpr,
    FANOUT: tl.constexpr = 4,
    FINAL: tl.constexpr = False,
):
    """Merge full proposal slots. The final level writes indices directly."""
    src = tle.dsa.alloc(
        [FANOUT * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    dst = tle.dsa.alloc(
        [FANOUT * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    for t in tl.range(tl.program_id(0), total_tasks, GRID):
        row = t // ngrp
        first = (t % ngrp) * FANOUT
        ways = tl.minimum(FANOUT, nsrc - first)
        slot = row * nsrc + first
        counts = nv_src_ptr + slot
        l0 = tl.load(counts)
        l1 = tl.load(counts + 1, mask=ways > 1, other=0)
        if FANOUT == 4:
            l2 = tl.load(counts + 2, mask=ways > 2, other=0)
            l3 = tl.load(counts + 3, mask=ways > 3, other=0)
        else:
            l2 = 0
            l3 = 0
        has_data = (l0 + l1 + l2 + l3) > 0
        if has_data:
            for w in tl.static_range(0, FANOUT):
                if w < ways:
                    view = tle.dsa.subview(src, [w * 2 * TOPK], [2 * TOPK], [1])
                    tle.dsa.copy(
                        src_ptr + (slot + w) * 2 * TOPK + tl.arange(0, 2 * TOPK),
                        view,
                        [2 * TOPK],
                    )
            tl.debug_barrier()
            tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                tle.dsa.to_tensor(src),
                ways,
                0,
                TOPK,
                2 * TOPK,
                3 * TOPK,
                l0,
                l1,
                l2,
                l3,
                out=[tle.dsa.to_tensor(dst), tl.zeros([4], tl.int32)],
            )
            tl.debug_barrier()
            prefix = tle.dsa.to_tensor(tle.dsa.subview(dst, [0], [2 * TOPK], [1]))
            if FINAL:
                _, indices = tle.dsa.ascend.raw(
                    "unpack_sort",
                    prefix,
                    TOPK,
                    out=[tl.zeros([TOPK], tl.float32), tl.zeros([TOPK], tl.int32)],
                )
                tl.store(dst_ptr + row * TOPK + tl.arange(0, TOPK), indices)
            else:
                tl.store(dst_ptr + t * 2 * TOPK + tl.arange(0, 2 * TOPK), prefix)
            tl.debug_barrier()
        if not FINAL:
            tl.store(nv_dst_ptr + t, tl.where(has_data, TOPK, 0))


def _psegmerge_batch_rows(segs: int, k: int) -> int:
    """Size a row batch for the proposal buffers, processing at least one row."""
    groups = triton.cdiv(segs, _PSEGMERGE_FANOUT)
    # A slot holds 2*k fp32 values and one int32 count. Both routes also
    # reserve two merge-level buffers per row.
    slot_bytes = (2 * k + 1) * 4
    slots = segs + 2 * groups
    if k == 2048:
        slots += 2 * segs  # both half-segment proposals live until the first merge
    rows = _PSEGMERGE_BYTE_BUDGET // (slots * slot_bytes)
    if k != 2048:
        rows = min(rows, _PSEGMERGE_PROP_BUDGET // segs)
    return max(1, rows)


def _merge_segments(props, counts, output, k):
    num_rows, segs = counts.shape
    first_groups = (segs + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
    buf_a = torch.empty(
        (num_rows, first_groups, 2 * k), device=props.device, dtype=torch.float32
    )
    buf_b = torch.empty(
        (num_rows, first_groups, 2 * k), device=props.device, dtype=torch.float32
    )
    nv_a = torch.empty((num_rows, first_groups), device=props.device, dtype=torch.int32)
    nv_b = torch.empty((num_rows, first_groups), device=props.device, dtype=torch.int32)
    cur, nv_cur, nsrc, use_a = props, counts, segs, True
    while nsrc > _PSEGMERGE_FANOUT:
        ngrp = (nsrc + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
        dst = buf_a if use_a else buf_b
        nv_dst = nv_a if use_a else nv_b
        _psegmerge_merge_level[(_PSEGMERGE_GRID,)](
            cur,
            nv_cur,
            dst,
            nv_dst,
            nsrc,
            ngrp,
            num_rows * ngrp,
            TOPK=k,
            GRID=_PSEGMERGE_GRID,
            multibuffer=False,
        )
        cur, nv_cur, nsrc, use_a = dst, nv_dst, ngrp, not use_a
    _psegmerge_merge_level[(_PSEGMERGE_GRID,)](
        cur,
        nv_cur,
        output,
        None,
        nsrc,
        1,
        num_rows,
        TOPK=k,
        GRID=_PSEGMERGE_GRID,
        FINAL=True,
        multibuffer=False,
    )


def _persistent_topk_segmerge_persistent_half(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
    row_offset: int = 0,
) -> None:
    """Sort two 2048-element halves per segment and merge their proposals."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    halves = 2 * segs
    half_len = _SEGMERGE_SEG // 2
    props = torch.empty(
        (num_rows, halves, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_half = torch.empty((num_rows, halves), device=logits.device, dtype=torch.int32)
    nv_seg = torch.empty((num_rows, segs), device=logits.device, dtype=torch.int32)
    seg_props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    sort_impl, tmp_sz = _segmerge_sort_config(half_len, k)
    _psegmerge_seg_sort[(_PSEGMERGE_GRID,)](
        logits,
        seq_lens,
        props,
        nv_half,
        stride,
        next_n,
        row_offset,
        num_rows * halves,
        halves,
        TOPK=k,
        SEG=half_len,
        GRID=_PSEGMERGE_GRID,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
    )
    _psegmerge_merge_level[(_PSEGMERGE_GRID,)](
        props,
        nv_half,
        seg_props,
        nv_seg,
        halves,
        segs,
        num_rows * segs,
        TOPK=k,
        GRID=_PSEGMERGE_GRID,
        FANOUT=2,
        multibuffer=False,
    )
    _merge_segments(seg_props, nv_seg, output, k)


def _persistent_topk_segmerge_persistent(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
    row_offset: int = 0,
) -> None:
    """Sort full segments on a fixed grid, then merge their proposals."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_props = torch.empty((num_rows, segs), device=logits.device, dtype=torch.int32)
    sort_impl, tmp_sz = _segmerge_sort_config(_SEGMERGE_SEG, k)
    _psegmerge_seg_sort[(_PSEGMERGE_GRID,)](
        logits,
        seq_lens,
        props,
        nv_props,
        stride,
        next_n,
        row_offset,
        num_rows * segs,
        segs,
        TOPK=k,
        SEG=_SEGMERGE_SEG,
        GRID=_PSEGMERGE_GRID,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
    )
    _merge_segments(props, nv_props, output, k)


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int = 512,
    max_seq_len: int | None = None,
) -> None:
    # --- metadata-only host: asserts, views, kernel launches ---
    assert logits.device.type == "npu", "persistent_topk: logits must be NPU tensor"
    assert lengths.device.type == "npu", "persistent_topk: lengths must be NPU tensor"
    assert output.device.type == "npu", "persistent_topk: output must be NPU tensor"
    assert logits.dtype == torch.float32, "persistent_topk: only float32 supported"
    assert lengths.dtype == torch.int32, "persistent_topk: lengths must be int32"
    assert output.dtype == torch.int32, "persistent_topk: output must be int32"
    assert logits.dim() == 2, "persistent_topk: logits must be 2D"
    assert lengths.dim() in (1, 2), "persistent_topk: lengths must be 1D or 2D"
    assert lengths.is_contiguous(), "persistent_topk: lengths must be contiguous"
    assert output.dim() == 2, "persistent_topk: output must be 2D"
    assert k in (512, 1024, 2048), f"persistent_topk supports k=512/1024/2048, got {k}"

    num_rows = logits.size(0)
    stride = logits.stride(0)
    next_n = 1 if lengths.dim() == 1 else lengths.size(1)
    seq_lens = lengths if lengths.dim() == 1 else lengths.view(-1)
    assert seq_lens.numel() == num_rows
    assert output.size(0) == num_rows and output.size(1) == k

    if num_rows == 0:
        return

    # Bound the number of segments by the physical row width.
    msl = min(max_seq_len or stride, logits.size(1))
    if msl > k:
        # Importing the registry enables sort_1d_pack, merge_exhaust_sort4 and
        # unpack_sort. Missing bindings and JIT/launch errors propagate to the caller.
        from triton.experimental.tle.language.dsa.ascend import custom_ops  # noqa: F401

    _write_trivial_rows[(num_rows,)](seq_lens, output, next_n, TOPK=k, BLOCK=1024)
    if msl <= k:
        return

    segs = triton.cdiv(msl, _SEGMERGE_SEG)
    if k == _SEGMERGE_K and segs <= _SEGMERGE_MAX_SEGS:
        _persistent_topk_segmerge(logits, seq_lens, output, k, msl, next_n)
        return

    launch = (
        _persistent_topk_segmerge_persistent_half
        if k == 2048
        else _persistent_topk_segmerge_persistent
    )
    batch_rows = _psegmerge_batch_rows(segs, k)
    if num_rows <= batch_rows:
        launch(logits, seq_lens, output, k, msl, next_n)
        return

    for start in range(0, num_rows, batch_rows):
        rows = slice(start, start + batch_rows)
        launch(logits[rows], seq_lens[rows], output[rows], k, msl, next_n, start)
