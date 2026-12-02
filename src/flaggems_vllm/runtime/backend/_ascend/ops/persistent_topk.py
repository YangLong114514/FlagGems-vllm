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
# sort_impl codes accepted by sort_1d_pack (Ascend custom_ops registry).
_PSEGMERGE_SORT_S4096_K129_512 = 1
_PSEGMERGE_SORT_S4096_K1_128_K2048 = 2


def _psegmerge_sort_tmp_size(seg_len: int, topk: int, sort_impl: int) -> int:
    """UB workspace (fp32 elements) that sort_1d_pack needs for this path.

    Sized exactly rather than generously: over-sizing makes the backend spill UB
    to GM (device link then fails on an undefined `malloc`), while under-sizing
    fails with `ub overflow, requires ... bits while ... available` -- and a
    single k=2048 segment really does walk the 192 KB UB budget to the edge
    (1575680 of 1572864 bits).  Both variants were measured on device:

      S4096_K129_512 (k <= 1024): 4x1024 candidate runs + 1024-element chunk
        scratch + a 4*topk merge output.
      S4096_K1_128_K2048 (k > 1024): 9*CEIL_FACTOR(seg_len,32) floats, measured
        (36864 floats for a 4096 segment == 147456 of the 192 KB ABI UB).
    """
    n = (seg_len + 31) // 32 * 32
    if sort_impl == _PSEGMERGE_SORT_S4096_K129_512:
        return 4 * topk * 2 + 1024 * 4 + 4 * topk * 2
    if sort_impl == _PSEGMERGE_SORT_S4096_K1_128_K2048:
        return 9 * n
    return seg_len * 4


def _segmerge_sort_tmp_size(seg_len: int, sort_run_len: int, sort_impl: int) -> int:
    """UB workspace (in fp32 elements) required by sort_1d_pack.

    Mirrors the sizing rule published with the custom ops (see FlagTree
    python/tutorials/tle/custom/test_custom_ops.py, `_sort_tmp_size`).
    """
    if sort_impl == 0:  # SORT_IMPL_BASE
        return seg_len * 4
    if sort_impl == 2:  # SORT_IMPL_S4096_K1_128_K2048
        props_ab = seg_len * 2
        group_buf = 4 * 512 * 2
        return 2 * props_ab + 2 * group_buf + (2 * group_buf + 8)
    # SORT_IMPL_S4096_K129_512
    candidates = 4 * sort_run_len * 2
    chunk_tmp = 1024 * 4
    merge_out = 4 * sort_run_len * 2
    return candidates + chunk_tmp + merge_out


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
    lengths_ptr,
    props_ptr,
    out_ptr,
    next_n,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
):
    """One CTA per row: merge the SEGS proposal streams, emit TOPK indices.

    merge_exhaust_sort4 stops as soon as one way runs out and reports the
    per-way consumed counts; repeated rounds therefore append consecutive
    sorted prefixes until TOPK proposals are collected.
    """
    pid = tl.program_id(0)
    raw = tl.load(lengths_ptr + pid)
    if next_n > 1:
        N = raw - next_n + (pid % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    base = props_ptr + pid * SEGS * 2 * TOPK
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    for w in tl.static_range(0, 4):
        if w < SEGS:
            view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
            tle.dsa.copy(base + w * 2 * TOPK + tl.arange(0, 2 * TOPK), view, [2 * TOPK])
    l0 = TOPK
    l1 = TOPK if SEGS > 1 else 0
    l2 = TOPK if SEGS > 2 else 0
    l3 = TOPK if SEGS > 3 else 0
    c0 = tl.zeros((), dtype=tl.int32)
    c1 = tl.zeros((), dtype=tl.int32)
    c2 = tl.zeros((), dtype=tl.int32)
    c3 = tl.zeros((), dtype=tl.int32)
    got = tl.zeros((), dtype=tl.int32)
    cons = tl.zeros([4], dtype=tl.int32)
    idx4 = tl.arange(0, 4)
    for _ in tl.static_range(0, 4):
        if got < TOPK:
            # The op only emits the 2*TOPK float prefix of its output (an exhaustion
            # merge over ways of TOPK cannot yield more), so the span is sized 2*TOPK.
            # The previous 8*TOPK span cost an extra 64 KB of UB at k=2048 and pushed
            # this kernel over the 192 KB budget (measured: 2*TOPK compiles and merges
            # correctly).
            out_t = tl.zeros([2 * TOPK], dtype=tl.float32)
            out_t, cons = tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                tle.dsa.to_tensor(in_ub),
                SEGS,
                c0,
                TOPK + c1,
                2 * TOPK + c2,
                3 * TOPK + c3,
                l0,
                l1,
                l2,
                l3,
                out=[out_t, cons],
            )
            cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
            cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
            cons2 = tl.sum(tl.where(idx4 == 2, cons, 0))
            cons3 = tl.sum(tl.where(idx4 == 3, cons, 0))
            take = tl.minimum(cons0 + cons1 + cons2 + cons3, TOPK - got)
            c0 += cons0
            c1 += cons1
            c2 += cons2
            c3 += cons3
            l0 -= cons0
            l1 -= cons1
            l2 -= cons2
            l3 -= cons3
            oo = tl.arange(0, 2 * TOPK)
            tl.store(base + got * 2 + oo, out_t, mask=oo < take * 2)
            got += take
    s_ub = tle.dsa.alloc([2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(base + tl.arange(0, 2 * TOPK), s_ub, [2 * TOPK])
    dval = tl.zeros([TOPK], dtype=tl.float32)
    didx = tl.zeros([TOPK], dtype=tl.int32)
    dval, didx = tle.dsa.ascend.raw(
        "unpack_sort", tle.dsa.to_tensor(s_ub), TOPK, out=[dval, didx]
    )
    tl.store(out_ptr + pid * TOPK + tl.arange(0, TOPK), didx)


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
    tmp_sz = _segmerge_sort_tmp_size(_SEGMERGE_SEG, k, 1)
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
        SORT_IMPL=1,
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
# nv[t] is the number of valid proposals in slot t (TOPK after a segment sort,
# 0 for a skipped slot, `got` after a merge).  The merge op is always called with
# per-way lengths taken from nv, so unwritten slack in a level buffer is never
# handed to the op as data.  Feeding uninitialised buffer slack into
# merge_exhaust_sort4 makes the vector core fault (507035) on this stack.
# ---------------------------------------------------------------------------

_PSEGMERGE_GRID = 40
_PSEGMERGE_FANOUT = 4
_PSEGMERGE_PROP_BUDGET = 32768  # max rows * segments kept in the proposal buffer
# k=2048 needs 144 KiB of sort workspace for a full 4096-element segment.
# The input and output buffers would exceed the 192 KiB per-core UB limit,
# so it uses two half-segment sorts followed by a two-way merge.
_PSEGMERGE_BYTE_BUDGET = 2 << 30


def _psegmerge_sort_impl(k: int) -> int:
    """Device sort path for this k (see CUSTOM_OP_USAGE.md '排序路径')."""
    if k <= 1024:
        return _PSEGMERGE_SORT_S4096_K129_512
    return _PSEGMERGE_SORT_S4096_K1_128_K2048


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
    a sorted segment of a wide row, 0 for every slot of a row whose effective
    length is <= TOPK (those rows are written directly by the trivial path).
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
        if n_eff > TOPK:
            seg_off = seg * SEG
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
def _psegmerge_half_seg_sort(
    x_ptr,
    lengths_ptr,
    props_ptr,
    nv_ptr,
    stride,
    next_n,
    row_offset,
    total_tasks,
    halves,
    TOPK: tl.constexpr,
    SEG: tl.constexpr,
    HALF: tl.constexpr,
    GRID: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
):
    """Strided HALF-segment sort: one core loops over (row, half) tasks.

    The full-segment route for k > 1024 (``S4096_K1_128_K2048``) needs
    ``9 * CEIL_FACTOR(SEG, 32)`` floats of UB workspace and does not compile
    inside this kernel, so each 4096-element segment is fed to the sort op as
    two HALF-element halves.  A half still yields TOPK proposals, so the global
    top-TOPK of the segment is a 2-way merge of the two halves' proposals.

    Exactly one raw call per loop body: a second ``sort_1d_pack`` call inside the
    same ``tl.range`` body makes the Ascend backend crash, which is why the half
    (not the segment) is the task here.
    """
    pid = tl.program_id(0)
    src_ub = tle.dsa.alloc([HALF], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    seg_out = tle.dsa.alloc(
        [2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    for t in tl.range(pid, total_tasks, GRID):
        row = t // halves
        half = t % halves
        raw_len = tl.load(lengths_ptr + row)
        n_eff = tl.where(
            next_n > 1, raw_len - next_n + ((row_offset + row) % next_n) + 1, raw_len
        )
        seg_off = half * HALF
        # A half that covers any real data must still produce proposals: gating
        # on `n_eff > seg_off + TOPK` silently dropped the whole half whenever it
        # held fewer than TOPK elements, and nothing else writes those rows, so
        # the merge lost its smallest-ranked winner (measured: the k=2048 result
        # was exactly the true top-K shifted by one).
        if (n_eff > TOPK) & (n_eff > seg_off):
            offs = seg_off + tl.arange(0, HALF)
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
def _psegmerge_half_merge(
    src_ptr,
    nv_src_ptr,
    src_slots,
    dst_ptr,
    nv_dst_ptr,
    dst_slots,
    total_tasks,
    TOPK: tl.constexpr,
    GRID: tl.constexpr,
):
    """Pairwise merge of a row's proposal slots: (2i, 2i+1) -> slot i.

    A row of the half-proposal buffer holds ``2*segs`` slots -- the two halves of
    every segment -- so the row is reduced by repeatedly pairing adjacent slots.
    Each step stays a two-way merge, which is what the per-AI-Core buffer budget
    allows at k=2048 (a single ``2*segs``-way merge needs 1575168 bits while only
    1572864 are available).

    The previous form indexed a task as one whole row but merged only two ways
    unconditionally, so everything past the first segment's halves was silently
    dropped: measured 1000/2048 overlap at k=2048 with segs=2, missing exactly
    the 1048 true top-K indices that live in the second segment.
    """
    pid = tl.program_id(0)
    in_ub = tle.dsa.alloc(
        [2 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    out_ub = tle.dsa.alloc(
        [2 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    cons_ub = tle.dsa.alloc([4], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    io = tl.arange(0, 2 * 2 * TOPK)
    idx4 = tl.arange(0, 4)
    for t in tl.range(pid, total_tasks, GRID):
        row = t // dst_slots
        i = t % dst_slots
        a = 2 * i
        b = 2 * i + 1
        s_base = src_ptr + row * src_slots * 2 * TOPK
        n_base = nv_src_ptr + row * src_slots
        xv = tl.load(s_base + a * 2 * TOPK + io)
        tle.dsa.to_buffer(xv, space=tle.dsa.ascend.UB, bind_buffer=in_ub)
        tl.debug_barrier()
        l0 = tl.load(n_base + a)
        l1 = tl.where(b < src_slots, tl.load(n_base + b), 0)
        # One exhaustion merge stops as soon as a single way runs out, so it is
        # repeated with advancing cursors; the store is bounded so a round can
        # never write past the destination slot (2*TOPK floats).
        c0 = tl.zeros((), dtype=tl.int32)
        c1 = tl.zeros((), dtype=tl.int32)
        got = tl.zeros((), dtype=tl.int32)
        cons = tl.zeros([4], dtype=tl.int32)
        for _ in tl.static_range(0, 4):
            if got < TOPK and l0 + l1 > 0:
                merged, cons = tle.dsa.ascend.raw(
                    "merge_exhaust_sort4",
                    tle.dsa.to_tensor(in_ub),
                    2,
                    c0,
                    TOPK + c1,
                    0,
                    0,
                    l0,
                    l1,
                    0,
                    0,
                    out=[tle.dsa.to_tensor(out_ub), tle.dsa.to_tensor(cons_ub)],
                )
                cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
                cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
                take = tl.minimum(cons0 + cons1, TOPK - got)
                c0 += cons0
                c1 += cons1
                l0 -= cons0
                l1 -= cons1
                tl.store(
                    dst_ptr + (row * dst_slots + i) * 2 * TOPK + got * 2 + io,
                    merged,
                    mask=io < take * 2,
                )
                got += take
        tl.store(nv_dst_ptr + row * dst_slots + i, got)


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
):
    """One strided CTA per (row, group): 4-way exhaustion merge into TOPK slots.

    Way ``w`` of the group lives at proposal offset ``w * TOPK`` of ``src`` and
    holds ``nv_src[row * nsrc + w]`` valid proposals; only that prefix is ever
    described to the op.
    """
    pid = tl.program_id(0)
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    for t in tl.range(pid, total_tasks, GRID):
        row = t // ngrp
        grp = t % ngrp
        first = grp * 4
        ways = tl.minimum(4, nsrc - first)
        base = src_ptr + row * nsrc * 2 * TOPK
        nv_base = nv_src_ptr + row * nsrc
        for w in tl.static_range(0, 4):
            if w < ways:
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(
                    base + (first + w) * 2 * TOPK + tl.arange(0, 2 * TOPK),
                    view,
                    [2 * TOPK],
                )
        tl.debug_barrier()
        wi = tl.minimum(first, nsrc - 1)
        l0 = tl.load(nv_base + wi)
        wi = tl.minimum(first + 1, nsrc - 1)
        l1 = tl.where(first + 1 < nsrc, tl.load(nv_base + wi), 0)
        wi = tl.minimum(first + 2, nsrc - 1)
        l2 = tl.where(first + 2 < nsrc, tl.load(nv_base + wi), 0)
        wi = tl.minimum(first + 3, nsrc - 1)
        l3 = tl.where(first + 3 < nsrc, tl.load(nv_base + wi), 0)
        c0 = tl.zeros((), dtype=tl.int32)
        c1 = tl.zeros((), dtype=tl.int32)
        c2 = tl.zeros((), dtype=tl.int32)
        c3 = tl.zeros((), dtype=tl.int32)
        got = tl.zeros((), dtype=tl.int32)
        cons = tl.zeros([4], dtype=tl.int32)
        idx4 = tl.arange(0, 4)
        dst_base = dst_ptr + (row * ngrp + grp) * 2 * TOPK
        for _ in tl.static_range(0, 4):
            if got < TOPK and l0 + l1 + l2 + l3 > 0:
                out_t = tl.zeros([2 * TOPK], dtype=tl.float32)
                out_t, cons = tle.dsa.ascend.raw(
                    "merge_exhaust_sort4",
                    tle.dsa.to_tensor(in_ub),
                    ways,
                    c0,
                    TOPK + c1,
                    2 * TOPK + c2,
                    3 * TOPK + c3,
                    l0,
                    l1,
                    l2,
                    l3,
                    out=[out_t, cons],
                )
                cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
                cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
                cons2 = tl.sum(tl.where(idx4 == 2, cons, 0))
                cons3 = tl.sum(tl.where(idx4 == 3, cons, 0))
                take = tl.minimum(cons0 + cons1 + cons2 + cons3, TOPK - got)
                c0 += cons0
                c1 += cons1
                c2 += cons2
                c3 += cons3
                l0 -= cons0
                l1 -= cons1
                l2 -= cons2
                l3 -= cons3
                oo = tl.arange(0, 2 * TOPK)
                tl.store(dst_base + got * 2 + oo, out_t, mask=oo < take * 2)
                got += take
        tl.store(nv_dst_ptr + t, got)


@triton.jit
def _psegmerge_merge_final(
    src_ptr,
    nv_src_ptr,
    scratch_ptr,
    out_ptr,
    nsrc,
    num_rows,
    TOPK: tl.constexpr,
    GRID: tl.constexpr,
):
    """Last level: strided over rows, merge the remaining ways and unpack indices.

    Rows whose ways are all empty (effective length <= TOPK, already written by
    the trivial path) are skipped: ``got`` stays 0 and nothing is stored.
    """
    pid = tl.program_id(0)
    # Only FANOUT ways are resident at a time: with TOPK == 2048 the previous
    # "all nsrc ways at once" form needed 4*2*TOPK + 8*TOPK floats and did not
    # fit the UB budget (measured ub overflow).  Ways are merged in groups of
    # four and each group's result is written back over its first way, so the
    # way count shrinks 9 -> 3 -> 1 while the buffer stays at 4 ways.
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    oo = tl.arange(0, 2 * TOPK)
    for row in tl.range(pid, num_rows, GRID):
        row_base = src_ptr + row * nsrc * 2 * TOPK
        nv_base = nv_src_ptr + row * nsrc
        ng = (nsrc + 4 - 1) // 4
        for g in tl.range(0, ng):
            first = g * 4
            same = first == 0
            for w in tl.static_range(0, 4):
                if w < nsrc - first:
                    view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                    tle.dsa.copy(
                        row_base + (first + w) * 2 * TOPK + tl.arange(0, 2 * TOPK),
                        view,
                        [2 * TOPK],
                    )
            l0 = tl.load(nv_base + first)
            l1 = tl.load(nv_base + first + 1, mask=first + 1 < nsrc, other=0)
            l2 = tl.load(nv_base + first + 2, mask=first + 2 < nsrc, other=0)
            l3 = tl.load(nv_base + first + 3, mask=first + 3 < nsrc, other=0)
            c0 = tl.zeros((), dtype=tl.int32)
            c1 = tl.zeros((), dtype=tl.int32)
            c2 = tl.zeros((), dtype=tl.int32)
            c3 = tl.zeros((), dtype=tl.int32)
            got = tl.zeros((), dtype=tl.int32)
            cons = tl.zeros([4], dtype=tl.int32)
            idx4 = tl.arange(0, 4)
            for _ in tl.static_range(0, 4):
                if got < TOPK and l0 + l1 + l2 + l3 > 0:
                    out_t = tl.zeros([2 * TOPK], dtype=tl.float32)
                    out_t, cons = tle.dsa.ascend.raw(
                        "merge_exhaust_sort4",
                        tle.dsa.to_tensor(in_ub),
                        4,
                        c0,
                        TOPK + c1,
                        2 * TOPK + c2,
                        3 * TOPK + c3,
                        l0,
                        l1,
                        l2,
                        l3,
                        out=[out_t, cons],
                    )
                    cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
                    cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
                    cons2 = tl.sum(tl.where(idx4 == 2, cons, 0))
                    cons3 = tl.sum(tl.where(idx4 == 3, cons, 0))
                    take = tl.minimum(cons0 + cons1 + cons2 + cons3, TOPK - got)
                    c0 += cons0
                    c1 += cons1
                    c2 += cons2
                    c3 += cons3
                    l0 -= cons0
                    l1 -= cons1
                    l2 -= cons2
                    l3 -= cons3
                    tl.store(
                        row_base + (first * 2 + got * 2) + oo,
                        out_t,
                        mask=oo < take * 2,
                    )
                    got += take
            if same:
                tl.store(nv_base, got)
            else:
                tl.store(nv_base + first, got)
        # final pass over the (at most FANOUT) merged groups, then unpack
        first = 0
        for w in tl.static_range(0, 4):
            if w < ng:
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(
                    row_base + (first + w) * 2 * TOPK + tl.arange(0, 2 * TOPK),
                    view,
                    [2 * TOPK],
                )
        l0 = tl.load(nv_base + 0)
        l1 = tl.load(nv_base + 1, mask=ng > 1, other=0)
        l2 = tl.load(nv_base + 2, mask=ng > 2, other=0)
        l3 = tl.load(nv_base + 3, mask=ng > 3, other=0)
        c0 = tl.zeros((), dtype=tl.int32)
        c1 = tl.zeros((), dtype=tl.int32)
        c2 = tl.zeros((), dtype=tl.int32)
        c3 = tl.zeros((), dtype=tl.int32)
        got = tl.zeros((), dtype=tl.int32)
        cons = tl.zeros([4], dtype=tl.int32)
        idx4 = tl.arange(0, 4)
        row_scratch = scratch_ptr + row * 2 * TOPK
        for _ in tl.static_range(0, 4):
            if got < TOPK and l0 + l1 + l2 + l3 > 0:
                out_t = tl.zeros([2 * TOPK], dtype=tl.float32)
                out_t, cons = tle.dsa.ascend.raw(
                    "merge_exhaust_sort4",
                    tle.dsa.to_tensor(in_ub),
                    ng,
                    c0,
                    TOPK + c1,
                    2 * TOPK + c2,
                    3 * TOPK + c3,
                    l0,
                    l1,
                    l2,
                    l3,
                    out=[out_t, cons],
                )
                cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
                cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
                cons2 = tl.sum(tl.where(idx4 == 2, cons, 0))
                cons3 = tl.sum(tl.where(idx4 == 3, cons, 0))
                take = tl.minimum(cons0 + cons1 + cons2 + cons3, TOPK - got)
                c0 += cons0
                c1 += cons1
                c2 += cons2
                c3 += cons3
                l0 -= cons0
                l1 -= cons1
                l2 -= cons2
                l3 -= cons3
                tl.store(row_scratch + got * 2 + oo, out_t, mask=oo < take * 2)
                got += take
        if got > 0:
            acc = tle.dsa.subview(in_ub, [0], [2 * TOPK], [1])
            tle.dsa.copy(row_scratch + tl.arange(0, 2 * TOPK), acc, [2 * TOPK])
            tl.debug_barrier()
            dval = tl.zeros([TOPK], dtype=tl.float32)
            didx = tl.zeros([TOPK], dtype=tl.int32)
            dval, didx = tle.dsa.ascend.raw(
                "unpack_sort", tle.dsa.to_tensor(acc), TOPK, out=[dval, didx]
            )
            pos = tl.arange(0, TOPK)
            tl.store(out_ptr + row * TOPK + pos, tl.where(pos < got, didx, -1))


def _psegmerge_batch_rows(segs: int, k: int) -> int:
    """Size a row batch for the proposal buffers, processing at least one row."""
    groups = triton.cdiv(segs, _PSEGMERGE_FANOUT)
    # A slot holds 2*k fp32 values and one int32 count. Both routes also
    # reserve two merge-level buffers and 2*k floats of final scratch per row.
    slot_bytes = (2 * k + 1) * 4
    slots = segs + 2 * groups
    if k == 2048:
        slots += 2 * segs  # both half-segment proposals live until the first merge
    rows = _PSEGMERGE_BYTE_BUDGET // (slots * slot_bytes + 2 * k * 4)
    if k != 2048:
        rows = min(rows, _PSEGMERGE_PROP_BUDGET // segs)
    return max(1, rows)


def _persistent_topk_segmerge_persistent_half(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
    row_offset: int = 0,
) -> None:
    """`segmerge_persistent_half`: for k > 1024, sort each 4096 segment as two
    halves, then merge the two HALF proposal streams back into the segment slot.

    The full-segment sort route for k > 1024 needs 144 KB of UB workspace (measured
    on device, and a minimal single-CTA probe of the same sort overflows too),
    while the half route needs 72 KB and only ever writes 2*k floats per sort.
    """
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    halves = 2 * segs
    half_len = _SEGMERGE_SEG // 2
    props = torch.empty(
        (num_rows, halves, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_half = torch.empty((num_rows, halves), device=logits.device, dtype=torch.int32)
    first_groups = (segs + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
    buf_a = torch.empty(
        (num_rows, first_groups, 2 * k), device=logits.device, dtype=torch.float32
    )
    buf_b = torch.empty(
        (num_rows, first_groups, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_a = torch.empty(
        (num_rows, first_groups), device=logits.device, dtype=torch.int32
    )
    nv_b = torch.empty(
        (num_rows, first_groups), device=logits.device, dtype=torch.int32
    )
    nv_seg = torch.empty((num_rows, segs), device=logits.device, dtype=torch.int32)
    seg_props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    scratch = torch.empty((num_rows, 2 * k), device=logits.device, dtype=torch.float32)
    tmp_sz = _psegmerge_sort_tmp_size(half_len, k, _PSEGMERGE_SORT_S4096_K1_128_K2048)
    _psegmerge_half_seg_sort[(_PSEGMERGE_GRID,)](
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
        SEG=_SEGMERGE_SEG,
        HALF=half_len,
        GRID=_PSEGMERGE_GRID,
        TMP_SZ=tmp_sz,
        SORT_IMPL=_PSEGMERGE_SORT_S4096_K1_128_K2048,
    )
    # the merge reads both halves of a row from props and writes the segment
    # slots into a separate buffer (a strided view of props would have the
    # neighbouring halves overwrite each other).
    # Reduce the row's 2*segs half slots to one slot (the segment layout the
    # rest of the pipeline expects) by pairing adjacent slots, repeatedly.  One
    # launch per level; every merge stays two-way.
    cur, nv_cur, cur_slots = props, nv_half, halves
    while cur_slots > segs:
        nxt = (cur_slots + 1) // 2
        if nxt >= cur_slots:
            break
        # ping-pong through the caller-sized buffers, writing the final level
        # straight into seg_props
        if nxt == segs:
            dst, nv_dst = seg_props, nv_seg
        else:
            dst, nv_dst = (buf_a, nv_a) if cur is props else (buf_b, nv_b)
        _psegmerge_half_merge[(_PSEGMERGE_GRID,)](
            cur,
            nv_cur,
            cur_slots,
            dst,
            nv_dst,
            nxt,
            num_rows * nxt,
            TOPK=k,
            GRID=_PSEGMERGE_GRID,
        )
        cur, nv_cur, cur_slots = dst, nv_dst, nxt
    cur, nv_cur, nsrc, use_a = seg_props, nv_seg, segs, True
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
        )
        cur, nv_cur, nsrc, use_a = dst, nv_dst, ngrp, not use_a
    _psegmerge_merge_final[(_PSEGMERGE_GRID,)](
        cur, nv_cur, scratch, output, nsrc, num_rows, TOPK=k, GRID=_PSEGMERGE_GRID
    )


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
    first_groups = (segs + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
    buf_a = torch.empty(
        (num_rows, first_groups, 2 * k), device=logits.device, dtype=torch.float32
    )
    buf_b = torch.empty(
        (num_rows, first_groups, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_a = torch.empty(
        (num_rows, first_groups), device=logits.device, dtype=torch.int32
    )
    nv_b = torch.empty(
        (num_rows, first_groups), device=logits.device, dtype=torch.int32
    )
    scratch = torch.empty((num_rows, 2 * k), device=logits.device, dtype=torch.float32)
    sort_impl = _psegmerge_sort_impl(k)
    tmp_sz = _psegmerge_sort_tmp_size(_SEGMERGE_SEG, k, sort_impl)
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
    cur, nv_cur, nsrc, use_a = props, nv_props, segs, True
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
        )
        cur, nv_cur, nsrc, use_a = dst, nv_dst, ngrp, not use_a
    _psegmerge_merge_final[(_PSEGMERGE_GRID,)](
        cur, nv_cur, scratch, output, nsrc, num_rows, TOPK=k, GRID=_PSEGMERGE_GRID
    )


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
