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

import argparse
import difflib
import importlib.util
import statistics
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py"
MIDQ_FUNCTIONS = (
    "_int8_quantize_rows_resident_magic_kernel",
    "_int8_quantize_row_flat_magic_kernel",
    "_int8_quantize_rows_stats_kernel",
)
CASES = {
    "qwen": (131072, 512, False),
    "285b": (65536, 4096, True),
    "mixtral": (1024, 14336, True),
    "deepseek": (2048, 2048, False),
}
MOE_SHAPES = {
    "qwen": (16384, 256, 2048, 512, 8),
    "285b": (8192, 256, 4096, 4096, 8),
    "mixtral": (512, 8, 4096, 14336, 2),
    "deepseek": (256, 256, 7168, 2048, 8),
}


def candidate_source(variant):
    source = SOURCE.read_text()
    if variant == "saturate":
        conversion = 'return al.cast(rounded, tl.int8, overflow_mode="saturate")'
    elif variant == "direct":
        conversion = "return _cast_integral_half_to_int8(rounded.to(tl.float16))"
    else:
        raise ValueError(variant)
    marker = "\n\n_PERSISTENT_LAUNCH_LOCK = RLock()\n"
    helper = f"""


@triton.jit
def _round_to_int8_even_magic_variant(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    rounded = (x + 12582912.0) - 12582912.0
    {conversion}
"""
    if marker not in source:
        raise RuntimeError("Expected the Ascend persistent launch marker")
    if variant == "direct" and "def _cast_integral_half_to_int8(" not in source:
        # Allow replay on the pre-direct kernel without shadowing the production helper.
        helper = """


@tl.core.builtin
def _cast_integral_half_to_int8(value, _semantic=None):
    dtype = value.type.with_element_ty(tl.int8)
    handle = _semantic.builder.create_fp_to_si(
        value.handle, dtype.to_ir(_semantic.builder)
    )
    return tl.tensor(handle, dtype)
""" + helper
    source = source.replace(marker, helper + marker, 1)
    replacements = 0
    for name in MIDQ_FUNCTIONS:
        start = source.index(f"def {name}(")
        end = source.find("\n@triton.jit", start + 1)
        if end < 0:
            end = len(source)
        body = source[start:end]
        count = body.count("_round_to_int8_even_magic(")
        count += body.count("_round_to_int8_even_magic_direct(")
        if not count:
            raise RuntimeError(f"no MidQ conversion found in {name}")
        body = body.replace(
            "_round_to_int8_even_magic_direct(", "_round_to_int8_even_magic_variant("
        )
        body = body.replace(
            "_round_to_int8_even_magic(", "_round_to_int8_even_magic_variant("
        )
        source = source[:start] + body + source[end:]
        replacements += count
    if replacements != 4:
        raise RuntimeError(f"expected 4 MidQ callsites, got {replacements}")
    compile(source, str(SOURCE), "exec")
    return source


def write_patch(variant):
    source = SOURCE.read_text()
    candidate = candidate_source(variant)
    diff = difflib.unified_diff(
        source.splitlines(keepends=True),
        candidate.splitlines(keepends=True),
        fromfile=f"a/{SOURCE.relative_to(ROOT)}",
        tofile=f"b/{SOURCE.relative_to(ROOT)}",
    )
    print("".join(diff), end="")


def cpu_check():
    bits = np.arange(65536, dtype=np.uint16)
    halfway = np.arange(-128, 127, dtype=np.float32) + np.float32(0.5)
    values = np.concatenate(
        [
            bits.view(np.float16).astype(np.float32),
            (bits.astype(np.uint32) << 16).view(np.float32),
            halfway,
            np.nextafter(halfway, np.float32(-np.inf)),
            np.nextafter(halfway, np.float32(np.inf)),
            np.arange(-128, 128, dtype=np.float32),
        ]
    )
    with np.errstate(invalid="ignore"):
        clamped = np.clip(np.where(np.isnan(values), np.float32(0), values), -128, 127)
        rounded = (clamped + np.float32(12582912)) - np.float32(12582912)
    np.testing.assert_array_equal(rounded, np.rint(clamped))
    np.testing.assert_array_equal(
        rounded.astype(np.float16).astype(np.int8), np.rint(clamped).astype(np.int8)
    )
    # With a dynamic scale, test the extrema of each possible absolute row max.
    for peaks in (values[:65536], values[65536:131072]):
        with np.errstate(invalid="ignore"):
            scale = np.maximum(np.abs(peaks), np.float32(1e-10)) * np.float32(1.0 / 127)
            quotient = peaks / scale
            quotient = np.where(np.isnan(quotient), np.float32(0), quotient)
            magic = (quotient + np.float32(12582912)) - np.float32(12582912)
        np.testing.assert_array_equal(magic, np.rint(np.clip(quotient, -128, 127)))
    print(
        f"CPU checks passed for {len(values)} conversion inputs and both 16-bit row-max sweeps"
    )


def load_module(path):
    spec = importlib.util.spec_from_file_location("_ascend_midq_ab", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tile_stats(x):
    num_tiles = (x.shape[1] + 127) // 128
    amax = torch.empty(x.shape[0], num_tiles, device=x.device, dtype=torch.float32)
    nan = torch.empty_like(amax)
    for tile in range(num_tiles):
        values = x[:, tile * 128 : (tile + 1) * 128].float()
        amax[:, tile] = values.abs().amax(dim=1)
        nan[:, tile] = torch.where(values.isnan(), values, 0.0).sum(dim=1)
    return amax, nan


def special_input(columns, dtype):
    x = torch.randn(17, columns, device="npu", dtype=dtype)
    x[0].zero_()
    x[1].zero_()
    x[1, 0] = float("inf")
    x[2].zero_()
    x[2, 0] = float("-inf")
    x[3].zero_()
    x[3, 0] = float("nan")
    x[4].zero_()
    x[4, 0] = -0.0
    halfways = torch.tensor(
        [i + 0.5 for i in range(-127, 127)],
        device="npu",
        dtype=dtype,
    )
    x[5].zero_()
    x[5, 0] = 127.0
    x[5, 1 : 1 + halfways.numel()] = halfways
    return x


def assert_quant_equal(actual, expected):
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0, equal_nan=True)


def time_event(fn, repeat):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / repeat


def compare_latency(label, old, new, repeat):
    samples = [[], []]
    for order in ((0, 1), (1, 0), (0, 1), (1, 0)):
        for index in order:
            samples[index].append(time_event((old, new)[index], repeat))
    old_ms, new_ms = map(statistics.median, samples)
    print(
        f"{label}: old={old_ms:.6f} ms new={new_ms:.6f} ms "
        f"old/new={old_ms / new_ms:.6f}",
        flush=True,
    )


def run_npu(path, case_name, repeat, with_moe, compare_checkout):
    global torch
    import torch
    import torch_npu  # noqa: F401

    from flaggems_vllm.runtime.backend._ascend.ops import fused_moe_int8 as original

    if Path(original.__file__).resolve() != SOURCE:
        raise RuntimeError("Use PYTHONPATH=src:. to load the current checkout")
    candidate = load_module(path)
    if compare_checkout:
        original, candidate = candidate, original
        print(f"old={path} new={SOURCE}")
    torch.manual_seed(2026)
    for name in CASES:
        if case_name != "all" and name != case_name:
            continue
        rows, columns, use_stats = CASES[name]
        for dtype in (torch.bfloat16, torch.float16):
            for stats in ((False, True) if use_stats else (False,)):
                x = special_input(columns, dtype)
                stats_value = tile_stats(x) if stats else (None, None)
                expected = original._quantize_int8(x, *stats_value)
                actual = candidate._quantize_int8(x, *stats_value)
                assert_quant_equal(actual, expected)
                del x, stats_value, expected, actual
        torch.manual_seed(2026)
        x = torch.randn(rows, columns, device="npu", dtype=torch.bfloat16)
        stats_value = tile_stats(x) if use_stats else (None, None)
        expected = original._quantize_int8(x, *stats_value)
        actual = candidate._quantize_int8(x, *stats_value)
        assert_quant_equal(actual, expected)

        old_fn = partial(original._quantize_int8, x, *stats_value)
        new_fn = partial(candidate._quantize_int8, x, *stats_value)
        compare_latency(f"{name} independent MidQ", old_fn, new_fn, repeat)
        del old_fn, new_fn, x, stats_value, expected, actual
        torch.npu.empty_cache()

        if not with_moe:
            continue
        from benchmark.test_fused_moe_int8 import FusedMoEINT8Benchmark

        shape = MOE_SHAPES[name]
        torch.manual_seed(2026)
        bench = FusedMoEINT8Benchmark("fused_experts_impl", None, [torch.bfloat16])
        args = next(bench._int8_input_fn(shape, torch.bfloat16))
        old_moe = partial(original.fused_experts_int8, *args[:5], False, *args[5:])
        new_moe = partial(candidate.fused_experts_int8, *args[:5], False, *args[5:])
        expected = old_moe()
        actual = new_moe()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        compare_latency(f"{name} full MoE", old_moe, new_moe, repeat)
        del old_moe, new_moe, args, expected, actual
        torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--variant", choices=("saturate", "direct"))
    choice.add_argument(
        "--baseline",
        type=Path,
        help="Trusted local Python module to run as the old implementation against this checkout",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--patch", action="store_true")
    mode.add_argument("--npu", action="store_true")
    parser.add_argument("--case", choices=("all", *CASES), default="qwen")
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if (args.baseline or args.moe) and not args.npu:
        parser.error("--baseline and --moe require --npu")
    if args.patch:
        write_patch(args.variant)
        return
    cpu_check()
    if args.baseline:
        run_npu(
            args.baseline.resolve(strict=True), args.case, args.repeat, args.moe, True
        )
        return
    source = candidate_source(args.variant)
    print(f"{args.variant}: candidate syntax and four MidQ callsites passed")
    if args.npu:
        with tempfile.TemporaryDirectory(prefix="ascend-midq-") as directory:
            path = Path(directory) / f"fused_moe_int8_{args.variant}.py"
            path.write_text(source)
            run_npu(path, args.case, args.repeat, args.moe, False)


if __name__ == "__main__":
    main()
