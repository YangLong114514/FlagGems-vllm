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
import tempfile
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
    helper = f'''


@tl.core.builtin
def _cast_integral_half_to_int8(value, _semantic=None):
    dtype = value.type.with_element_ty(tl.int8)
    handle = _semantic.builder.create_fp_to_si(
        value.handle, dtype.to_ir(_semantic.builder)
    )
    return tl.tensor(handle, dtype)


@triton.jit
def _round_to_int8_even_magic_variant(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    rounded = (x + 12582912.0) - 12582912.0
    {conversion}
'''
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
    rng = np.random.default_rng(2026)
    values = [np.arange(-128, 128, dtype=np.float32)]
    halfway = np.arange(-128, 127, dtype=np.float32) + 0.5
    values.extend(
        [
            halfway,
            np.nextafter(halfway, -np.inf, dtype=np.float32),
            np.nextafter(halfway, np.inf, dtype=np.float32),
            np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=np.float32),
            rng.normal(size=131072).astype(np.float32),
        ]
    )
    for array in values:
        clamped = np.nan_to_num(array, nan=0.0).clip(-128, 127)
        rounded = np.rint(clamped)
        assert np.array_equal(rounded, np.rint(clamped))
        direct = rounded.astype(np.float16).astype(np.int8)
        assert np.array_equal(direct, rounded.astype(np.int8))
    print(f"CPU checks passed for {sum(len(x) for x in values)} inputs")


def load_candidate(variant):
    source = candidate_source(variant)
    with tempfile.TemporaryDirectory(prefix=f"ascend-midq-{variant}-") as directory:
        path = Path(directory) / f"fused_moe_int8_{variant}.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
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
        [-128.0] + [i + 0.5 for i in range(-128, 127)] + [127.0],
        device="npu",
        dtype=dtype,
    )
    x[5].zero_()
    x[5, 0] = 127.0
    x[5, 1 : 1 + halfways.numel()] = halfways
    return x


def assert_quant_equal(actual, expected):
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(
        actual[1], expected[1], rtol=0, atol=0, equal_nan=True
    )


def time_event(fn, repeat):
    for _ in range(3):
        result = fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        result = fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / repeat, result


def run_npu(variant, case_name, repeat, with_moe):
    global torch
    import torch
    import torch_npu  # noqa: F401
    from flaggems_vllm.runtime.backend._ascend.ops import fused_moe_int8 as original

    candidate = load_candidate(variant)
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

        old_fn = lambda: original._quantize_int8(x, *stats_value)
        new_fn = lambda: candidate._quantize_int8(x, *stats_value)
        old_samples, new_samples = [], []
        for reverse in (False, True):
            first, second = (new_fn, old_fn) if reverse else (old_fn, new_fn)
            first_ms, _ = time_event(first, repeat)
            second_ms, _ = time_event(second, repeat)
            if reverse:
                new_samples.append(first_ms)
                old_samples.append(second_ms)
            else:
                old_samples.append(first_ms)
                new_samples.append(second_ms)
        old_ms = statistics.median(old_samples)
        new_ms = statistics.median(new_samples)
        print(
            f"{name} independent MidQ: old={old_ms:.6f} ms "
            f"new={new_ms:.6f} ms old/new={old_ms / new_ms:.6f}",
            flush=True,
        )
        del x, stats_value, expected, actual
        torch.npu.empty_cache()

        if not with_moe:
            continue
        from benchmark.test_fused_moe_int8 import FusedMoEINT8Benchmark

        shape = MOE_SHAPES[name]
        torch.manual_seed(2026)
        args = next(FusedMoEINT8Benchmark._int8_input_fn(None, shape, torch.bfloat16))
        old_moe = lambda: original.fused_experts_int8(
            *args[:5], False, *args[5:]
        )
        new_moe = lambda: candidate.fused_experts_int8(
            *args[:5], False, *args[5:]
        )
        expected = old_moe()
        actual = new_moe()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        old_samples, new_samples = [], []
        for reverse in (False, True):
            first, second = (new_moe, old_moe) if reverse else (old_moe, new_moe)
            first_ms, _ = time_event(first, repeat)
            second_ms, _ = time_event(second, repeat)
            if reverse:
                new_samples.append(first_ms)
                old_samples.append(second_ms)
            else:
                old_samples.append(first_ms)
                new_samples.append(second_ms)
        old_ms = statistics.median(old_samples)
        new_ms = statistics.median(new_samples)
        print(
            f"{name} full MoE: old={old_ms:.6f} ms new={new_ms:.6f} ms "
            f"old/new={old_ms / new_ms:.6f}",
            flush=True,
        )
        del args, expected, actual
        torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("saturate", "direct"), required=True)
    parser.add_argument("--patch", action="store_true")
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--case", choices=("all", *CASES), default="qwen")
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    cpu_check()
    if args.patch:
        write_patch(args.variant)
    else:
        candidate_source(args.variant)
        print(f"{args.variant}: candidate syntax and four MidQ callsites passed")
    if args.npu:
        run_npu(args.variant, args.case, args.repeat, args.moe)


if __name__ == "__main__":
    main()
