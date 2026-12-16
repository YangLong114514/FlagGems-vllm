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

"""Compare two Ascend W8A8 MoE implementations with identical inputs on one NPU.

Run from the repository root with PYTHONPATH=src:. and provide a trusted
snapshot of the old fused_moe_int8.py. Timings include all MoE kernels in each
graph. Use the official kernel benchmark for Native / FlagGems speedups.
"""

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from benchmark.test_fused_moe_int8 import FusedMoEINT8Benchmark
from flaggems_vllm.runtime.backend._ascend.ops import fused_moe_int8

# Tokens, experts, hidden width, intermediate width, top-k.
SHAPES = (
    (1, 8, 4096, 14336, 2),
    (1, 256, 7168, 2048, 8),
    (1, 256, 4096, 4096, 8),
    (1036, 256, 2048, 128, 8),
)


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("moe_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture(module, args):
    def run():
        return module.fused_experts_int8(*args[:5], False, *args[5:])

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    return graph, output


def time_graph(graph, repeats):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / repeats


def compare(shape, baseline, options):
    tokens, experts, _, width, topk = shape
    torch.manual_seed(options.seed)
    args = next(FusedMoEINT8Benchmark._int8_input_fn(None, shape, torch.bfloat16))
    old, expected = capture(baseline, args)
    new, actual = capture(fused_moe_int8, args)
    ids = args[4]
    ratios = []
    for trial in range(options.routes):
        if trial:
            scores = torch.rand(tokens, experts, device=ids.device)
            ids.copy_(scores.topk(topk, dim=1).indices)
        for _ in range(3):
            old.replay()
            new.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        samples = {old: [], new: []}
        for turn in range(options.rounds):
            for graph in ((old, new) if turn % 2 == 0 else (new, old)):
                samples[graph].append(time_graph(graph, options.repeats))
        before = statistics.median(samples[old])
        after = statistics.median(samples[new])
        ratios.append(before / after)
        print(
            f"I={width} M={tokens} route={trial} old={before:.6f} ms "
            f"new={after:.6f} ms ratio={ratios[-1]:.6f}x"
        )
    print(f"I={width} M={tokens} median={statistics.median(ratios):.6f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--routes", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=24)
    options = parser.parse_args()
    if not options.baseline.is_file() or options.baseline.suffix != ".py":
        parser.error("baseline must be a Python source file")
    if min(options.routes, options.rounds, options.repeats) < 1 or options.rounds % 2:
        parser.error("counts must be positive and rounds must be even")
    baseline = load_baseline(options.baseline)
    for shape in SHAPES:
        compare(shape, baseline, options)
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
