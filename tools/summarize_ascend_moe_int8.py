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

"""Check the 25-shape Ascend W8A8 kernel benchmark against an arithmetic target."""

import argparse
import json
import math
import statistics
from pathlib import Path

# Each model is keyed by (experts, hidden size, intermediate size, top-k).
QWEN_TOKENS = (1036, 4435, 4108, 13422, 16384)
SUITE = {
    (8, 4096, 14336, 2): ("Mixtral", (1, 4, 16, 64, 128, 256, 512)),
    (256, 7168, 2048, 8): ("DeepSeek", (1, 4, 16, 64, 128, 256)),
    (256, 2048, 128, 8): ("Qwen I=128", QWEN_TOKENS),
    (256, 2048, 512, 8): ("Qwen I=512", QWEN_TOKENS),
    (256, 4096, 4096, 8): ("285B", (8192, 1)),
}


def read_speedups(path):
    report = json.loads(path.read_text())["fused_experts_impl"]
    if report["result"] != "passed":
        raise ValueError("Benchmark did not pass")
    (detail,) = report["details"]
    if detail["mode"] != "kernel" or detail["dtype"] != "torch.bfloat16":
        raise ValueError("Expected a BF16 kernel benchmark")
    ratios = {}
    for row in detail["result"]:
        hidden, w1, w2, weights, ids, *_ = row["shape_detail"]
        m, h = hidden
        e, _, i = w2
        k = ids[1]
        key = (e, h, i, k)
        if w1 != [e, 2 * i, h] or w2[1] != h or ids != weights or ids[0] != m:
            raise ValueError(f"Inconsistent input shapes for {m}, {key}")
        if row.get("error_msg") or (key, m) in ratios:
            raise ValueError(f"Failed or repeated case {m}, {key}")
        native, gems = row["latency_base"], row["latency"]
        if not all(math.isfinite(v) and v > 0 for v in (native, gems)):
            raise ValueError(f"Invalid latency for {m}, {key}")
        ratio = native / gems
        if not math.isclose(ratio, row["speedup"], rel_tol=1e-7):
            raise ValueError(f"Speedup mismatch for {m}, {key}")
        ratios[key, m] = ratio
    expected = {(key, m) for key, (_, sizes) in SUITE.items() for m in sizes}
    if ratios.keys() != expected:
        raise ValueError(f"Unexpected or missing cases {ratios.keys() ^ expected}")
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--target", type=float, default=0.95)
    args = parser.parse_args()
    try:
        ratios = read_speedups(args.report)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    for key, (name, sizes) in SUITE.items():
        mean = statistics.mean(ratios[key, m] for m in sizes)
        print(f"{name:12} n={len(sizes)} arithmetic={mean:.6f}x")
    overall = statistics.mean(ratios.values())
    passed = overall >= args.target
    print(
        f"Overall n={len(ratios)} arithmetic={overall:.9f}x "
        f"geometric={statistics.geometric_mean(ratios.values()):.6f}x "
        f"target={args.target}x {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
