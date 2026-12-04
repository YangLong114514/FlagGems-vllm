# Minimal fused-MoE runner for mcTracer / mcProfiler analysis.
# Runs one benchmark shape with warmup + timed iterations.
import argparse

import torch

import flaggems_vllm
from benchmark import test_fused_moe as moe_bench


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--impl", choices=("gems", "vendor"), required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    shape = moe_bench._SHAPES[args.index]
    inputs = next(moe_bench._input_fn(shape, torch.bfloat16, flaggems_vllm.device))
    print("shape:", shape, "impl:", args.impl, flush=True)

    if args.impl == "gems":
        op = flaggems_vllm.fused_experts_impl
    else:
        op = moe_bench.production_moe_op("metax")
        assert op is not None

    for _ in range(args.warmup):
        op(*inputs)
    torch.cuda.synchronize()
    print("=== PROFILE_REGION_BEGIN ===", flush=True)
    for _ in range(args.iters):
        op(*inputs)
    torch.cuda.synchronize()
    print("=== PROFILE_REGION_END ===", flush=True)


if __name__ == "__main__":
    main()
