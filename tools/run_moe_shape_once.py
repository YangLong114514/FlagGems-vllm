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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Config override applied to both GEMM stages (gems only).",
    )
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    shape = moe_bench._SHAPES[args.index]
    inputs = next(moe_bench._input_fn(shape, torch.bfloat16, flaggems_vllm.device))
    print("shape:", shape, "impl:", args.impl, flush=True)

    if args.impl == "gems":
        op = flaggems_vllm.fused_experts_impl
        if args.overrides:
            from flaggems_vllm.runtime.backend._metax.ops import fused_moe as impl

            overrides = {}
            for item in args.overrides:
                key, _, value = item.partition("=")
                overrides[key] = int(value)
            original = impl.try_get_optimal_moe_config

            def tuned(*call_args, **call_kwargs):
                result = original(*call_args, **call_kwargs)
                embedded = call_kwargs.get("return_is_embedded", False)
                config, is_embedded = result if embedded else (result, False)
                config = dict(config)
                config.update(overrides)
                return (config, is_embedded) if embedded else config

            impl.try_get_optimal_moe_config = tuned
            print("overrides:", overrides, flush=True)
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
