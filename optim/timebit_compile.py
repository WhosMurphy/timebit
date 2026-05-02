"""Tier 2 wall-clock speedup: torch.compile wrapper.

See ../README.md for the full reference vs experimental convention.

Usage from training scripts:
    from optim.timebit_compile import wrap_with_compile
    model = wrap_with_compile(model)

Recommended only for ≥ 20 epoch runs (compile overhead ~4 min/process).
"""
import torch


def wrap_with_compile(model: torch.nn.Module,
                      mode: str = "default",
                      fullgraph: bool = False) -> torch.nn.Module:
    """Wrap a TimeBit model with torch.compile.

    Args:
      mode:      Default is "default" — fuses operations via Inductor without
                 using CUDA graphs. We avoid "reduce-overhead" because CUDA graphs
                 trigger "tensor output overwritten by subsequent run" errors with
                 BitNet's BinarizeSTE custom autograd in some configurations.
                 "default" still gives ~3-4× steady-state speedup over Tier 1 alone.
      fullgraph: False allows Dynamo to fall back to eager on segments it
                 cannot trace (BinarizeSTE custom autograd, etc.).
                 True would error out on such segments — leave False unless
                 debugging.

    Returns:
      A torch.compile-wrapped model with identical forward/backward semantics.

    Notes:
      - First batch of first epoch pays compilation overhead (~4 min for V2
        on RTX 5070 Laptop with UCF101 1.58-bit setup).
      - Subsequent batches in the same Python process run at ~28 it/s
        (vs ~6 it/s in Tier 1 alone), a steady-state speedup of ~5x.
      - Multi-seed runs that restart the Python process pay the compile cost
        once per seed.
    """
    if not torch.cuda.is_available():
        return model
    return torch.compile(model, mode=mode, fullgraph=fullgraph)
