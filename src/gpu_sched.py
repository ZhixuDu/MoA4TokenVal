"""GPU selection for the vLLM scripts.

The scripts take the first n devices listed in CUDA_VISIBLE_DEVICES (or
0..n-1 when it is unset) and re-export that subset before vLLM starts.
gpu_memory_utilization comes from the GPU_MEMORY_UTILIZATION environment
variable (default 0.90). Device choice does not affect results.
"""
import os


def visible_gpus():
    """Device indices exposed to this process, or None if CUDA_VISIBLE_DEVICES is unset."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is None or not env.strip():
        return None
    return [int(x) for x in env.split(",") if x.strip()]


def pick_gpus(n, need_mb=None, exclude=()):
    """Return n device indices, or None if fewer than n are visible.

    need_mb is kept for call-site compatibility (per-GPU memory each launch
    configuration expects); it is not checked.
    """
    devices = visible_gpus()
    if devices is None:
        devices = list(range(n))
    devices = [d for d in devices if d not in exclude]
    if len(devices) < n:
        return None
    return devices[:n]


def wait_for_gpus(n, need_mb=None, exclude=(), log=print):
    """Return n device indices; None (caller exits) when too few are visible."""
    got = pick_gpus(n, need_mb, exclude)
    if got is None:
        log(f"[gpu_sched] need {n} GPUs; set CUDA_VISIBLE_DEVICES to at least {n} devices")
    return got


def mem_util_fraction(gpus=None, margin_mb=None):
    """vLLM gpu_memory_utilization."""
    return float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.90"))
