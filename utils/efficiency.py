import time
import os
import subprocess
from typing import Callable, Dict, Optional

import torch


def _as_device(device):
    return device if isinstance(device, torch.device) else torch.device(device)


def synchronize_device(device):
    device = _as_device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def get_process_gpu_memory_mb(device) -> Optional[float]:
    device = _as_device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None

    pid = os.getpid()
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None

    try:
        target_uuid = torch.cuda.get_device_properties(device).uuid
    except Exception:
        target_uuid = None

    peak_mb = None
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        gpu_uuid, pid_str, used_memory_str = parts
        try:
            line_pid = int(pid_str)
            used_mb = float(used_memory_str)
        except ValueError:
            continue
        if line_pid != pid:
            continue
        if target_uuid is not None and gpu_uuid != target_uuid:
            continue
        if peak_mb is None or used_mb > peak_mb:
            peak_mb = used_mb
    return peak_mb


def count_parameters(model) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "total_million": float(total / 1e6),
        "trainable_million": float(trainable / 1e6),
    }


def count_named_models(named_models: Dict[str, Optional[torch.nn.Module]]) -> Dict[str, Dict[str, float]]:
    report = {}
    total = 0
    trainable = 0
    for name, model in named_models.items():
        if model is None:
            continue
        stats = count_parameters(model)
        report[name] = stats
        total += stats["total"]
        trainable += stats["trainable"]
    report["pipeline_total"] = {
        "total": int(total),
        "trainable": int(trainable),
        "total_million": float(total / 1e6),
        "trainable_million": float(trainable / 1e6),
    }
    return report


class InferenceTracker:
    def __init__(self, device, warmup_steps=0):
        self.device = _as_device(device)
        self.warmup_steps = max(0, int(warmup_steps))
        self.latencies_ms = []
        self.step_idx = 0
        self._start = None
        self.process_peak_memory_mb = None

    def reset_memory(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self.process_peak_memory_mb = get_process_gpu_memory_mb(self.device)

    def start(self):
        synchronize_device(self.device)
        self._start = time.perf_counter()

    def stop(self):
        synchronize_device(self.device)
        if self._start is None:
            return
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        if self.step_idx >= self.warmup_steps:
            self.latencies_ms.append(float(elapsed_ms))
        process_mem_mb = get_process_gpu_memory_mb(self.device)
        if process_mem_mb is not None:
            if self.process_peak_memory_mb is None:
                self.process_peak_memory_mb = process_mem_mb
            else:
                self.process_peak_memory_mb = max(self.process_peak_memory_mb, process_mem_mb)
        self.step_idx += 1
        self._start = None

    def summary(self) -> Dict[str, Optional[float]]:
        total_ms = float(sum(self.latencies_ms))
        num = len(self.latencies_ms)
        out = {
            "num_timed_steps": int(num),
            "warmup_steps_skipped": int(self.warmup_steps),
            "avg_latency_ms": float(total_ms / num) if num > 0 else None,
            "total_timed_ms": total_ms if num > 0 else None,
            "throughput_steps_per_sec": float(1000.0 * num / total_ms) if total_ms > 0 else None,
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            out["peak_memory_allocated_mb"] = float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2))
            out["peak_memory_reserved_mb"] = float(torch.cuda.max_memory_reserved(self.device) / (1024 ** 2))
            out["peak_process_memory_mb"] = self.process_peak_memory_mb
            out["peak_process_memory_gb"] = (
                float(self.process_peak_memory_mb / 1024.0)
                if self.process_peak_memory_mb is not None else None
            )
        else:
            out["peak_memory_allocated_mb"] = None
            out["peak_memory_reserved_mb"] = None
            out["peak_process_memory_mb"] = None
            out["peak_process_memory_gb"] = None
        return out


def profile_callable_flops(forward_fn: Callable[[], object], device, warmup=1) -> Dict[str, Optional[float]]:
    device = _as_device(device)
    try:
        from torch.profiler import profile, ProfilerActivity
    except Exception:
        return {
            "supported": False,
            "total_flops": None,
            "total_gflops": None,
            "note": "torch.profiler is unavailable in this environment.",
        }

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    try:
        with torch.inference_mode():
            for _ in range(max(0, int(warmup))):
                forward_fn()
            synchronize_device(device)
            with profile(activities=activities, record_shapes=False, with_flops=True, profile_memory=False) as prof:
                forward_fn()
            synchronize_device(device)
        total_flops = 0
        for event in prof.key_averages():
            event_flops = getattr(event, "flops", 0) or 0
            total_flops += int(event_flops)
        return {
            "supported": True,
            "total_flops": int(total_flops) if total_flops > 0 else None,
            "total_gflops": float(total_flops / 1e9) if total_flops > 0 else None,
            "note": "Profiled with torch.profiler; unsupported ops are not counted.",
        }
    except Exception as exc:
        return {
            "supported": False,
            "total_flops": None,
            "total_gflops": None,
            "note": f"FLOPs profiling failed: {type(exc).__name__}: {exc}",
        }
