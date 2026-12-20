"""
Smart VRAM Orchestrator for NVIDIA GTX 1650 / 1650 Ti (4 GB VRAM, Turing architecture).

Enforces:
1. Strict prohibition of torch.bfloat16 (unsupported/emulated on Turing without Tensor Cores).
2. GPU mutual exclusion: at most ONE PyTorch model resides on CUDA at any instant.
   Inactive models are deterministically offloaded to 32 GB host RAM with gc.collect() +
   torch.cuda.empty_cache().
3. Peak PyTorch VRAM guardrail strictly < 3300 MB (3.3 GB).
"""

from __future__ import annotations

import gc
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch
import torch.nn as nn

from backend.core.config import VRAM_HARD_LIMIT_MB


class BFloat16ProhibitedError(ValueError):
    """Raised if torch.bfloat16 is requested or present in a model on GTX 1650."""


class VRAMBudgetExceededError(MemoryError):
    """Raised if CUDA allocation exceeds the 3.3 GB safety guardrail."""


def assert_no_bfloat16(target: nn.Module | torch.dtype | torch.Tensor | None) -> None:
    """Validate that neither a dtype, tensor, nor any module parameter uses bfloat16."""
    if target is None:
        return
    if isinstance(target, torch.dtype):
        if target == torch.bfloat16:
            raise BFloat16ProhibitedError(
                "torch.bfloat16 is strictly forbidden on GTX 1650 Turing architecture; use float32 or CPU INT8."
            )
        return
    if isinstance(target, torch.Tensor):
        if target.dtype == torch.bfloat16:
            raise BFloat16ProhibitedError("Tensor with torch.bfloat16 is forbidden on GTX 1650.")
        return
    if isinstance(target, nn.Module):
        for name, param in target.named_parameters():
            if param.dtype == torch.bfloat16:
                raise BFloat16ProhibitedError(f"Parameter '{name}' uses forbidden torch.bfloat16.")
        for name, buf in target.named_buffers():
            if buf.dtype == torch.bfloat16:
                raise BFloat16ProhibitedError(f"Buffer '{name}' uses forbidden torch.bfloat16.")


@dataclass
class ManagedModelEntry:
    """Tracks a registered neural module managed by VRAMManager."""

    model_id: str
    module: nn.Module
    device: str = "cpu"
    last_used_ts: float = field(default_factory=time.time)
    last_peak_vram_mb: float = 0.0


class VRAMManager:
    """Thread-safe GPU mutual-exclusion orchestrator for 4 GB VRAM safety."""

    def __init__(self, hard_limit_mb: float = VRAM_HARD_LIMIT_MB) -> None:
        self._exec_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._models: dict[str, ManagedModelEntry] = {}
        self._active_model_id: str | None = None
        self._hard_limit_mb = float(hard_limit_mb)
        self._last_measured_peak_mb: float = 0.0
        self._configure_cuda_allocator()

    def _configure_cuda_allocator(self) -> None:
        if not torch.cuda.is_available():
            return
        try:
            props = torch.cuda.get_device_properties(0)
            total_mb = props.total_memory / (1024.0 * 1024.0)
            fraction = min(0.82, self._hard_limit_mb / max(total_mb, 1.0))
            if 0.1 < fraction <= 1.0:
                torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        except Exception:
            pass

    @property
    def active_model_id(self) -> str | None:
        with self._state_lock:
            return self._active_model_id

    @property
    def hard_limit_mb(self) -> float:
        return self._hard_limit_mb

    def register(self, model_id: str, module: nn.Module) -> nn.Module:
        """Register a model on CPU (never bfloat16) for orchestrated GPU scheduling."""
        assert_no_bfloat16(module)
        with self._exec_lock:
            module = module.to("cpu")
            with self._state_lock:
                self._models[model_id] = ManagedModelEntry(
                    model_id=model_id,
                    module=module,
                    device="cpu",
                    last_used_ts=time.time(),
                )
            return module

    def _offload_entry_locked(self, entry: ManagedModelEntry) -> None:
        if entry.device != "cpu":
            entry.module.to("cpu")
            entry.device = "cpu"

    def _cleanup_cuda_locked(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

    def offload(self, model_id: str) -> bool:
        """Move a specific model back to host RAM and clear CUDA cache."""
        with self._exec_lock:
            entry = self._models.get(model_id)
            if entry is None:
                return False
            self._offload_entry_locked(entry)
            if self._active_model_id == model_id:
                self._active_model_id = None
            self._cleanup_cuda_locked()
            return True

    def offload_all(self) -> list[str]:
        """Offload every registered CUDA model to host RAM and reclaim all cached VRAM."""
        with self._exec_lock:
            offloaded: list[str] = []
            for model_id, entry in self._models.items():
                if entry.device != "cpu":
                    self._offload_entry_locked(entry)
                    offloaded.append(model_id)
            self._active_model_id = None
            self._cleanup_cuda_locked()
            return offloaded

    def _active_cuda_count_locked(self) -> int:
        return sum(1 for e in self._models.values() if e.device.startswith("cuda"))

    def current_vram_mb(self) -> dict[str, float]:
        """Return live PyTorch CUDA allocated, reserved, and peak MB."""
        if not torch.cuda.is_available():
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024.0 * 1024.0), 2),
            "peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2),
        }

    @contextmanager
    def acquire(
        self,
        model_id: str,
        factory: Callable[[], nn.Module] | None = None,
        prefer_cuda: bool = True,
        dtype: torch.dtype = torch.float32,
        keep_resident: bool = True,
    ) -> Iterator[tuple[nn.Module, torch.device]]:
        """
        Acquire exclusive GPU ownership for `model_id`.

        Any previously active CUDA model is automatically offloaded to 32 GB RAM
        with gc.collect() + torch.cuda.empty_cache() before loading this model.
        """
        assert_no_bfloat16(dtype)
        if dtype != torch.float32 and dtype != torch.float16:
            raise BFloat16ProhibitedError(f"Unsupported inference dtype {dtype}; use torch.float32.")

        with self._exec_lock:
            if model_id not in self._models:
                if factory is None:
                    raise KeyError(f"Model '{model_id}' is not registered and no factory was provided.")
                self.register(model_id, factory())

            entry = self._models[model_id]
            assert_no_bfloat16(entry.module)

            # Enforce strict GPU mutual exclusion before loading target model
            offloaded_any = False
            for other_id, other_entry in self._models.items():
                if other_id != model_id and other_entry.device != "cpu":
                    self._offload_entry_locked(other_entry)
                    offloaded_any = True

            if offloaded_any or entry.device == "cpu":
                self._cleanup_cuda_locked()

            use_cuda = bool(prefer_cuda and torch.cuda.is_available())
            device = torch.device("cuda:0" if use_cuda else "cpu")

            if use_cuda:
                torch.cuda.reset_peak_memory_stats(0)
                entry.module.to(device=device, dtype=dtype)
                with self._state_lock:
                    entry.device = "cuda:0"
                    self._active_model_id = model_id
                assert self._active_cuda_count_locked() <= 1, "GPU mutual exclusion violated!"

                alloc_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
                if alloc_mb >= self._hard_limit_mb:
                    self._offload_entry_locked(entry)
                    with self._state_lock:
                        self._active_model_id = None
                    self._cleanup_cuda_locked()
                    raise VRAMBudgetExceededError(
                        f"Model '{model_id}' allocation ({alloc_mb:.1f} MB) exceeded cap {self._hard_limit_mb:.1f} MB."
                    )
            else:
                entry.module.to(device="cpu", dtype=torch.float32)
                with self._state_lock:
                    entry.device = "cpu"
                    self._active_model_id = None

            entry.last_used_ts = time.time()

            try:
                yield entry.module, device
            finally:
                if use_cuda:
                    torch.cuda.synchronize()
                    peak_mb = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
                    with self._state_lock:
                        entry.last_peak_vram_mb = round(peak_mb, 2)
                        self._last_measured_peak_mb = max(self._last_measured_peak_mb, entry.last_peak_vram_mb)
                    if peak_mb >= self._hard_limit_mb:
                        self._offload_entry_locked(entry)
                        with self._state_lock:
                            self._active_model_id = None
                        self._cleanup_cuda_locked()
                        raise VRAMBudgetExceededError(
                            f"Peak VRAM ({peak_mb:.1f} MB) exceeded strict 3.3 GB guardrail ({self._hard_limit_mb:.1f} MB)."
                        )
                    if not keep_resident:
                        self._offload_entry_locked(entry)
                        with self._state_lock:
                            self._active_model_id = None
                        self._cleanup_cuda_locked()

    def get_status(self) -> dict:
        """Return full orchestrator inventory and VRAM telemetry without blocking GPU compute."""
        with self._state_lock:
            snapshot = [(k, v.device, v.last_peak_vram_mb) for k, v in list(self._models.items())]
            active_id = self._active_model_id
            last_peak = self._last_measured_peak_mb
        cuda_stats = self.current_vram_mb()
        cuda_models = [k for k, dev, _ in snapshot if dev.startswith("cuda")]
        cpu_models = [k for k, dev, _ in snapshot if dev == "cpu"]
        return {
            "active_cuda_model": active_id,
            "cuda_resident_count": len(cuda_models),
            "cuda_resident_models": cuda_models,
            "offloaded_cpu_models": cpu_models,
            "hard_limit_mb": self._hard_limit_mb,
            "last_peak_vram_mb": last_peak,
            "pytorch_allocated_mb": cuda_stats["allocated_mb"],
            "pytorch_reserved_mb": cuda_stats["reserved_mb"],
            "pytorch_peak_mb": cuda_stats["peak_mb"],
            "per_model_peaks_mb": {k: pk for k, _, pk in snapshot},
            "bfloat16_forbidden": True,
        }


# Global workstation singleton
vram_manager = VRAMManager()
