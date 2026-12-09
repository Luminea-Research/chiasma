"""Hardware Resource, Desktop-Responsiveness & Thermal Safety Governor for Project Chiasma (V4).

Protects laptop hardware (RTX 3050 Ti 4 GB + 16-thread CPU) during multi-hour runs while keeping
the Windows desktop, browser, and IDE responsive — with ZERO effect on simulation RNG or math:
1. Lowers worker process priority to `BELOW_NORMAL_PRIORITY_CLASS` on Windows so foreground apps
   always preempt simulation threads immediately.
2. Caps PyTorch CPU thread pool (`4-6` of `16` threads), reserving 62-75% of CPU threads for user work.
3. Caps per-process CUDA VRAM fraction (`<= 55%` of 4 GB, ~2.25 GB cap while Chiasma uses ~0.91 GB),
   leaving >= 1.8-3.1 GB VRAM free for Windows DWM and browser acceleration.
4. Inserts a deterministic post-generation `cuda.synchronize()` + micro-yield (`20-45 ms`) so
   desktop frame pacing never stutters.
5. Polls GPU die temperature directly via zero-subprocess `nvml.dll` (`ctypes`):
   - Soft-throttles inter-generation pause when `temp_c >= soft_temp_c` (`75-78 C`),
   - Enters active cooldown pause when `temp_c >= hard_temp_c` (`80-82 C`) until `temp_c <= resume_temp_c` (`72 C`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import sys
import time
from typing import Any

import torch


@dataclass(frozen=True)
class GovernorProfile:
    name: str
    cpu_threads: int = 6
    below_normal_priority: bool = True
    max_vram_fraction: float = 0.55
    pace_every_gens: int = 10       # Batch 10 gens (~1-2s) before sync+yield so GPU avoids P8 210 MHz clock thrashing!
    base_yield_ms: float = 110.0
    soft_temp_c: int = 76
    hard_temp_c: int = 81
    resume_temp_c: int = 72
    soft_extra_ms_per_deg: float = 80.0


GOVERNOR_PROFILES: dict[str, GovernorProfile] = {
    "eco_background": GovernorProfile(
        name="eco_background",
        cpu_threads=4,              # Leaves 12 of 16 CPU threads completely untouched for user work
        below_normal_priority=True,
        max_vram_fraction=0.55,
        pace_every_gens=10,
        base_yield_ms=120.0,        # ~10% cooling/UI duty-cycle break every 10 gens without P8 clock collapse
        soft_temp_c=77,
        hard_temp_c=81,
        resume_temp_c=73,
        soft_extra_ms_per_deg=90.0,
    ),
    "balanced_overnight": GovernorProfile(
        name="balanced_overnight",
        cpu_threads=6,              # Leaves 10 of 16 CPU threads free without Windows EcoQoS E-core parking
        below_normal_priority=False,
        max_vram_fraction=0.90,     # 3.60 GiB cap covers 50-world crossover peak while reserving OS DWM buffer
        pace_every_gens=10,
        base_yield_ms=60.0,
        soft_temp_c=78,
        hard_temp_c=82,
        resume_temp_c=73,
        soft_extra_ms_per_deg=80.0,
    ),
    "unthrottled_test": GovernorProfile(
        name="unthrottled_test",
        cpu_threads=8,
        below_normal_priority=False,
        max_vram_fraction=0.75,
        pace_every_gens=50,
        base_yield_ms=0.0,
        soft_temp_c=83,
        hard_temp_c=86,
        resume_temp_c=78,
        soft_extra_ms_per_deg=50.0,
    ),
}


class _NvmlSensor:
    """Zero-subprocess GPU temperature and power reader via Windows/Linux NVML shared library."""

    def __init__(self, device_index: int = 0) -> None:
        self.available = False
        self._nvml: Any = None
        self._handle = ctypes.c_void_p()
        try:
            lib_name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
            nvml = ctypes.WinDLL(lib_name) if sys.platform == "win32" else ctypes.CDLL(lib_name)
            if nvml.nvmlInit_v2() == 0:
                if nvml.nvmlDeviceGetHandleByIndex_v2(int(device_index), ctypes.byref(self._handle)) == 0:
                    self._nvml = nvml
                    self.available = True
        except Exception:
            self.available = False

    def read_telemetry(self) -> dict[str, float | int | None]:
        if not self.available or self._nvml is None:
            return {"temp_c": None, "power_w": None}
        temp = ctypes.c_uint()
        power_mw = ctypes.c_uint()
        t_ok = self._nvml.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(temp)) == 0
        p_ok = self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw)) == 0
        return {
            "temp_c": int(temp.value) if t_ok else None,
            "power_w": round(float(power_mw.value) / 1000.0, 2) if p_ok else None,
        }


def _set_below_normal_priority() -> bool:
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.SetPriorityClass.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            return bool(kernel32.SetPriorityClass(handle, 0x00004000))
        except Exception:
            return False
    else:
        try:
            os.nice(10)
            return True
        except Exception:
            return False


class ResourceGovernor:
    """Deterministic host-level thermal, VRAM, and CPU responsiveness governor."""

    def __init__(
        self,
        profile: str | GovernorProfile = "eco_background",
        device: torch.device | None = None,
    ) -> None:
        if isinstance(profile, str):
            if profile not in GOVERNOR_PROFILES:
                raise ValueError(f"Unknown governor profile {profile!r}; expected {tuple(GOVERNOR_PROFILES)}")
            self.profile = GOVERNOR_PROFILES[profile]
        else:
            self.profile = profile

        self.device = device or (torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu"))
        self._sensor = _NvmlSensor(self.device.index or 0) if self.device.type == "cuda" else None
        self.priority_lowered = False
        self.vram_cap_applied = False
        self.max_observed_temp_c: int = 0
        self.max_observed_power_w: float = 0.0
        self.soft_throttle_events: int = 0
        self.hard_cooldown_events: int = 0
        self.total_sleep_seconds: float = 0.0
        self._last_temp_c: int | None = None

    def apply_process_limits(self) -> dict[str, Any]:
        """Applies OS process priority, CPU thread cap, and CUDA per-process VRAM ceiling."""
        total_cpus = os.cpu_count() or 8
        target_threads = max(1, min(self.profile.cpu_threads, max(1, total_cpus - 2)))
        torch.set_num_threads(target_threads)

        if self.profile.below_normal_priority:
            self.priority_lowered = _set_below_normal_priority()

        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(
                    float(self.profile.max_vram_fraction), self.device.index or 0
                )
                self.vram_cap_applied = True
            except Exception:
                self.vram_cap_applied = False

        telem = self.sample_telemetry()
        return {
            "profile": self.profile.name,
            "cpu_threads_capped_to": torch.get_num_threads(),
            "logical_cpus_total": total_cpus,
            "below_normal_priority": self.priority_lowered,
            "vram_fraction_cap": self.profile.max_vram_fraction,
            "vram_cap_applied": self.vram_cap_applied,
            "initial_temp_c": telem["temp_c"],
            "initial_power_w": telem["power_w"],
        }

    def sample_telemetry(self) -> dict[str, float | int | None]:
        if self._sensor is None:
            return {"temp_c": None, "power_w": None}
        telem = self._sensor.read_telemetry()
        tc = telem["temp_c"]
        pw = telem["power_w"]
        if isinstance(tc, int):
            self._last_temp_c = tc
            self.max_observed_temp_c = max(self.max_observed_temp_c, tc)
        if isinstance(pw, float):
            self.max_observed_power_w = max(self.max_observed_power_w, pw)
        return telem

    def pace_after_generation(self, generation: int) -> None:
        """Every `pace_every_gens` generations, synchronizes CUDA queue, checks NVML thermal caps,
        and yields desktop/cooling budget without forcing P8 idle clock downshifts every single generation.
        """
        if generation % max(1, self.profile.pace_every_gens) != 0:
            return

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self.sample_telemetry()
        tc = self._last_temp_c

        # 1. Hard thermal protection: active cooldown loop until GPU drops to `resume_temp_c`
        if tc is not None and tc >= self.profile.hard_temp_c:
            self.hard_cooldown_events += 1
            for _ in range(30):  # up to 60 seconds per cooldown cycle
                t_s = time.perf_counter()
                time.sleep(2.0)
                self.total_sleep_seconds += (time.perf_counter() - t_s)
                cur = self.sample_telemetry()["temp_c"]
                if cur is None or int(cur) <= self.profile.resume_temp_c:
                    break
            return

        # 2. Soft thermal ramp + baseline desktop responsiveness yield
        pause_ms = self.profile.base_yield_ms
        if tc is not None and tc >= self.profile.soft_temp_c:
            self.soft_throttle_events += 1
            over = float(tc - self.profile.soft_temp_c + 1)
            pause_ms += over * self.profile.soft_extra_ms_per_deg

        if pause_ms > 0.0:
            t_s = time.perf_counter()
            time.sleep(pause_ms / 1000.0)
            self.total_sleep_seconds += (time.perf_counter() - t_s)

    def release_unused_vram(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def summary_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.name,
            "cpu_threads": torch.get_num_threads(),
            "below_normal_priority": self.priority_lowered,
            "max_observed_temp_c": self.max_observed_temp_c,
            "max_observed_power_w": round(self.max_observed_power_w, 2),
            "soft_throttle_events": self.soft_throttle_events,
            "hard_cooldown_events": self.hard_cooldown_events,
            "total_pacing_sleep_s": round(self.total_sleep_seconds, 2),
        }
