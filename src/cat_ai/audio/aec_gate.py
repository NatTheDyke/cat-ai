"""
Phase 3.3 Milestone A1 — Verified Acoustic Echo Control (AEC) gate and half-duplex/PTT fallback (A-H3).

A warning log that AEC was not detected is NEVER sufficient to enable hands-free full-duplex:
- `AecController` gates full-duplex strictly on a verified `AecProbeResult` bound to the current
  `device_generation` confirming echo reference, sample-rate alignment, double-talk stability,
  and measured echo rejection >= `min_echo_rejection_db`.
- Whenever AEC is unverified, degraded, or lost on hotplug / sleep-resume, `AecController`
  fails closed immediately to `"half_duplex"` (or `"push_to_talk"` if configured).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Protocol, runtime_checkable

import numpy as np

from cat_ai.audio.types import AecProbeResult, DuplexMode
from cat_ai.config import AudioAecConfig
from cat_ai.schemas.common import utc_now


def measure_echo_rejection_db(
    reference_pcm16: bytes,
    captured_pcm16: bytes,
    *,
    max_lag_samples: int = 800,
) -> float:
    """
    Estimate echo rejection in dB between played `reference_pcm16` and `captured_pcm16`.

    Returns `20 * log10(rms(reference) / rms(residual_echo))` after checking the worst-case
    aligned correlation window up to `max_lag_samples` (bounded to handle host audio delay).
    Returns `0.0` if reference is silent or lengths are empty.
    """
    if not reference_pcm16 or not captured_pcm16:
        return 0.0
    ref = np.frombuffer(reference_pcm16, dtype="<i2").astype(np.float64)
    cap = np.frombuffer(captured_pcm16, dtype="<i2").astype(np.float64)
    n = min(ref.shape[0], cap.shape[0])
    if n < 16:
        return 0.0
    ref = ref[:n]
    cap = cap[:n]
    ref_rms = float(np.sqrt(np.mean(ref * ref)))
    if ref_rms < 1e-6:
        return 0.0

    # Measure direct residual RMS; if capture is silent, echo rejection is effectively huge (capped).
    cap_rms = float(np.sqrt(np.mean(cap * cap)))
    if cap_rms < 1e-6:
        return 60.0

    # Exact integer-lag cross-correlation via FFT across [0, max_lag_samples] (zero stride skipping).
    lag_limit = min(max(0, int(max_lag_samples)), n // 2)
    fft_len = 1 << (2 * n - 1).bit_length()
    ref_fft = np.fft.rfft(ref, n=fft_len)
    cap_fft = np.fft.rfft(cap, n=fft_len)
    # xcorr[k] = sum_t cap[t + k] * ref[t] for k >= 0
    xcorr = np.fft.irfft(cap_fft * np.conj(ref_fft), n=fft_len)

    # Prefix energy of ref[0 : n - lag] so each lag is normalized accurately.
    ref_sq_cumsum = np.cumsum(ref * ref)
    best_echo_rms = 0.0
    for lag in range(lag_limit + 1):
        overlap = n - lag
        ref_energy = float(ref_sq_cumsum[overlap - 1])
        if ref_energy < 1e-12:
            continue
        corr_amp = abs(float(xcorr[lag])) / math.sqrt(ref_energy)
        echo_rms = corr_amp / math.sqrt(overlap)
        best_echo_rms = max(best_echo_rms, echo_rms)

    eff_echo = best_echo_rms if best_echo_rms > 1e-6 else cap_rms
    ratio = ref_rms / max(eff_echo, 1e-6)
    if ratio <= 1.0:
        return 0.0
    return round(min(60.0, 20.0 * math.log10(ratio)), 2)


@runtime_checkable
class AecProbe(Protocol):
    """Pluggable probe verifying live/simulated AEC echo rejection for a route."""

    async def run_probe(
        self,
        *,
        route_id: str,
        mic_device: str,
        speaker_device: str,
        device_generation: int,
    ) -> AecProbeResult: ...


class AecController:
    """
    Deterministic Echo Control state machine enforcing fail-closed half-duplex / PTT (A-H3).
    """

    def __init__(self, config: AudioAecConfig) -> None:
        self._config = config
        self._device_generation: int = 1
        self._last_probe: AecProbeResult | None = None
        self._degraded_reason: str | None = "unverified"
        self._ptt_active: bool = False

    @property
    def config(self) -> AudioAecConfig:
        return self._config

    @property
    def device_generation(self) -> int:
        return self._device_generation

    @property
    def last_probe(self) -> AecProbeResult | None:
        return self._last_probe

    @property
    def degraded_reason(self) -> str | None:
        return self._degraded_reason

    @property
    def ptt_active(self) -> bool:
        return self._ptt_active

    @property
    def is_aec_verified(self) -> bool:
        if self._last_probe is None:
            return False
        return self._last_probe.is_verified(
            min_echo_rejection_db=self._config.min_echo_rejection_db,
            expected_device_generation=self._device_generation,
        )

    @property
    def effective_duplex_mode(self) -> DuplexMode:
        """Compute active duplex policy, failing closed whenever AEC is unverified."""
        mode = self._config.mode
        if mode == "push_to_talk":
            return "push_to_talk"
        if mode == "half_duplex":
            return "half_duplex"
        if mode == "full_duplex_verified":
            return "full_duplex" if self.is_aec_verified else "half_duplex"
        if self._config.require_verified_aec_for_duplex and not self.is_aec_verified:
            return "half_duplex"
        return "full_duplex"

    def record_probe_result(self, result: AecProbeResult) -> DuplexMode:
        """Apply a fresh AEC verification probe result and return the resulting duplex mode."""
        self._last_probe = result
        if result.is_verified(
            min_echo_rejection_db=self._config.min_echo_rejection_db,
            expected_device_generation=self._device_generation,
        ):
            self._degraded_reason = None
        else:
            self._degraded_reason = result.reason or "aec_probe_failed"
        return self.effective_duplex_mode

    def on_device_reset(self, *, reason: str = "device_hotplug") -> int:
        """
        Handle hotplug, sleep/resume, or route reset (A-H3).

        Bumps `device_generation` and revokes any prior AEC verification so full-duplex
        fails closed back to half-duplex until re-probed.
        """
        self._device_generation += 1
        self._last_probe = None
        self._degraded_reason = reason
        return self._device_generation

    def on_aec_degraded(self, *, reason: str = "aec_degraded") -> DuplexMode:
        """Revoke AEC verification on runtime echo degradation (fail closed to half-duplex)."""
        self._last_probe = None
        self._degraded_reason = reason
        return self.effective_duplex_mode

    def set_ptt_active(self, active: bool) -> None:
        """Toggle explicit push-to-talk gate."""
        self._ptt_active = bool(active)

    def should_accept_capture(self, *, playback_active: bool) -> bool:
        """
        Return True iff microphone frames should be admitted to VAD/utterance segmentation.

        - `full_duplex` (only when AEC verified): always admits capture (enabling barge-in).
        - `half_duplex`: gates mic sensing during active playback so TTS cannot feed back into STT.
        - `push_to_talk`: admits capture only while PTT is explicitly held.
        """
        eff = self.effective_duplex_mode
        if eff == "full_duplex":
            return True
        if eff == "half_duplex":
            return not playback_active
        return self._ptt_active


def build_synthetic_probe_result(
    *,
    route_id: str,
    mic_device: str,
    speaker_device: str,
    device_generation: int,
    reference_pcm16: bytes,
    captured_pcm16: bytes,
    echo_reference_present: bool = True,
    double_talk_stable: bool = True,
    sample_rate_matched: bool = True,
    verified_at_mono: float = 0.0,
    verified_at_wall: datetime | None = None,
    reason: str = "",
) -> AecProbeResult:
    """Measure echo rejection on synthetic/loopback PCM and construct an `AecProbeResult`."""
    rejection_db = (
        measure_echo_rejection_db(reference_pcm16, captured_pcm16)
        if echo_reference_present and sample_rate_matched
        else 0.0
    )
    return AecProbeResult(
        route_id=route_id,
        mic_device=mic_device,
        speaker_device=speaker_device,
        device_generation=device_generation,
        echo_reference_present=echo_reference_present,
        measured_echo_rejection_db=rejection_db,
        double_talk_stable=double_talk_stable,
        sample_rate_matched=sample_rate_matched,
        verified_at_mono=verified_at_mono,
        verified_at_wall=verified_at_wall or utc_now(),
        reason=reason,
    )
