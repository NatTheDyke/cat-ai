"""Phase 3.3 Local Audio Pipeline — Real-time device seam, SPSC rings, VAD, and AEC gate."""

from cat_ai.audio.aec_gate import (
    AecController,
    AecProbe,
    build_synthetic_probe_result,
    measure_echo_rejection_db,
)
from cat_ai.audio.devices import (
    AudioCaptureDevice,
    AudioClock,
    AudioOutputDevice,
    EmittedOutputBlock,
    FakeAudioCaptureDevice,
    FakeAudioClock,
    FakeAudioOutputDevice,
    SystemAudioClock,
    make_silence_pcm16,
    make_sine_pcm16,
)
from cat_ai.audio.realtime_seam import RealtimeAudioSeam
from cat_ai.audio.resampler import FramedPcmChunk, PcmFrameNormalizer, resample_pcm16_mono
from cat_ai.audio.ring_buffer import (
    BoundedPlaybackRingBuffer,
    CaptureReadResult,
    CoalescedWakeup,
    SpscPcmRingBuffer,
)
from cat_ai.audio.types import (
    AecProbeResult,
    AudioLatencyMetrics,
    BargeInAction,
    DuplexMode,
    ListeningMode,
    PlaybackCompletionEvent,
    PlaybackSegment,
    UtteranceSession,
)
from cat_ai.audio.vad import (
    EndpointerStepResult,
    EnergyVadEngine,
    SileroOnnxVadEngine,
    UtteranceEndpointer,
    VadEngine,
)

__all__ = [
    "AecController",
    "AecProbe",
    "AecProbeResult",
    "AudioCaptureDevice",
    "AudioClock",
    "AudioLatencyMetrics",
    "AudioOutputDevice",
    "BargeInAction",
    "BoundedPlaybackRingBuffer",
    "CaptureReadResult",
    "CoalescedWakeup",
    "DuplexMode",
    "EmittedOutputBlock",
    "EndpointerStepResult",
    "EnergyVadEngine",
    "FakeAudioCaptureDevice",
    "FakeAudioClock",
    "FakeAudioOutputDevice",
    "FramedPcmChunk",
    "ListeningMode",
    "PcmFrameNormalizer",
    "PlaybackCompletionEvent",
    "PlaybackSegment",
    "RealtimeAudioSeam",
    "SileroOnnxVadEngine",
    "SpscPcmRingBuffer",
    "SystemAudioClock",
    "UtteranceEndpointer",
    "UtteranceSession",
    "VadEngine",
    "build_synthetic_probe_result",
    "make_silence_pcm16",
    "make_sine_pcm16",
    "measure_echo_rejection_db",
    "resample_pcm16_mono",
]
