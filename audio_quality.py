"""Cheap non-ML checks for Streamlit microphone WAV recordings."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import struct
import wave


@dataclass(frozen=True, slots=True)
class AudioQuality:
    duration_seconds: float | None
    sample_rate: int | None
    channels: int | None
    size_bytes: int
    peak_dbfs: float | None
    messages: tuple[str, ...]
    blocking: bool = False


def _dbfs(peak: int, sample_width: int) -> float:
    full_scale = float((1 << (8 * sample_width - 1)) - 1)

    if peak <= 0:
        return float("-inf")

    return 20 * math.log10(peak / full_scale)


def _pcm_peak(frames: bytes, sample_width: int) -> int:
    if not frames:
        return 0

    if sample_width == 1:
        return max(abs(value - 128) for value in frames)

    if sample_width in (2, 4):
        format_code = "h" if sample_width == 2 else "i"
        usable = len(frames) - (len(frames) % sample_width)

        return max(
            abs(value[0])
            for value in struct.iter_unpack(
                f"<{format_code}",
                frames[:usable],
            )
        )

    if sample_width == 3:
        peak = 0

        for offset in range(0, len(frames) - 2, 3):
            sample = int.from_bytes(
                frames[offset:offset + 3],
                "little",
                signed=True,
            )
            peak = max(peak, abs(sample))

        return peak

    raise ValueError(
        f"Unsupported PCM sample width: {sample_width}"
    )


def inspect_audio(
    audio_bytes: bytes,
    content_type: str = "audio/wav",
) -> AudioQuality:

    messages: list[str] = []

    if not audio_bytes:
        return AudioQuality(
            None,
            None,
            None,
            0,
            None,
            ("\u0627\u0644\u062a\u0633\u062c\u064a\u0644 \u0641\u0627\u0631\u063a.",),
            True,
        )

    if "wav" not in (content_type or "").lower():
        messages.append(
            "\u0633\u064a\u064f\u0641\u0643 \u062a\u0631\u0645\u064a\u0632 "
            "\u0627\u0644\u0645\u0644\u0641 \u0641\u064a \u0627\u0644\u062e\u0627\u062f\u0645 "
            "\u0625\u0644\u0649 16 \u0643\u064a\u0644\u0648\u0647\u0631\u062a\u0632 "
            "\u0623\u062d\u0627\u062f\u064a \u0627\u0644\u0642\u0646\u0627\u0629."
        )

        return AudioQuality(
            None,
            None,
            None,
            len(audio_bytes),
            None,
            tuple(messages),
            False,
        )

    try:
        with wave.open(BytesIO(audio_bytes), "rb") as reader:
            channels = reader.getnchannels()
            sample_rate = reader.getframerate()
            sample_width = reader.getsampwidth()
            frames_count = reader.getnframes()
            frames = reader.readframes(frames_count)

    except (wave.Error, EOFError) as exc:
        return AudioQuality(
            None,
            None,
            None,
            len(audio_bytes),
            None,
            (
                "\u062a\u0639\u0630\u0631 \u0641\u062d\u0635 \u0645\u0644\u0641 WAV: "
                + str(exc),
            ),
            True,
        )

    duration = (
        frames_count / sample_rate
        if sample_rate
        else 0.0
    )

    try:
        peak = _pcm_peak(
            frames,
            sample_width,
        )

    except ValueError as exc:
        return AudioQuality(
            duration,
            sample_rate,
            channels,
            len(audio_bytes),
            None,
            (
                "\u062a\u0639\u0630\u0631 \u0641\u062d\u0635 \u062a\u0631\u0645\u064a\u0632 WAV: "
                + str(exc),
            ),
            True,
        )

    peak_dbfs = _dbfs(
        peak,
        sample_width,
    )

    if duration < 0.6:
        messages.append(
            "\u0627\u0644\u062a\u0633\u062c\u064a\u0644 \u0642\u0635\u064a\u0631 "
            "\u062c\u062f\u064b\u0627\u061b \u0627\u0642\u0631\u0623 "
            "\u0627\u0644\u0643\u0644\u0645\u0629 \u0623\u0648 \u0627\u0644\u0622\u064a\u0629 "
            "\u0643\u0627\u0645\u0644\u0629."
        )

    if duration > 15:
        messages.append(
            "\u062a\u0633\u062c\u064a\u0644 \u0637\u0648\u064a\u0644\u061b "
            "\u0633\u064a\u0642\u0633\u0651\u0645\u0647 \u0627\u0644\u0646\u0638\u0627\u0645 "
            "\u062a\u0644\u0642\u0627\u0626\u064a\u064b\u0627 \u0625\u0644\u0649 "
            "\u0645\u0642\u0627\u0637\u0639 \u0642\u0635\u064a\u0631\u0629 "
            "\u0644\u0644\u062a\u062d\u0644\u064a\u0644."
        )

    if sample_rate != 16_000:
        messages.append(
            f"\u0645\u0639\u062f\u0644 \u0627\u0644\u0639\u064a\u0646\u0629 "
            f"{sample_rate:,} \u0647\u0631\u062a\u0632\u061b "
            "\u0627\u0644\u0623\u0641\u0636\u0644 16,000 \u0647\u0631\u062a\u0632."
        )

    if channels != 1:
        messages.append(
            "\u0627\u0644\u062a\u0633\u062c\u064a\u0644 \u0645\u062a\u0639\u062f\u062f "
            "\u0627\u0644\u0642\u0646\u0648\u0627\u062a\u061b "
            "\u0627\u0644\u0623\u0641\u0636\u0644 \u0642\u0646\u0627\u0629 "
            "\u0648\u0627\u062d\u062f\u0629."
        )

    if peak == 0 or peak_dbfs < -45:
        messages.append(
            "\u0627\u0644\u0635\u0648\u062a \u0645\u0646\u062e\u0641\u0636 "
            "\u062c\u062f\u064b\u0627 \u0623\u0648 \u0635\u0627\u0645\u062a\u061b "
            "\u0627\u0642\u062a\u0631\u0628 \u0645\u0646 \u0627\u0644\u0645\u064a\u0643\u0631\u0648\u0641\u0648\u0646."
        )

    elif peak_dbfs > -0.5:
        messages.append(
            "\u0627\u0644\u0635\u0648\u062a \u0642\u0631\u064a\u0628 "
            "\u0645\u0646 \u0627\u0644\u062a\u0634\u0648\u064a\u0634\u061b "
            "\u0623\u0628\u0639\u062f \u0627\u0644\u0645\u064a\u0643\u0631\u0648\u0641\u0648\u0646 "
            "\u0642\u0644\u064a\u0644\u064b\u0627."
        )

    if not messages:
        messages.append(
            "\u062c\u0648\u062f\u0629 \u0627\u0644\u062a\u0633\u062c\u064a\u0644 "
            "\u0645\u0646\u0627\u0633\u0628\u0629 \u0644\u0644\u062a\u062d\u0644\u064a\u0644."
        )

    # Long recordings are allowed.
    # They are split by the long-audio service on port 8002.
    blocking = (
        duration < 0.25
        or peak == 0
    )

    return AudioQuality(
        duration,
        sample_rate,
        channels,
        len(audio_bytes),
        peak_dbfs,
        tuple(messages),
        blocking,
    )
