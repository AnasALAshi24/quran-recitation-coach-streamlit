from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from backend.segment_server import get_duration, detect_silences, speech_from_silence, split_long_segment


class MultiAyahError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AudioSegment:
    index: int
    start: float
    end: float
    audio_bytes: bytes


def _cut_wav(input_path: Path, output_path: Path, start: float, end: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MultiAyahError("FFmpeg غير موجود على PATH.")

    duration = max(0.01, end - start)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise MultiAyahError("فشل قص المقطع الصوتي: " + detail[-1000:]) from exc


def segment_audio(audio_bytes: bytes, filename: str = "recitation.wav") -> list[AudioSegment]:
    if not audio_bytes:
        raise MultiAyahError("التسجيل فارغ.")

    suffix = Path(filename or "recitation.wav").suffix or ".wav"
    segments: list[AudioSegment] = []

    with tempfile.TemporaryDirectory(prefix="quran_multi_fast_") as temp_name:
        temp_dir = Path(temp_name)
        input_path = temp_dir / f"input{suffix}"
        input_path.write_bytes(audio_bytes)

        try:
            speech = speech_from_silence(get_duration(input_path), detect_silences(input_path))
            intervals = [part for start, end in speech for part in split_long_segment(start, end)]
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            raise MultiAyahError("تعذّر تقسيم التسجيل.") from exc
        if not intervals:
            raise MultiAyahError("لم يتم العثور على مقاطع تلاوة واضحة.")
        for index, (start, end) in enumerate(intervals, 1):
            output_path = temp_dir / f"segment_{index:03d}.wav"
            _cut_wav(input_path, output_path, start, end)
            segments.append(
                AudioSegment(
                    index=index,
                    start=start,
                    end=end,
                    audio_bytes=output_path.read_bytes(),
                )
            )

    return segments
