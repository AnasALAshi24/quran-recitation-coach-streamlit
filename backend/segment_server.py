from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile


HOST = "127.0.0.1"
PORT = 8002

SILENCE_DB = -38
MIN_SILENCE_SECONDS = 0.35
MIN_SPEECH_SECONDS = 0.25
MAX_SEGMENT_SECONDS = 14.0
PAD_SECONDS = 0.08
UPLOAD_CHUNK_SIZE = 1024 * 1024


app = FastAPI(
    title="Quran Long Recitation Segmenter",
    version="3.0",
)


def get_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")

    if not ffprobe:
        raise RuntimeError("ffprobe was not found on PATH.")

    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    return float(result.stdout.strip())


def detect_silences(path: Path) -> list[tuple[float, float]]:
    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH.")

    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            f"silencedetect=noise={SILENCE_DB}dB:d={MIN_SILENCE_SECONDS}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )

    output = (result.stderr or "") + "\n" + (result.stdout or "")

    starts = [
        float(x)
        for x in re.findall(
            r"silence_start:\s*([0-9.]+)",
            output,
        )
    ]

    ends = [
        float(x)
        for x in re.findall(
            r"silence_end:\s*([0-9.]+)",
            output,
        )
    ]

    intervals = []
    end_index = 0

    for start in starts:
        while end_index < len(ends) and ends[end_index] < start:
            end_index += 1

        if end_index < len(ends):
            intervals.append((start, ends[end_index]))
            end_index += 1

    return intervals


def speech_from_silence(
    duration: float,
    silences: list[tuple[float, float]],
) -> list[tuple[float, float]]:

    speech = []
    cursor = 0.0

    for silence_start, silence_end in silences:
        speech_start = cursor
        speech_end = silence_start

        if speech_end - speech_start >= MIN_SPEECH_SECONDS:
            speech.append(
                (
                    max(0.0, speech_start - PAD_SECONDS),
                    min(duration, speech_end + PAD_SECONDS),
                )
            )

        cursor = max(cursor, silence_end)

    if duration - cursor >= MIN_SPEECH_SECONDS:
        speech.append(
            (
                max(0.0, cursor - PAD_SECONDS),
                duration,
            )
        )

    if not speech and duration >= MIN_SPEECH_SECONDS:
        speech.append((0.0, duration))

    return speech


def split_long_segment(
    start: float,
    end: float,
) -> list[tuple[float, float]]:

    segment_duration = end - start

    if segment_duration <= MAX_SEGMENT_SECONDS:
        return [(start, end)]

    pieces = math.ceil(
        segment_duration / MAX_SEGMENT_SECONDS
    )

    piece_duration = segment_duration / pieces

    result = []

    for index in range(pieces):
        piece_start = start + index * piece_duration
        piece_end = min(
            end,
            start + (index + 1) * piece_duration,
        )

        result.append((piece_start, piece_end))

    return result


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": "cpu",
        "mode": "long-audio-ffmpeg",
        "model": "none",
        "max_segment_seconds": MAX_SEGMENT_SECONDS,
    }


@app.post("/segment")
async def segment(
    file: UploadFile = File(...),
):
    suffix = Path(
        file.filename or "recitation.wav"
    ).suffix

    if not suffix:
        suffix = ".wav"

    try:
        with tempfile.TemporaryDirectory(
            prefix="quran_long_audio_"
        ) as temp_dir:

            audio_path = Path(temp_dir) / (
                "input" + suffix
            )

            total_bytes = 0

            with audio_path.open("wb") as output:
                while True:
                    chunk = await file.read(
                        UPLOAD_CHUNK_SIZE
                    )

                    if not chunk:
                        break

                    output.write(chunk)
                    total_bytes += len(chunk)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Empty audio file.",
                )

            duration = get_duration(audio_path)

            if duration <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid audio duration.",
                )

            silences = detect_silences(
                audio_path
            )

            speech_intervals = speech_from_silence(
                duration,
                silences,
            )

            final_segments = []

            for start, end in speech_intervals:
                final_segments.extend(
                    split_long_segment(
                        start,
                        end,
                    )
                )

            if not final_segments:
                raise HTTPException(
                    status_code=422,
                    detail="No speech detected.",
                )

            return {
                "duration": round(duration, 3),
                "segments": [
                    {
                        "index": index,
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": round(
                            end - start,
                            3,
                        ),
                    }
                    for index, (start, end)
                    in enumerate(
                        final_segments,
                        start=1,
                    )
                ],
                "segment_count": len(
                    final_segments
                ),
                "is_complete": True,
                "mode": "long-audio-ffmpeg",
            }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


if __name__ == "__main__":
    print("=" * 60)
    print("Quran Long Recitation Segmenter")
    print("=" * 60)
    print("Long audio: ENABLED")
    print("Upload streaming: ENABLED")
    print("Model download: NONE")
    print("Device: CPU")
    print(f"Max piece: {MAX_SEGMENT_SECONDS} seconds")
    print(f"Listening: http://{HOST}:{PORT}")
    print("=" * 60)

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        workers=1,
        timeout_keep_alive=300,
    )
