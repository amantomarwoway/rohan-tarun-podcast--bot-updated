
#!/usr/bin/env python3
"""Generate fresh Wav2Lip clips from both characters in studio_bg.jpg."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STUDIO_BG = ROOT / "input" / "studio_bg.jpg"
TIMELINE = ROOT / "temp" / "timeline.json"
FACE_DIR = ROOT / "temp" / "faces"
LIPSYNC_DIR = ROOT / "temp" / "lipsync"

WAV2LIP_DIR = Path(
    os.environ.get("WAV2LIP_DIR", str(ROOT / "Wav2Lip"))
).resolve()

# Updated face regions for the supplied 2048 x 1156 studio image.
# Format: (left, top, right, bottom).
FACE_REGIONS = {
    0: (370, 335, 720, 680),      # First speaker: left character
    1: (1410, 335, 1770, 680),   # Second speaker: right character
}


def run_command(command: list[str], cwd: Path | None = None) -> None:
    print("[cmd]", " ".join(map(str, command)), flush=True)

    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}):\n"
            f"{' '.join(map(str, command))}\n"
            f"STDOUT:\n{result.stdout[-4000:]}\n"
            f"STDERR:\n{result.stderr[-6000:]}"
        )


def validate_installation() -> None:
    required = [
        WAV2LIP_DIR / "inference.py",
        WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth",
        WAV2LIP_DIR / "face_detection" / "detection" / "sfd" / "s3fd.pth",
    ]

    missing = [str(path) for path in required if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Wav2Lip installation is incomplete:\n- "
            + "\n- ".join(missing)
        )


def prepare_face_crops() -> dict[int, Path]:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(
            f"Studio image not found: {STUDIO_BG}"
        )

    image = Image.open(STUDIO_BG).convert("RGB")
    width, height = image.size

    if (width, height) != (2048, 1156):
        raise ValueError(
            f"Unexpected studio image dimensions: {width}x{height}. "
            "The configured face coordinates are for 2048x1156."
        )

    FACE_DIR.mkdir(parents=True, exist_ok=True)
    crops: dict[int, Path] = {}

    for slot, region in FACE_REGIONS.items():
        x1, y1, x2, y2 = region

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                f"Face region for speaker slot {slot} is outside "
                f"the image: {region}"
            )

        crop_path = FACE_DIR / f"speaker_{slot}.png"

        image.crop(region).save(
            crop_path,
            format="PNG",
        )

        crops[slot] = crop_path

        print(
            f"[face] speaker_slot={slot} "
            f"region={region} output={crop_path}",
            flush=True,
        )

    return crops


def generate_lipsync(
    face_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:
    command = [
        sys.executable,
        "inference.py",
        "--checkpoint_path",
        "checkpoints/wav2lip_gan.pth",
        "--face",
        str(face_path.resolve()),
        "--audio",
        str(audio_path.resolve()),
        "--outfile",
        str(output_path.resolve()),
        "--nosmooth",
        "--resize_factor",
        "1",
    ]

    run_command(command, cwd=WAV2LIP_DIR)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(
            f"Wav2Lip did not create a valid clip: {output_path}"
        )


def main() -> None:
    if not TIMELINE.is_file():
        raise FileNotFoundError(
            f"Timeline missing: {TIMELINE}. Run Step 1 first."
        )

    validate_installation()

    # Remove all previous lip-sync outputs.
    # Every workflow execution generates fresh clips.
    if LIPSYNC_DIR.exists():
        shutil.rmtree(LIPSYNC_DIR)

    if FACE_DIR.exists():
        shutil.rmtree(FACE_DIR)

    LIPSYNC_DIR.mkdir(parents=True, exist_ok=True)
    FACE_DIR.mkdir(parents=True, exist_ok=True)

    crops = prepare_face_crops()

    timeline = json.loads(
        TIMELINE.read_text(encoding="utf-8")
    )

    segments = [
        segment
        for segment in timeline.get("segments", [])
        if segment.get("type") == "speech"
    ]

    if not segments:
        raise ValueError("Timeline contains no speech segments.")

    for position, segment in enumerate(segments, start=1):
        index = int(segment["index"])
        slot = int(segment["speaker_slot"])

        if slot not in crops:
            raise ValueError(
                f"Invalid speaker slot {slot} in segment {index}."
            )

        audio_path = ROOT / segment["audio_wav"]

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Speech audio missing: {audio_path}"
            )

        output_path = (
            LIPSYNC_DIR
            / f"lip_{index:04d}_slot{slot}.mp4"
        )

        print(
            f"[lipsync] {position}/{len(segments)} "
            f"speaker={segment['speaker']} slot={slot}",
            flush=True,
        )

        generate_lipsync(
            crops[slot],
            audio_path,
            output_path,
        )

        segment["lipsync_video"] = str(
            output_path.relative_to(ROOT)
        ).replace("\\", "/")

    TIMELINE.write_text(
        json.dumps(
            timeline,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"[done] Fresh lip-sync clips generated: {len(segments)}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
