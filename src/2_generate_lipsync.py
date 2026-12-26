#!/usr/bin/env python3
"""Generate or reuse Wav2Lip clips using verified input fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

STUDIO_BG = ROOT / "input" / "studio_bg.jpg"
TIMELINE = ROOT / "temp" / "timeline.json"
FACE_DIR = ROOT / "temp" / "faces"
LIPSYNC_DIR = ROOT / "temp" / "lipsync"
CACHE_MANIFEST = LIPSYNC_DIR / "cache_manifest.json"

WAV2LIP_DIR = Path(
    os.environ.get("WAV2LIP_DIR", str(ROOT / "Wav2Lip"))
).resolve()

REFERENCE_WIDTH = 2048
REFERENCE_HEIGHT = 1156

FACE_REGIONS = {
    0: (370, 335, 720, 680),
    1: (1410, 335, 1770, 680),
}

LIPSYNC_CACHE_VERSION = "wav2lip-cache-v2"


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict[str, Any]:
    if not CACHE_MANIFEST.is_file():
        return {"version": LIPSYNC_CACHE_VERSION, "entries": {}}

    try:
        data = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
        if data.get("version") != LIPSYNC_CACHE_VERSION:
            return {"version": LIPSYNC_CACHE_VERSION, "entries": {}}
        if not isinstance(data.get("entries"), dict):
            return {"version": LIPSYNC_CACHE_VERSION, "entries": {}}
        return data
    except (OSError, json.JSONDecodeError):
        log("[cache] Lip-sync manifest invalid; rebuilding it.")
        return {"version": LIPSYNC_CACHE_VERSION, "entries": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    LIPSYNC_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_MANIFEST.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    temporary.replace(CACHE_MANIFEST)


def run_command(
    command: list[str],
    cwd: Path | None = None,
) -> None:
    log("[cmd] " + " ".join(map(str, command)))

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
        WAV2LIP_DIR
        / "face_detection"
        / "detection"
        / "sfd"
        / "s3fd.pth",
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file() or path.stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            "Wav2Lip installation is incomplete:\n- "
            + "\n- ".join(missing)
        )


def scale_face_region(
    region: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region

    scaled = (
        round(x1 * scale_x),
        round(y1 * scale_y),
        round(x2 * scale_x),
        round(y2 * scale_y),
    )

    sx1, sy1, sx2, sy2 = scaled

    if not (
        0 <= sx1 < sx2 <= width
        and 0 <= sy1 < sy2 <= height
    ):
        raise ValueError(
            f"Invalid scaled face region: {scaled}. "
            f"Image dimensions: {width}x{height}"
        )

    return scaled


def prepare_face_crops() -> dict[int, Path]:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(
            f"Studio image not found: {STUDIO_BG}"
        )

    with Image.open(STUDIO_BG) as source:
        image = source.convert("RGB")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid studio image dimensions: {width}x{height}"
        )

    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    log(f"[image] Actual dimensions: {width}x{height}")
    log(
        f"[image] Coordinate scaling: "
        f"x={scale_x:.6f}, y={scale_y:.6f}"
    )

    FACE_DIR.mkdir(parents=True, exist_ok=True)

    crops: dict[int, Path] = {}

    for slot, original_region in FACE_REGIONS.items():
        scaled_region = scale_face_region(
            original_region,
            scale_x,
            scale_y,
            width,
            height,
        )

        crop_path = FACE_DIR / f"speaker_{slot}.png"
        face_crop = image.crop(scaled_region)
        face_crop.save(crop_path, format="PNG")

        if not crop_path.is_file() or crop_path.stat().st_size == 0:
            raise RuntimeError(
                f"Failed to create face crop for speaker {slot}"
            )

        crops[slot] = crop_path

        log(
            f"[face] speaker_slot={slot} "
            f"region={scaled_region} "
            f"crop_size={face_crop.size}"
        )

    image.close()

    if len(crops) != 2:
        raise RuntimeError(
            f"Expected 2 face crops, generated {len(crops)}."
        )

    return crops


def generate_lipsync(
    face_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:
    if not face_path.is_file():
        raise FileNotFoundError(f"Face crop missing: {face_path}")

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file missing: {audio_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)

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


def media_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path}: {result.stderr[-3000:]}"
        )

    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid media duration for {path}"
        ) from exc

    if duration <= 0:
        raise RuntimeError(f"Non-positive media duration: {path}")

    return duration


def validate_lipsync_video(
    path: Path,
    expected_audio_duration: float,
) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type,width,height",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        return False

    try:
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            return False

        if int(streams[0].get("width", 0)) <= 0:
            return False
        if int(streams[0].get("height", 0)) <= 0:
            return False

        actual_duration = media_duration(path)

        # Wav2Lip output should cover almost all of its source speech.
        if actual_duration < expected_audio_duration - 0.75:
            log(
                f"[cache] Clip too short: {actual_duration:.2f}s "
                f"for {expected_audio_duration:.2f}s audio."
            )
            return False

        return True

    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False
    except Exception as exc:
        log(f"[cache] Video validation error: {exc}")
        return False


def lipsync_signature(
    audio_path: Path,
    face_path: Path,
    slot: int,
) -> str:
    payload = {
        "version": LIPSYNC_CACHE_VERSION,
        "audio_sha256": sha256_file(audio_path),
        "face_sha256": sha256_file(face_path),
        "speaker_slot": slot,
        "model": "wav2lip_gan",
        "resize_factor": 1,
        "nosmooth": True,
    }

    encoded = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def main() -> None:
    if not TIMELINE.is_file():
        raise FileNotFoundError(
            f"Timeline missing: {TIMELINE}. Run Step 1 first."
        )

    validate_installation()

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

    manifest = load_manifest()
    old_entries = manifest.get("entries", {})
    new_entries: dict[str, Any] = {}

    generated_count = 0
    reused_count = 0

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

        audio_duration = media_duration(audio_path)

        output_path = (
            LIPSYNC_DIR
            / f"lip_{index:04d}_slot{slot}.mp4"
        )

        signature = lipsync_signature(
            audio_path,
            crops[slot],
            slot,
        )

        cache_key = str(index)
        old_entry = old_entries.get(cache_key)

        cache_hit = (
            isinstance(old_entry, dict)
            and old_entry.get("signature") == signature
            and old_entry.get("video_sha256") == (
                sha256_file(output_path)
                if output_path.is_file()
                else None
            )
            and validate_lipsync_video(
                output_path,
                audio_duration,
            )
        )

        log(
            f"[lipsync] {position}/{len(segments)} "
            f"speaker={segment['speaker']} slot={slot}"
        )

        if cache_hit:
            reused_count += 1
            log(f"[cache] Reusing verified clip: {output_path.name}")
        else:
            log(
                f"[cache] Cache miss for segment {index}; "
                "running Wav2Lip."
            )

            generate_lipsync(
                crops[slot],
                audio_path,
                output_path,
            )

            if not validate_lipsync_video(
                output_path,
                audio_duration,
            ):
                raise RuntimeError(
                    f"Generated lip-sync video failed validation: "
                    f"{output_path}"
                )

            generated_count += 1

        segment["lipsync_video"] = str(
            output_path.relative_to(ROOT)
        ).replace("\\", "/")

        new_entries[cache_key] = {
            "signature": signature,
            "video_sha256": sha256_file(output_path),
            "video": output_path.name,
        }

    # Keep only entries for speech segments in the current script.
    save_manifest({
        "version": LIPSYNC_CACHE_VERSION,
        "entries": new_entries,
    })

    TIMELINE.write_text(
        json.dumps(
            timeline,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log(
        f"[done] Lip-sync clips: generated={generated_count}, "
        f"reused={reused_count}, total={len(segments)}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"[fatal] {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
