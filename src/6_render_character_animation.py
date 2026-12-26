
#!/usr/bin/env python3
"""Render CPU-only 2D character movement for each podcast timeline segment."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RIG_DIR = ROOT / "temp" / "character_rigs"
RIG_PATH = RIG_DIR / "character_rigs.json"
ANIMATION_PATH = ROOT / "temp" / "animation_timeline.json"
OUTPUT_DIR = ROOT / "temp" / "character_animation"

FPS = 25
WIDTH = 2048
HEIGHT = 1156
VIDEO_CODEC = "libx264"


def log(message: str) -> None:
    print(message, flush=True)


def load_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def feather_mask(mask: np.ndarray) -> np.ndarray:
    mask = cv2.GaussianBlur(mask, (0, 0), 1.4)
    return np.clip(mask.astype(np.float32) / 255.0, 0.0, 1.0)


def load_character_layers(rigs: dict) -> tuple[np.ndarray, list[dict]]:
    background_path = ROOT / rigs["clean_background"]
    background = load_image(background_path)
    background = resize_image(background, WIDTH, HEIGHT)

    characters = []

    for slot in (0, 1):
        info = rigs["characters"].get(str(slot))
        if not info:
            raise RuntimeError(f"Rig metadata missing for speaker slot {slot}")

        mask_path = ROOT / info["mask"]
        mask = load_image(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask.shape[:2] != background.shape[:2]:
            mask = cv2.resize(
                mask,
                (background.shape[1], background.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        alpha = feather_mask(mask)
        original = load_image(ROOT / "input" / "studio_bg.jpg")
        original = resize_image(original, WIDTH, HEIGHT)

        # Keep only the segmented character pixels.
        cutout = original.astype(np.float32)

        characters.append({
            "slot": slot,
            "image": cutout,
            "alpha": alpha,
        })

    return background, characters


def transform_layer(
    image: np.ndarray,
    alpha: np.ndarray,
    slot: int,
    frame_index: int,
    speaker_slot: int | None,
    listener_slot: int | None,
    intent: str,
    energy: float,
    duration: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply restrained breathing, emphasis and listener reaction movement."""

    phase = frame_index / FPS
    active = slot == speaker_slot
    listener = slot == listener_slot

    # Very small movement is intentional: the face overlay remains fixed
    # at the exact coordinates used by Wav2Lip and Step 3.
    breathing = math.sin(phase * 2.0 * math.pi * 0.42 + slot) * 1.15

    emphasis = min(1.0, max(0.0, energy))
    emphasis_bob = 0.0

    if active:
        emphasis_bob = math.sin(phase * 2.0 * math.pi * 1.6) * (
            0.8 + emphasis * 1.4
        )

    nod = 0.0
    if listener and intent in {"question", "agreement", "emphasis"}:
        nod = math.sin(phase * 2.0 * math.pi * 0.75) * 1.0

    translate_y = breathing + emphasis_bob + nod

    height, width = alpha.shape
    matrix = np.float32([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, translate_y],
    ])

    moved_image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    moved_alpha = cv2.warpAffine(
        alpha,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return moved_image, np.clip(moved_alpha, 0.0, 1.0)


def composite(
    background: np.ndarray,
    layers: list[dict],
    frame_index: int,
    animation: dict,
    duration: float,
) -> np.ndarray:
    result = background.astype(np.float32).copy()

    speaker_slot = animation.get("speaker_slot")
    listener_slot = animation.get("listener_slot")
    intent = str(animation.get("intent", "statement"))

    rms = animation.get("rms", [])
    energy = float(rms[min(frame_index, len(rms) - 1)]) if rms else 0.0

    for layer in layers:
        moved_image, moved_alpha = transform_layer(
            layer["image"],
            layer["alpha"],
            layer["slot"],
            frame_index,
            speaker_slot,
            listener_slot,
            intent,
            energy,
            duration,
        )

        alpha = moved_alpha[:, :, None]
        result = result * (1.0 - alpha) + moved_image * alpha

    return np.clip(result, 0, 255).astype(np.uint8)


def render_segment(
    background: np.ndarray,
    layers: list[dict],
    segment: dict,
    output_path: Path,
) -> None:
    index = int(segment["index"])
    duration = float(segment.get("duration", 0.0))

    if duration <= 0:
        raise ValueError(f"Invalid duration in segment {index}: {duration}")

    animation = segment.get("animation", {})
    frame_count = max(1, int(math.ceil(duration * FPS)))

    command = [
        "ffmpeg", "-y",
        "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "pipe:0",
        "-an",
        "-c:v", VIDEO_CODEC,
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-t", f"{duration:.6f}",
        "-movflags", "+faststart",
        str(output_path),
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        assert process.stdin is not None

        for frame_index in range(frame_count):
            frame = composite(
                background,
                layers,
                frame_index,
                animation,
                duration,
            )
            process.stdin.write(frame.tobytes())

        process.stdin.close()
        stderr = process.stderr.read() if process.stderr else b""
        return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg failed for segment {index}: "
                f"{stderr.decode(errors='replace')[-5000:]}"
            )

    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Animation video was not created: {output_path}")

    log(
        f"[animation] segment={index} "
        f"frames={frame_count} duration={duration:.2f}s "
        f"output={output_path.name}"
    )


def main() -> None:
    for path in (RIG_PATH, ANIMATION_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required animation input missing: {path}"
            )

    rigs = json.loads(RIG_PATH.read_text(encoding="utf-8"))
    timeline = json.loads(ANIMATION_PATH.read_text(encoding="utf-8"))

    if len(rigs.get("characters", {})) != 2:
        raise RuntimeError("Exactly two character rigs are required.")

    segments = timeline.get("segments", [])
    if not segments:
        raise RuntimeError("Animation timeline contains no segments.")

    background, layers = load_character_layers(rigs)

    if OUTPUT_DIR.exists():
        for old_file in OUTPUT_DIR.glob("segment_*.mp4"):
            old_file.unlink()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for position, segment in enumerate(segments, start=1):
        if segment.get("type") not in {"speech", "pause"}:
            raise ValueError(
                f"Unsupported segment type: {segment.get('type')}"
            )

        index = int(segment["index"])
        output_path = OUTPUT_DIR / f"segment_{index:04d}.mp4"

        log(
            f"[animation] {position}/{len(segments)} "
            f"type={segment['type']} index={index}"
        )

        render_segment(
            background,
            layers,
            segment,
            output_path,
        )

    log(f"[done] Character animation segments: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
