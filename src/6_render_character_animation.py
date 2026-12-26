**Complete updated file — `src/6_render_character_animation.py`**

Purani file ko poora replace karke ye code paste karo:

```python
#!/usr/bin/env python3
"""Render CPU-only 2D character movement from MediaPipe pose landmarks."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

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

# Conservative 2D movement limits. These are pixels in the output frame.
MAX_ELBOW_MOVE = 13.0
MAX_WRIST_MOVE = 23.0
ARM_INFLUENCE_RADIUS = 105.0
BODY_BREATHING_PIXELS = 1.5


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


def scaled_landmarks(
    info: dict[str, Any],
    source_width: int,
    source_height: int,
) -> dict[str, tuple[float, float]]:
    """Convert Step 4 source-image pixel landmarks to output coordinates."""

    points = info.get("pose_landmarks", {})
    result: dict[str, tuple[float, float]] = {}

    scale_x = WIDTH / float(source_width)
    scale_y = HEIGHT / float(source_height)

    for name, point in points.items():
        if (
            isinstance(point, (list, tuple))
            and len(point) >= 2
            and point[0] is not None
            and point[1] is not None
        ):
            result[name] = (
                float(point[0]) * scale_x,
                float(point[1]) * scale_y,
            )

    return result


def load_character_layers(
    rigs: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    background_path = ROOT / rigs["clean_background"]
    background_source = load_image(background_path)

    source_width = int(rigs["width"])
    source_height = int(rigs["height"])

    if background_source.shape[1] != source_width or background_source.shape[0] != source_height:
        raise RuntimeError(
            "Clean background dimensions do not match rig metadata."
        )

    background = resize_image(background_source, WIDTH, HEIGHT)

    original_path = ROOT / rigs.get("source", "input/studio_bg.jpg")
    original_source = load_image(original_path)

    if original_source.shape[1] != source_width or original_source.shape[0] != source_height:
        raise RuntimeError(
            "Studio image dimensions do not match rig metadata."
        )

    original = resize_image(original_source, WIDTH, HEIGHT)
    characters: list[dict[str, Any]] = []

    for slot in (0, 1):
        info = rigs.get("characters", {}).get(str(slot))
        if not info:
            raise RuntimeError(f"Rig metadata missing for speaker slot {slot}")

        mask_path = ROOT / info["mask"]
        mask = load_image(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask.shape[:2] != (source_height, source_width):
            raise RuntimeError(
                f"Character {slot} mask dimensions do not match rig metadata."
            )

        mask = cv2.resize(
            mask,
            (WIDTH, HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )

        characters.append({
            "slot": slot,
            "image": original.copy(),
            "alpha": feather_mask(mask),
            "pose": scaled_landmarks(
                info,
                source_width,
                source_height,
            ),
        })

    return background, characters


def smooth_pulse(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def gesture_direction(
    slot: int,
    frame_index: int,
    intent: str,
    energy: float,
) -> tuple[float, float]:
    """Return a restrained gesture direction for the active speaker."""

    phase = frame_index / FPS
    energy = max(0.0, min(1.0, energy))

    emphasis_intents = {
        "question",
        "explanation",
        "explain",
        "emphasis",
        "shock",
        "excited",
        "agreement",
    }

    intent_gain = 1.0 if intent.lower() in emphasis_intents else 0.55
    pulse = 0.5 + 0.5 * math.sin(phase * 2.0 * math.pi * 0.72)
    strength = smooth_pulse(energy) * intent_gain * (0.35 + 0.65 * pulse)

    # Alternate the preferred outward direction between the two characters.
    horizontal = math.sin(phase * 2.0 * math.pi * 0.38 + slot * math.pi)
    vertical = -0.55 if intent.lower() in {
        "question", "shock", "excited", "emphasis"
    } else -0.25

    return horizontal * strength, vertical * strength


def apply_local_joint_warp(
    image: np.ndarray,
    alpha: np.ndarray,
    pose: dict[str, tuple[float, float]],
    side: str,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a small local displacement around one elbow and wrist.

    This is a 2D image warp, not a 3D skeletal rig. The head and face region
    are deliberately excluded to protect the fixed Wav2Lip overlay.
    """

    shoulder = pose.get(f"{side}_shoulder")
    elbow = pose.get(f"{side}_elbow")
    wrist = pose.get(f"{side}_wrist")

    if shoulder is None or elbow is None or wrist is None:
        return image, alpha

    shoulder_x, shoulder_y = shoulder
    elbow_x, elbow_y = elbow
    wrist_x, wrist_y = wrist

    # Ignore implausible or out-of-frame landmarks.
    points = (shoulder, elbow, wrist)
    if any(
        x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT
        for x, y in points
    ):
        return image, alpha

    # The shoulder is an anchor. Only the lower arm region is displaced.
    radius = ARM_INFLUENCE_RADIUS
    x_min = max(0, int(min(shoulder_x, elbow_x, wrist_x) - radius))
    x_max = min(WIDTH, int(max(shoulder_x, elbow_x, wrist_x) + radius))
    y_min = max(0, int(min(shoulder_y, elbow_y, wrist_y) - radius))
    y_max = min(HEIGHT, int(max(shoulder_y, elbow_y, wrist_y) + radius))

    if x_max - x_min < 4 or y_max - y_min < 4:
        return image, alpha

    # Keep the head/face area fixed. The warp starts below the shoulder line.
    safe_top = max(0, int(shoulder_y - 12))
    y_min = max(y_min, safe_top)

    if y_max - y_min < 4:
        return image, alpha

    roi_image = image[y_min:y_max, x_min:x_max]
    roi_alpha = alpha[y_min:y_max, x_min:x_max]

    roi_h, roi_w = roi_alpha.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(roi_w, dtype=np.float32) + x_min,
        np.arange(roi_h, dtype=np.float32) + y_min,
    )

    # A small gesture moves elbow and wrist progressively more than shoulder.
    elbow_dx = dx * MAX_ELBOW_MOVE
    elbow_dy = dy * MAX_ELBOW_MOVE
    wrist_dx = dx * MAX_WRIST_MOVE
    wrist_dy = dy * MAX_WRIST_MOVE

    sigma = radius * 0.72
    denominator = 2.0 * sigma * sigma

    elbow_weight = np.exp(
        -(
            (grid_x - elbow_x) ** 2
            + (grid_y - elbow_y) ** 2
        ) / denominator
    ).astype(np.float32)

    wrist_weight = np.exp(
        -(
            (grid_x - wrist_x) ** 2
            + (grid_y - wrist_y) ** 2
        ) / denominator
    ).astype(np.float32)

    # Combine local influences without allowing excessive displacement.
    total_weight = np.maximum(1.0, elbow_weight + wrist_weight)
    displacement_x = (
        elbow_weight * elbow_dx + wrist_weight * wrist_dx
    ) / total_weight
    displacement_y = (
        elbow_weight * elbow_dy + wrist_weight * wrist_dy
    ) / total_weight

    # Inverse mapping for cv2.remap.
    map_x = (
        np.arange(roi_w, dtype=np.float32)[None, :]
        + np.zeros((roi_h, 1), dtype=np.float32)
        - displacement_x
    )
    map_y = (
        np.arange(roi_h, dtype=np.float32)[:, None]
        + np.zeros((1, roi_w), dtype=np.float32)
        - displacement_y
    )

    warped_image = cv2.remap(
        roi_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )

    warped_alpha = cv2.remap(
        roi_alpha,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    result_image = image.copy()
    result_alpha = alpha.copy()

    result_image[y_min:y_max, x_min:x_max] = warped_image
    result_alpha[y_min:y_max, x_min:x_max] = np.clip(
        warped_alpha,
        0.0,
        1.0,
    )

    return result_image, result_alpha


def transform_layer(
    layer: dict[str, Any],
    frame_index: int,
    speaker_slot: int | None,
    listener_slot: int | None,
    intent: str,
    energy: float,
) -> tuple[np.ndarray, np.ndarray]:
    slot = int(layer["slot"])
    image = layer["image"]
    alpha = layer["alpha"]
    pose = layer["pose"]

    phase = frame_index / FPS
    active = slot == speaker_slot
    listener = slot == listener_slot

    # Low-amplitude torso breathing. Face is protected by a body-only mask.
    breathing = (
        math.sin(phase * 2.0 * math.pi * 0.42 + slot)
        * BODY_BREATHING_PIXELS
    )

    body_mask = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

    shoulder_points = [
        pose.get("left_shoulder"),
        pose.get("right_shoulder"),
    ]
    valid_shoulders = [p for p in shoulder_points if p is not None]

    if valid_shoulders:
        shoulder_y = min(point[1] for point in valid_shoulders)
        body_start = max(0, int(shoulder_y - 8))
    else:
        body_start = int(HEIGHT * 0.40)

    body_mask[body_start:, :] = 1.0
    body_mask = cv2.GaussianBlur(body_mask, (0, 0), 18.0)

    translate_y = breathing

    if active:
        translate_y += (
            math.sin(phase * 2.0 * math.pi * 1.15)
            * (0.5 + max(0.0, min(1.0, energy)) * 1.2)
        )
    elif listener:
        reaction_intents = {
            "question", "agreement", "shock", "emphasis", "excited"
        }
        if intent.lower() in reaction_intents:
            translate_y += math.sin(
                phase * 2.0 * math.pi * 0.72
            ) * 1.3

    # Translate only the body portion, not the Wav2Lip face area.
    translate_matrix = np.float32([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, translate_y],
    ])

    moved_image = cv2.warpAffine(
        image,
        translate_matrix,
        (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )

    moved_alpha = cv2.warpAffine(
        alpha,
        translate_matrix,
        (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Blend the body translation with the unchanged face/head region.
    body_alpha = body_mask[:, :, None]
    image = (
        image.astype(np.float32) * (1.0 - body_alpha)
        + moved_image.astype(np.float32) * body_alpha
    ).astype(np.uint8)

    alpha = (
        alpha * (1.0 - body_mask)
        + moved_alpha * body_mask
    )

    # Speaker gestures are derived from detected shoulder/elbow/wrist points.
    if active:
        direction_x, direction_y = gesture_direction(
            slot,
            frame_index,
            intent,
            energy,
        )

        for side in ("left", "right"):
            # Alternate arm emphasis so both arms do not move identically.
            side_factor = 1.0 if side == "left" else 0.72
            image, alpha = apply_local_joint_warp(
                image,
                alpha,
                pose,
                side,
                direction_x * side_factor,
                direction_y,
            )

    return image, np.clip(alpha, 0.0, 1.0)


def composite(
    background: np.ndarray,
    layers: list[dict[str, Any]],
    frame_index: int,
    animation: dict[str, Any],
) -> np.ndarray:
    result = background.astype(np.float32).copy()

    speaker_slot = animation.get("speaker_slot")
    listener_slot = animation.get("listener_slot")
    intent = str(animation.get("intent", "statement"))

    rms_values = animation.get("rms", [])
    if isinstance(rms_values, list) and rms_values:
        energy = float(
            rms_values[min(frame_index, len(rms_values) - 1)]
        )
    else:
        energy = 0.0

    for layer in layers:
        moved_image, moved_alpha = transform_layer(
            layer,
            frame_index,
            speaker_slot,
            listener_slot,
            intent,
            energy,
        )

        alpha = moved_alpha[:, :, None]
        result = (
            result * (1.0 - alpha)
            + moved_image.astype(np.float32) * alpha
        )

    return np.clip(result, 0, 255).astype(np.uint8)


def render_segment(
    background: np.ndarray,
    layers: list[dict[str, Any]],
    segment: dict[str, Any],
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
```

