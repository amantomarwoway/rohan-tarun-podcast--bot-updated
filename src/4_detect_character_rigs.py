
#!/usr/bin/env python3
"""Detect and prepare two character rigs from a single studio image.

CPU-only MediaPipe processing:
- Processes left and right character regions independently.
- Extracts Pose landmarks and segmentation masks.
- Extracts FaceMesh landmarks for facial animation.
- Records shoulder, elbow, wrist, hip, knee and head pivots.
- Creates a clean background plate using OpenCV inpainting.

The source studio image is never modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"
OUTPUT_DIR = TEMP_DIR / "character_rigs"

STUDIO_BG = INPUT_DIR / "studio_bg.jpg"

# Character search regions are intentionally broad.
# Pose and FaceMesh perform detection inside each region.
# These are not fixed face crop coordinates.
CHARACTER_REGIONS = {
    0: "left",
    1: "right",
}

POSE_CONFIDENCE = 0.45
FACE_CONFIDENCE = 0.45
SEGMENTATION_THRESHOLD = 0.35
INPAINT_RADIUS = 7

POSE_NAMES = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


def log(message: str) -> None:
    print(message, flush=True)


def validate_image(image: np.ndarray) -> None:
    if image is None or image.size == 0:
        raise RuntimeError("OpenCV could not read the studio image.")

    height, width = image.shape[:2]

    if width < 640 or height < 360:
        raise ValueError(
            f"Studio image is too small: {width}x{height}. "
            "Use a clear, high-resolution 16:9 image."
        )

    if width / height < 1.5 or width / height > 2.0:
        raise ValueError(
            f"Unexpected studio aspect ratio: {width}x{height}. "
            "Expected a landscape studio image."
        )


def character_crop(
    image: np.ndarray,
    slot: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    middle = width // 2

    # Small overlap around the center avoids cutting off a shoulder.
    overlap = max(8, int(width * 0.025))

    if slot == 0:
        x1, x2 = 0, min(width, middle + overlap)
    else:
        x1, x2 = max(0, middle - overlap), width

    return image[:, x1:x2].copy(), (x1, 0, x2, height)


def landmark_to_pixel(
    landmark: Any,
    crop_width: int,
    crop_height: int,
    offset_x: int,
    offset_y: int,
) -> tuple[int, int]:
    x = int(round(landmark.x * crop_width)) + offset_x
    y = int(round(landmark.y * crop_height)) + offset_y

    return x, y


def extract_pose(
    crop: np.ndarray,
    offset_x: int,
    offset_y: int,
) -> tuple[dict[str, list[int]], np.ndarray]:
    height, width = crop.shape[:2]

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    with mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=True,
        min_detection_confidence=POSE_CONFIDENCE,
    ) as pose:

        result = pose.process(rgb)

    if result.pose_landmarks is None:
        raise RuntimeError(
            "MediaPipe Pose did not detect a character in one of "
            "the left/right image regions. Use a clearer full-body image."
        )

    points: dict[str, list[int]] = {}

    for name, index in POSE_NAMES.items():
        landmark = result.pose_landmarks.landmark[index]

        if landmark.visibility < 0.20:
            continue

        points[name] = list(
            landmark_to_pixel(
                landmark,
                width,
                height,
                offset_x,
                offset_y,
            )
        )

    if result.segmentation_mask is None:
        raise RuntimeError(
            "MediaPipe did not return a person segmentation mask."
        )

    probability = np.clip(
        result.segmentation_mask,
        0.0,
        1.0,
    )

    mask = (
        probability >= SEGMENTATION_THRESHOLD
    ).astype(np.uint8) * 255

    # Remove isolated segmentation noise.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5),
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    full_mask = np.zeros(
        (offset_y + height, offset_x + width),
        dtype=np.uint8,
    )

    full_mask[
        offset_y:offset_y + height,
        offset_x:offset_x + width,
    ] = mask

    return points, full_mask


def extract_face_mesh(
    image: np.ndarray,
    slot: int,
) -> list[list[int]]:
    crop, bounds = character_crop(image, slot)
    x1, y1, _, _ = bounds

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=FACE_CONFIDENCE,
    ) as face_mesh:

        result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        raise RuntimeError(
            f"FaceMesh failed to detect character {slot}. "
            "Both faces must be clearly visible."
        )

    height, width = crop.shape[:2]

    landmarks = []

    for landmark in result.multi_face_landmarks[0].landmark:
        landmarks.append(
            list(
                landmark_to_pixel(
                    landmark,
                    width,
                    height,
                    x1,
                    y1,
                )
            )
        )

    return landmarks


def save_mask(
    mask: np.ndarray,
    path: Path,
) -> None:
    if not cv2.imwrite(str(path), mask):
        raise RuntimeError(f"Could not save mask: {path}")


def create_background_plate(
    image: np.ndarray,
    combined_mask: np.ndarray,
) -> np.ndarray:
    height, width = image.shape[:2]

    if combined_mask.shape != (height, width):
        raise ValueError("Combined character mask has wrong dimensions.")

    # Expand the mask slightly to avoid leaving thin character-edge traces.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (11, 11),
    )

    expanded = cv2.dilate(
        combined_mask,
        kernel,
        iterations=1,
    )

    return cv2.inpaint(
        image,
        expanded,
        INPAINT_RADIUS,
        cv2.INPAINT_TELEA,
    )


def main() -> None:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(
            f"Missing studio image: {STUDIO_BG}"
        )

    image = cv2.imread(
        str(STUDIO_BG),
        cv2.IMREAD_COLOR,
    )

    validate_image(image)

    height, width = image.shape[:2]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rigs: dict[str, Any] = {
        "source": "input/studio_bg.jpg",
        "width": width,
        "height": height,
        "characters": {},
    }

    combined_mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    for slot, position in CHARACTER_REGIONS.items():
        log(
            f"[rig] Detecting character slot={slot} "
            f"position={position}"
        )

        crop, bounds = character_crop(image, slot)
        x1, y1, x2, y2 = bounds

        pose_points, mask = extract_pose(
            crop,
            x1,
            y1,
        )

        face_points = extract_face_mesh(
            image,
            slot,
        )

        if mask.shape != combined_mask.shape:
            raise RuntimeError(
                f"Character {slot} mask dimensions do not match image."
            )

        combined_mask = cv2.bitwise_or(
            combined_mask,
            mask,
        )

        mask_path = OUTPUT_DIR / f"character_{slot}_mask.png"

        save_mask(
            mask,
            mask_path,
        )

        rigs["characters"][str(slot)] = {
            "position": position,
            "region": [x1, y1, x2, y2],
            "pose_landmarks": pose_points,
            "face_landmarks": face_points,
            "mask": str(
                mask_path.relative_to(ROOT)
            ).replace("\\", "/"),
            "pivots": {
                name: pose_points.get(name)
                for name in (
                    "left_shoulder",
                    "right_shoulder",
                    "left_elbow",
                    "right_elbow",
                    "left_wrist",
                    "right_wrist",
                    "left_hip",
                    "right_hip",
                    "nose",
                    "left_ear",
                    "right_ear",
                )
            },
        }

        log(
            f"[rig] slot={slot} "
            f"pose_points={len(pose_points)} "
            f"face_points={len(face_points)}"
        )

    combined_path = OUTPUT_DIR / "combined_character_mask.png"

    save_mask(
        combined_mask,
        combined_path,
    )

    background = create_background_plate(
        image,
        combined_mask,
    )

    background_path = OUTPUT_DIR / "clean_background.png"

    if not cv2.imwrite(str(background_path), background):
        raise RuntimeError(
            "Failed to save the inpainted background plate."
        )

    rigs["combined_mask"] = str(
        combined_path.relative_to(ROOT)
    ).replace("\\", "/")

    rigs["clean_background"] = str(
        background_path.relative_to(ROOT)
    ).replace("\\", "/")

    rigs["inpaint_method"] = "opencv_telea"
    rigs["coordinate_system"] = "original_image_pixels"

    rig_path = OUTPUT_DIR / "character_rigs.json"

    rig_path.write_text(
        json.dumps(
            rigs,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log(f"[done] Character rig metadata: {rig_path}")
    log(f"[done] Clean background: {background_path}")
    log(f"[done] Character masks: {OUTPUT_DIR}")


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
