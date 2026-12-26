#!/usr/bin/env python3
"""Extract two character rigs and an inpainted studio background on CPU."""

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
OUTPUT_DIR = ROOT / "temp" / "character_rigs"
STUDIO_BG = INPUT_DIR / "studio_bg.jpg"

POSE_CONFIDENCE = 0.45
FACE_CONFIDENCE = 0.45
SEGMENTATION_THRESHOLD = 0.35
INPAINT_RADIUS = 7

POSE_NAMES = {
    "nose": 0,
    "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6,
    "left_ear": 7, "right_ear": 8,
    "mouth_left": 9, "mouth_right": 10,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}


def log(message: str) -> None:
    print(message, flush=True)


def character_crop(
    image: np.ndarray,
    slot: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    middle = width // 2
    overlap = max(8, int(width * 0.025))

    if slot == 0:
        x1, x2 = 0, min(width, middle + overlap)
    elif slot == 1:
        x1, x2 = max(0, middle - overlap), width
    else:
        raise ValueError(f"Invalid character slot: {slot}")

    return image[:, x1:x2].copy(), (x1, 0, x2, height)


def landmark_to_pixel(
    landmark: Any,
    crop_width: int,
    crop_height: int,
    offset_x: int,
    offset_y: int,
) -> list[int]:
    return [
        int(round(landmark.x * crop_width)) + offset_x,
        int(round(landmark.y * crop_height)) + offset_y,
    ]


def extract_pose(
    crop: np.ndarray,
    bounds: tuple[int, int, int, int],
    full_width: int,
    full_height: int,
) -> tuple[dict[str, list[int]], np.ndarray]:
    x1, y1, _, _ = bounds
    crop_height, crop_width = crop.shape[:2]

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
            "Pose detection failed in a character region. "
            "Use an image where both characters are fully visible."
        )

    points = {}

    for name, index in POSE_NAMES.items():
        landmark = result.pose_landmarks.landmark[index]
        if landmark.visibility >= 0.20:
            points[name] = landmark_to_pixel(
                landmark, crop_width, crop_height, x1, y1
            )

    if result.segmentation_mask is None:
        raise RuntimeError("MediaPipe returned no segmentation mask.")

    probability = np.clip(result.segmentation_mask, 0.0, 1.0)
    local_mask = (
        probability >= SEGMENTATION_THRESHOLD
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )
    local_mask = cv2.morphologyEx(
        local_mask, cv2.MORPH_CLOSE, kernel
    )

    full_mask = np.zeros(
        (full_height, full_width),
        dtype=np.uint8,
    )
    full_mask[
        y1:y1 + crop_height,
        x1:x1 + crop_width,
    ] = local_mask

    return points, full_mask


def extract_face_mesh(
    image: np.ndarray,
    slot: int,
) -> list[list[int]]:
    """FaceMesh is optional; pose and segmentation drive this pipeline."""
    crop, bounds = character_crop(image, slot)
    x1, y1, _, _ = bounds
    height, width = crop.shape[:2]

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    try:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=FACE_CONFIDENCE,
        ) as mesh:
            result = mesh.process(rgb)

        if not result.multi_face_landmarks:
            log(
                f"[warning] FaceMesh did not detect character slot {slot}; "
                "continuing without face landmarks."
            )
            return []

        points = [
            landmark_to_pixel(
                point, width, height, x1, y1
            )
            for point in result.multi_face_landmarks[0].landmark
        ]

        log(
            f"[face] Character slot {slot}: "
            f"{len(points)} face landmarks detected."
        )
        return points

    except Exception as exc:
        log(
            f"[warning] FaceMesh error for character slot {slot}: "
            f"{exc}. Continuing without face landmarks."
        )
        return []


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image: {path}")


def create_background_plate(
    image: np.ndarray,
    combined_mask: np.ndarray,
) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (11, 11)
    )
    expanded = cv2.dilate(
        combined_mask, kernel, iterations=1
    )
    return cv2.inpaint(
        image,
        expanded,
        INPAINT_RADIUS,
        cv2.INPAINT_TELEA,
    )


def main() -> None:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(f"Missing image: {STUDIO_BG}")

    image = cv2.imread(str(STUDIO_BG), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"OpenCV cannot decode {STUDIO_BG}")

    height, width = image.shape[:2]

    if width < 640 or height < 360:
        raise ValueError("Studio image must be at least 640x360.")

    if not 1.5 <= width / height <= 2.0:
        raise ValueError("Studio image must be landscape, near 16:9.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined_mask = np.zeros((height, width), dtype=np.uint8)

    rigs = {
        "source": "input/studio_bg.jpg",
        "width": width,
        "height": height,
        "coordinate_system": "original_image_pixels",
        "characters": {},
    }

    for slot, position in ((0, "left"), (1, "right")):
        log(f"[rig] Processing {position} character.")

        crop, bounds = character_crop(image, slot)

        pose_points, mask = extract_pose(
            crop, bounds, width, height
        )

        # FaceMesh is optional. Pose and mask are still mandatory.
        face_points = extract_face_mesh(image, slot)

        if mask.shape != combined_mask.shape:
            raise RuntimeError("Character mask dimensions mismatch.")

        combined_mask = cv2.bitwise_or(combined_mask, mask)

        mask_path = OUTPUT_DIR / f"character_{slot}_mask.png"
        save_image(mask_path, mask)

        pivots = {
            name: pose_points.get(name)
            for name in (
                "nose",
                "left_ear", "right_ear",
                "left_shoulder", "right_shoulder",
                "left_elbow", "right_elbow",
                "left_wrist", "right_wrist",
                "left_hip", "right_hip",
            )
        }

        rigs["characters"][str(slot)] = {
            "position": position,
            "region": list(bounds),
            "pose_landmarks": pose_points,
            "face_landmarks": face_points,
            "pivots": pivots,
            "mask": str(mask_path.relative_to(ROOT)).replace("\\", "/"),
        }

        log(
            f"[rig] {position}: pose={len(pose_points)}, "
            f"face={len(face_points)}"
        )

    combined_path = OUTPUT_DIR / "combined_character_mask.png"
    background_path = OUTPUT_DIR / "clean_background.png"
    metadata_path = OUTPUT_DIR / "character_rigs.json"

    save_image(combined_path, combined_mask)

    background = create_background_plate(image, combined_mask)
    save_image(background_path, background)

    rigs["combined_mask"] = str(
        combined_path.relative_to(ROOT)
    ).replace("\\", "/")
    rigs["clean_background"] = str(
        background_path.relative_to(ROOT)
    ).replace("\\", "/")
    rigs["inpaint_method"] = "opencv_telea"

    metadata_path.write_text(
        json.dumps(rigs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log(f"[done] Rig metadata: {metadata_path}")
    log(f"[done] Background plate: {background_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
