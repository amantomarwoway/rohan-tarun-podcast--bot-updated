
#!/usr/bin/env python3
"""Build dialogue- and audio-driven animation cues for both characters."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
TIMELINE_PATH = ROOT / "temp" / "timeline.json"
OUTPUT_PATH = ROOT / "temp" / "animation_timeline.json"

FPS = 25
RMS_WINDOW_SECONDS = 1.0 / FPS

QUESTION_WORDS = (
    "why", "what", "how", "when", "where", "who",
    "क्यों", "क्या", "कैसे", "कब", "कहाँ", "कौन",
)

SHOCK_WORDS = (
    "shocking", "surprise", "surprising", "unbelievable",
    "amazing", "danger", "dangerous", "suddenly",
    "चौंकाने", "हैरान", "अचानक", "खतरनाक", "अविश्वसनीय",
)

EXPLAIN_WORDS = (
    "because", "therefore", "explain", "means", "reason",
    "समझिए", "क्योंकि", "इसलिए", "मतलब", "कारण",
)

AGREEMENT_WORDS = (
    "yes", "exactly", "correct", "right", "agree",
    "बिल्कुल", "सही", "हाँ", "जी हाँ",
)


def log(message: str) -> None:
    print(message, flush=True)


def contains_any(text: str, words: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(word.casefold() in lowered for word in words)


def classify_line(text: str) -> dict:
    """Classify explicit tags, punctuation and common Hindi/English cues."""
    lowered = text.casefold()

    tags = set(
        re.findall(r"\[(happy|serious|question|explain|shock|excited)\]", lowered)
    )

    if "question" in tags or "?" in text or contains_any(text, QUESTION_WORDS):
        intent = "question"
        emotion = "curious"
        listener_reaction = "thinking"
    elif (
        "shock" in tags
        or "excited" in tags
        or "!" in text
        or contains_any(text, SHOCK_WORDS)
    ):
        intent = "emphasis"
        emotion = "surprised"
        listener_reaction = "surprised"
    elif "explain" in tags or contains_any(text, EXPLAIN_WORDS):
        intent = "explanation"
        emotion = "serious" if "serious" in tags else "neutral"
        listener_reaction = "engaged"
    elif contains_any(text, AGREEMENT_WORDS):
        intent = "agreement"
        emotion = "positive"
        listener_reaction = "nod"
    elif "happy" in tags:
        intent = "statement"
        emotion = "happy"
        listener_reaction = "engaged"
    elif "serious" in tags:
        intent = "statement"
        emotion = "serious"
        listener_reaction = "engaged"
    else:
        intent = "statement"
        emotion = "neutral"
        listener_reaction = "engaged"

    return {
        "intent": intent,
        "emotion": emotion,
        "listener_reaction": listener_reaction,
        "explicit_tags": sorted(tags),
    }


def rms_envelope(
    audio_path: Path,
    duration: float,
) -> list[float]:
    """Return one normalized RMS value per output video frame."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio WAV missing: {audio_path}")

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )

    if audio.size == 0 or sample_rate <= 0:
        raise RuntimeError(f"Invalid WAV audio: {audio_path}")

    mono = np.mean(audio, axis=1)

    frame_count = max(1, int(np.ceil(duration * FPS)))
    samples_per_frame = max(
        1, int(round(sample_rate / FPS))
    )

    envelope = []

    for frame_index in range(frame_count):
        start = frame_index * samples_per_frame
        end = min(len(mono), start + samples_per_frame)

        if start >= len(mono):
            value = 0.0
        else:
            chunk = mono[start:end]
            value = float(np.sqrt(np.mean(np.square(chunk))))

        envelope.append(value)

    values = np.asarray(envelope, dtype=np.float32)

    # Normalize per utterance without amplifying digital silence.
    reference = float(np.percentile(values, 95)) if values.size else 0.0

    if reference > 1e-6:
        values = np.clip(values / reference, 0.0, 1.5)
    else:
        values[:] = 0.0

    # Light smoothing prevents jitter between adjacent frames.
    if len(values) >= 3:
        values = np.convolve(
            values,
            np.array([0.2, 0.6, 0.2], dtype=np.float32),
            mode="same",
        )

    return [round(float(value), 4) for value in values]


def main() -> None:
    if not TIMELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing timeline: {TIMELINE_PATH}. Run Step 1 first."
        )

    timeline = json.loads(
        TIMELINE_PATH.read_text(encoding="utf-8")
    )

    segments = timeline.get("segments", [])

    if not segments:
        raise ValueError("Timeline has no segments.")

    speech_segments = [
        segment for segment in segments
        if segment.get("type") == "speech"
    ]

    if not speech_segments:
        raise ValueError("Timeline has no speech segments.")

    for position, segment in enumerate(segments):
        if segment.get("type") == "pause":
            next_speech = next(
                (
                    item for item in segments[position + 1:]
                    if item.get("type") == "speech"
                ),
                None,
            )

            previous_speech = next(
                (
                    item for item in reversed(segments[:position])
                    if item.get("type") == "speech"
                ),
                None,
            )

            segment["animation"] = {
                "kind": "transition",
                "duration": float(segment.get("duration", 0.45)),
                "previous_speaker_slot": (
                    previous_speech.get("speaker_slot")
                    if previous_speech else None
                ),
                "next_speaker_slot": (
                    next_speech.get("speaker_slot")
                    if next_speech else None
                ),
                "reaction_beat": True,
                "camera_transition": True,
            }
            continue

        if segment.get("type") != "speech":
            continue

        text = str(segment.get("text", ""))
        audio_path = ROOT / segment.get("audio_wav", "")

        duration = float(segment.get("duration", 0.0))
        slot = int(segment.get("speaker_slot", -1))

        if slot not in (0, 1):
            raise ValueError(
                f"Invalid speaker slot in segment {segment.get('index')}"
            )

        cues = classify_line(text)
        energy = rms_envelope(audio_path, duration)

        segment["animation"] = {
            "kind": "speech",
            "speaker_slot": slot,
            "listener_slot": 1 - slot,
            "intent": cues["intent"],
            "emotion": cues["emotion"],
            "listener_reaction": cues["listener_reaction"],
            "explicit_tags": cues["explicit_tags"],
            "fps": FPS,
            "rms": energy,
            "gesture_intensity": round(
                min(1.0, max(0.15, float(np.mean(energy)) * 1.8)),
                3,
            ),
            "breathing_enabled": True,
            "blinking_enabled": True,
        }

        log(
            f"[cue] segment={segment.get('index')} "
            f"speaker={slot} intent={cues['intent']} "
            f"emotion={cues['emotion']} "
            f"listener={cues['listener_reaction']} "
            f"rms_frames={len(energy)}"
        )

    result = {
        "fps": FPS,
        "width": timeline.get("width"),
        "height": timeline.get("height"),
        "speakers": timeline.get("speakers", []),
        "total_duration": timeline.get("total_duration"),
        "segments": segments,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log(f"[done] Animation timeline created: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
