#!/usr/bin/env python3
"""Prepare a two-speaker podcast timeline with reusable TTS audio cache."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
ASSET_DIR = INPUT_DIR / "assets"
TEMP_DIR = ROOT / "temp"
AUDIO_DIR = TEMP_DIR / "audio"
TIMELINE_PATH = TEMP_DIR / "timeline.json"
TEXT_PATH = INPUT_DIR / "rohan_tarun_podcast.txt"
AUDIO_CACHE_MANIFEST = AUDIO_DIR / "cache_manifest.json"

FPS = 25
WIDTH = 2048
HEIGHT = 1156
PAUSE_SECONDS = 0.45

VOICE_CONFIG = (
    {"voice": "hm_omega", "speed": 1.08},
    {"voice": "hm_psi", "speed": 0.93},
)

TTS_CACHE_VERSION = "kokoro-tts-cache-v2"

PIPELINE = None
ASR_MODEL = None
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def log(message: str) -> None:
    print(message, flush=True)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_audio_manifest() -> dict[str, Any]:
    if not AUDIO_CACHE_MANIFEST.is_file():
        return {"version": TTS_CACHE_VERSION, "entries": {}}

    try:
        data = json.loads(
            AUDIO_CACHE_MANIFEST.read_text(encoding="utf-8")
        )
        if data.get("version") != TTS_CACHE_VERSION:
            return {"version": TTS_CACHE_VERSION, "entries": {}}
        if not isinstance(data.get("entries"), dict):
            return {"version": TTS_CACHE_VERSION, "entries": {}}
        return data
    except (OSError, json.JSONDecodeError):
        log("[cache] TTS cache manifest invalid; rebuilding it.")
        return {"version": TTS_CACHE_VERSION, "entries": {}}


def save_audio_manifest(manifest: dict[str, Any]) -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    temporary = AUDIO_CACHE_MANIFEST.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(AUDIO_CACHE_MANIFEST)


def get_asr_model():
    """Load a multilingual CPU speech recognizer for audio-driven sticker selection."""
    global ASR_MODEL

    if ASR_MODEL is not None:
        return ASR_MODEL

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log("[stickers] Installing Faster-Whisper for audio transcription...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "--disable-pip-version-check", "faster-whisper==1.1.1",
        ])
        from faster_whisper import WhisperModel

    model_dir = TEMP_DIR / "whisper_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    log("[stickers] Loading multilingual Whisper base model on CPU...")
    ASR_MODEL = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8",
        download_root=str(model_dir),
    )
    return ASR_MODEL


def transcribe_audio_for_stickers(audio_path: Path) -> str:
    """Understand generated speech audio; translate Hindi/Hinglish to English."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Sticker-analysis audio missing: {audio_path}")

    model = get_asr_model()
    segments, info = model.transcribe(
        str(audio_path),
        task="translate",
        beam_size=3,
        vad_filter=True,
    )

    transcript = " ".join(
        segment.text.strip()
        for segment in segments
        if segment.text and segment.text.strip()
    ).strip()

    if not transcript:
        log(f"[stickers] No speech recognized in {audio_path.name}; skipping assets.")
        return ""

    log(
        f"[stickers] Audio understood "
        f"(language={info.language}, probability={info.language_probability:.2f}): "
        f"{transcript[:300]}"
    )
    return transcript


def read_dialogue_text(path: Path) -> str:
    """Read original dialogue directly as UTF-8 without OCR or rewriting."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dialogue text file: {path}. "
            "Expected input/rohan_tarun_podcast.txt"
        )

    if path.stat().st_size == 0:
        raise RuntimeError(f"Dialogue text file is empty: {path}")

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"Dialogue file is not valid UTF-8: {path}. "
            "Save the original Hindi dialogue as UTF-8."
        ) from exc

    if not text.strip():
        raise RuntimeError(f"Dialogue text file contains no readable text: {path}")

    log(f"[input] Loaded UTF-8 dialogue: {len(text)} characters.")
    return text


def parse_dialogue(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """Read speaker-labelled dialogue and preserve turn order."""
    label_pattern = re.compile(
        r"^\s*(?:\d+\s*[.)]\s*)?([^:\n]{1,70}?)\s*:\s*(.*?)\s*$"
    )

    speakers: list[str] = []
    turns: list[dict[str, str]] = []
    current_speaker = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        body = " ".join(" ".join(current_lines).split()).strip()

        if current_speaker and body:
            turns.append({
                "speaker": current_speaker,
                "text": body,
            })

        current_lines = []

    for raw_line in text.replace("\r", "\n").splitlines():
        line = raw_line.strip()

        if not line:
            continue

        match = label_pattern.match(line)

        if match:
            possible_name, body = match.groups()
            possible_name = possible_name.strip()

            if not re.search(r"[A-Za-z\u0900-\u097F]", possible_name):
                continue

            flush()

            if possible_name not in speakers:
                speakers.append(possible_name)

            current_speaker = possible_name

            if body.strip():
                current_lines.append(body.strip())

        elif current_speaker:
            current_lines.append(line)

    flush()

    if len(speakers) != 2:
        raise ValueError(
            f"Exactly two labelled speakers are required; found {len(speakers)}: "
            f"{speakers}. Format each turn as 'Speaker Name: dialogue'."
        )

    if not turns:
        raise ValueError("No speaker dialogue was found in the text file.")

    if any(turn["speaker"] not in speakers for turn in turns):
        raise ValueError("Unexpected speaker label found.")

    return speakers, turns


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).lower()
    value = re.sub(r"[\W_]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def discover_assets() -> list[dict[str, str]]:
    if not ASSET_DIR.exists():
        log("[assets] input/assets directory not found; continuing without overlays.")
        return []

    assets = []

    for path in sorted(ASSET_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            stem = normalize(path.stem)

            if stem:
                assets.append({
                    "name": path.name,
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "key": stem,
                })

    log(f"[assets] Found {len(assets)} image asset(s).")
    return assets


def match_assets(
    audio_path: Path,
    assets: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Select stickers from meaning recognized in generated speech audio."""
    if not assets:
        return []

    audio_transcript = transcribe_audio_for_stickers(audio_path)
    if not audio_transcript:
        return []

    normalized_text = f" {normalize(audio_transcript)} "
    words = set(normalized_text.split())
    matches = []

    for asset in assets:
        key = asset["key"]
        key_words = key.split()

        exact_phrase = f" {key} " in normalized_text
        exact_tokens = bool(key_words) and all(
            word in words for word in key_words
        )

        fuzzy = False
        if key_words and not exact_phrase and not exact_tokens:
            fuzzy = all(
                token in words
                or (
                    len(token) >= 4
                    and any(
                        len(word) >= 4
                        and SequenceMatcher(None, token, word).ratio() >= 0.86
                        for word in words
                    )
                )
                for token in key_words
            )

        if exact_phrase or exact_tokens or fuzzy:
            matches.append({
                "name": asset["name"],
                "path": asset["path"],
            })

    log(
        f"[stickers] Audio-based asset matches: "
        f"{len(matches)}/{len(assets)}"
    )
    return matches


def get_pipeline() -> KPipeline:
    global PIPELINE

    if PIPELINE is None:
        log("[kokoro] Loading Hindi TTS model on CPU...")

        try:
            PIPELINE = KPipeline(
                lang_code="h",
                repo_id="hexgrad/Kokoro-82M",
                device="cpu",
            )
        except TypeError:
            PIPELINE = KPipeline(
                lang_code="h",
                repo_id="hexgrad/Kokoro-82M",
            )

    return PIPELINE


def audio_to_numpy(audio: Any) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    return np.asarray(audio, dtype=np.float32).reshape(-1)


def run_ffmpeg(command: list[str], label: str) -> None:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"FFmpeg failed ({label}):\n{result.stderr[-5000:]}"
        )


def synthesize(
    text: str,
    voice: str,
    speed: float,
    output_wav: Path,
    output_mp3: Path,
) -> None:
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    temporary_wav = output_wav.with_name(
        output_wav.stem + ".tmp.wav"
    )

    chunks = []

    for attempt in range(2):
        try:
            temporary_wav.unlink(missing_ok=True)
            output_wav.unlink(missing_ok=True)
            output_mp3.unlink(missing_ok=True)
            chunks.clear()

            for _, _, audio in get_pipeline()(
                text,
                voice=voice,
                speed=speed,
            ):
                chunk = audio_to_numpy(audio)

                if chunk.size:
                    chunks.append(chunk)

            if not chunks:
                raise RuntimeError("TTS returned no audio.")

            sf.write(
                str(temporary_wav),
                np.concatenate(chunks),
                24000,
            )

            run_ffmpeg([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(temporary_wav),
                "-ar", "16000", "-ac", "1",
                "-c:a", "pcm_s16le",
                str(output_wav),
            ], "TTS WAV conversion")

            run_ffmpeg([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(temporary_wav),
                "-ar", "44100", "-ac", "2",
                "-c:a", "libmp3lame", "-b:a", "192k",
                str(output_mp3),
            ], "TTS MP3 conversion")

            if output_wav.stat().st_size and output_mp3.stat().st_size:
                temporary_wav.unlink(missing_ok=True)
                return

            raise RuntimeError("TTS output files are empty.")

        except Exception:
            chunks.clear()
            temporary_wav.unlink(missing_ok=True)
            output_wav.unlink(missing_ok=True)
            output_mp3.unlink(missing_ok=True)

            if attempt:
                raise

            time.sleep(2)


def duration_of(path: Path) -> float:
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

    if result.returncode:
        raise RuntimeError(
            f"ffprobe failed for {path}: {result.stderr}"
        )

    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Invalid audio duration for {path}") from exc

    if duration <= 0:
        raise RuntimeError(f"Invalid audio duration for {path}")

    return duration


def tts_signature(
    text: str,
    voice: str,
    speed: float,
) -> str:
    payload = {
        "version": TTS_CACHE_VERSION,
        "text": text,
        "voice": voice,
        "speed": speed,
        "sample_rate_wav": 16000,
        "sample_rate_mp3": 44100,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )
    return sha256_text(encoded)


def cached_audio_is_valid(
    entry: dict[str, Any] | None,
    signature: str,
    wav_path: Path,
    mp3_path: Path,
) -> bool:
    if not entry or entry.get("signature") != signature:
        return False

    if not wav_path.is_file() or not mp3_path.is_file():
        return False

    if wav_path.stat().st_size == 0 or mp3_path.stat().st_size == 0:
        return False

    try:
        wav_duration = duration_of(wav_path)
        mp3_duration = duration_of(mp3_path)
        if wav_duration <= 0 or mp3_duration <= 0:
            return False

        # WAV and MP3 should represent the same speech, within encoder tolerance.
        if abs(wav_duration - mp3_duration) > 0.35:
            return False

        return (
            entry.get("wav_sha256") == file_sha256(wav_path)
            and entry.get("mp3_sha256") == file_sha256(mp3_path)
        )
    except Exception as exc:
        log(f"[cache] Cached audio validation failed: {exc}")
        return False


def main() -> None:
    if not TEXT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing dialogue text file: {TEXT_PATH}. "
            "Expected input/rohan_tarun_podcast.txt"
        )

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    log(f"[input] Reading {TEXT_PATH.name}")

    speakers, turns = parse_dialogue(
        read_dialogue_text(TEXT_PATH)
    )

    log(
        f"[speakers] First/left: {speakers[0]}; "
        f"second/right: {speakers[1]}"
    )

    assets = discover_assets()

    speaker_slots = {
        speakers[0]: 0,
        speakers[1]: 1,
    }

    manifest = load_audio_manifest()
    old_entries = manifest.get("entries", {})
    new_entries: dict[str, Any] = {}

    segments = []
    cursor = 0.0
    speech_index = 0

    for turn_number, turn in enumerate(turns, start=1):
        speaker = turn["speaker"]
        slot = speaker_slots[speaker]
        voice = VOICE_CONFIG[slot]
        dialogue_text = " ".join(turn["text"].split())

        if not dialogue_text:
            continue

        base = f"speech_{speech_index:04d}"
        wav_path = AUDIO_DIR / f"{base}.wav"
        mp3_path = AUDIO_DIR / f"{base}.mp3"

        signature = tts_signature(
            dialogue_text,
            voice["voice"],
            voice["speed"],
        )

        cache_key = str(speech_index)
        old_entry = old_entries.get(cache_key)

        log(
            f"[tts] {turn_number}/{len(turns)} "
            f"speaker={speaker} voice={voice['voice']} "
            f"chars={len(dialogue_text)}"
        )

        if cached_audio_is_valid(
            old_entry,
            signature,
            wav_path,
            mp3_path,
        ):
            log(
                f"[cache] Reusing TTS audio for turn {turn_number}: "
                f"{wav_path.name}"
            )
        else:
            log(
                f"[cache] Cache miss for turn {turn_number}; "
                "generating fresh TTS."
            )

            synthesize(
                dialogue_text,
                voice["voice"],
                voice["speed"],
                wav_path,
                mp3_path,
            )

        duration = duration_of(mp3_path)

        new_entries[cache_key] = {
            "signature": signature,
            "wav_sha256": file_sha256(wav_path),
            "mp3_sha256": file_sha256(mp3_path),
            "wav": wav_path.name,
            "mp3": mp3_path.name,
        }

        segments.append({
            "index": speech_index,
            "type": "speech",
            "turn_number": turn_number,
            "speaker": speaker,
            "speaker_slot": slot,
            "text": dialogue_text,
            "audio_mp3": str(
                mp3_path.relative_to(ROOT)
            ).replace("\\", "/"),
            "audio_wav": str(
                wav_path.relative_to(ROOT)
            ).replace("\\", "/"),
            "duration": round(duration, 6),
            "start": round(cursor, 6),
            "end": round(cursor + duration, 6),
            "assets": match_assets(mp3_path, assets),
        })

        cursor += duration
        speech_index += 1

        if turn_number < len(turns):
            segments.append({
                "index": speech_index,
                "type": "pause",
                "speaker": None,
                "speaker_slot": None,
                "duration": PAUSE_SECONDS,
                "start": round(cursor, 6),
                "end": round(cursor + PAUSE_SECONDS, 6),
                "assets": [],
            })

            cursor += PAUSE_SECONDS
            speech_index += 1

    if not any(item["type"] == "speech" for item in segments):
        raise RuntimeError("No speech audio was generated.")

    # Drop obsolete manifest entries so removed turns cannot be reused by mistake.
    save_audio_manifest({
        "version": TTS_CACHE_VERSION,
        "entries": new_entries,
    })

    timeline = {
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "speakers": speakers,
        "speaker_positions": {
            speakers[0]: "left",
            speakers[1]: "right",
        },
        "pause_duration": PAUSE_SECONDS,
        "total_duration": round(cursor, 6),
        "segments": segments,
        "assets_directory": "input/assets",
        "captions_enabled": False,
    }

    TIMELINE_PATH.write_text(
        json.dumps(
            timeline,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log(f"[done] Timeline: {TIMELINE_PATH}")
    log(f"[done] Speech turns: {speech_index}")
    log(f"[done] Duration: {cursor:.2f}s")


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
