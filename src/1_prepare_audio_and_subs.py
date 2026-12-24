
#!/usr/bin/env python3
"""Prepare a two-speaker podcast timeline from one labelled PDF."""

from __future__ import annotations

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
PDF_PATH = INPUT_DIR / "rohan_tarun_podcast.pdf"

FPS = 25
WIDTH = 2048
HEIGHT = 1156
PAUSE_SECONDS = 0.45

# Voice selection is based on speaker order, not hardcoded speaker names.
VOICE_CONFIG = (
    {"voice": "hm_omega", "speed": 1.08},
    {"voice": "hm_psi", "speed": 0.93},
)

PIPELINE = None
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def log(message: str) -> None:
    print(message, flush=True)


def extract_pdf_text(path: Path) -> str:
    """
    Extract PDF text using multiple fallbacks:
      1. PyMuPDF text extraction
      2. Poppler pdftotext
      3. Poppler pdftoppm + Tesseract CLI OCR
      4. PyMuPDF rasterization + pytesseract OCR

    Detailed errors are retained for diagnosis.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    if path.stat().st_size == 0:
        raise RuntimeError(f"PDF file is empty: {path}")

    errors: list[str] = []

    def record(method: str, detail: str) -> None:
        detail = (detail or "No text returned").strip()
        errors.append(f"{method}: {detail}")
        log(f"[pdf] {method} failed: {detail}")

    # Method 1: PyMuPDF text extraction.
    document = None

    try:
        try:
            import fitz
        except ImportError:
            import pymupdf as fitz

        document = fitz.open(str(path))

        if document.page_count == 0:
            raise RuntimeError("PDF contains zero pages.")

        pages = [
            page.get_text("text") or ""
            for page in document
        ]

        text = "\n".join(pages).strip()

        if text:
            log(
                f"[pdf] Extracted selectable text with PyMuPDF: "
                f"{document.page_count} page(s), {len(text)} characters."
            )
            return text

        record(
            "PyMuPDF text extraction",
            "PDF opened, but its text layer is empty."
        )

    except Exception as exc:
        record(
            "PyMuPDF text extraction",
            f"{type(exc).__name__}: {exc}"
        )

    finally:
        if document is not None:
            try:
                document.close()
            except Exception:
                pass

    # Method 2: Poppler pdftotext.
    try:
        result = subprocess.run(
            [
                "pdftotext",
                "-layout",
                "-enc",
                "UTF-8",
                str(path),
                "-"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )

        if result.returncode == 0 and result.stdout.strip():
            text = result.stdout.strip()

            log(
                f"[pdf] Extracted text with pdftotext: "
                f"{len(text)} characters."
            )

            return text

        detail = result.stderr.strip() or (
            f"pdftotext exited with code {result.returncode} "
            "and returned no text."
        )

        record("Poppler pdftotext", detail)

    except FileNotFoundError:
        record(
            "Poppler pdftotext",
            "'pdftotext' executable not found. "
            "Install poppler-utils."
        )

    except subprocess.TimeoutExpired:
        record(
            "Poppler pdftotext",
            "Timed out after 180 seconds."
        )

    except Exception as exc:
        record(
            "Poppler pdftotext",
            f"{type(exc).__name__}: {exc}"
        )

    # Method 3: Poppler rasterization + Tesseract CLI OCR.
    try:
        import tempfile

        with tempfile.TemporaryDirectory(
            prefix="podcast_pdf_ocr_"
        ) as temp_dir:

            prefix = str(Path(temp_dir) / "page")

            raster = subprocess.run(
                [
                    "pdftoppm",
                    "-r", "300",
                    "-png",
                    str(path),
                    prefix,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                check=False,
            )

            if raster.returncode != 0:
                raise RuntimeError(
                    raster.stderr.strip()
                    or f"pdftoppm exited with code {raster.returncode}."
                )

            page_images = sorted(
                Path(temp_dir).glob("page-*.png")
            )

            if not page_images:
                raise RuntimeError(
                    "pdftoppm did not generate any page images."
                )

            ocr_pages: list[str] = []

            for page_number, image_path in enumerate(
                page_images, start=1
            ):

                ocr = subprocess.run(
                    [
                        "tesseract",
                        str(image_path),
                        "stdout",
                        "-l", "hin+eng",
                        "--psm", "6",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180,
                    check=False,
                )

                if ocr.returncode != 0:
                    raise RuntimeError(
                        f"Tesseract failed on page {page_number}: "
                        f"{ocr.stderr.strip() or f'exit code {ocr.returncode}'}"
                    )

                ocr_pages.append(ocr.stdout or "")

            text = "\n".join(ocr_pages).strip()

            if text:
                log(
                    f"[pdf] OCR extracted {len(text)} characters "
                    f"from {len(page_images)} page(s) "
                    "using Tesseract hin+eng."
                )

                return text

            raise RuntimeError(
                "Tesseract completed, but OCR returned no text."
            )

    except FileNotFoundError as exc:
        missing = str(exc)

        if "pdftoppm" in missing:
            record(
                "Poppler PDF rasterization",
                "'pdftoppm' executable not found. "
                "Install poppler-utils."
            )

        elif "tesseract" in missing.lower():
            record(
                "Tesseract CLI OCR",
                "'tesseract' executable not found."
            )

        else:
            record(
                "Poppler/Tesseract OCR",
                f"Executable not found: {missing}"
            )

    except subprocess.TimeoutExpired as exc:
        record(
            "Poppler/Tesseract OCR",
            f"Timed out: {exc}"
        )

    except Exception as exc:
        record(
            "Poppler/Tesseract OCR",
            f"{type(exc).__name__}: {exc}"
        )

    # Method 4: PyMuPDF rasterization + pytesseract OCR.
    try:
        import io
        import pytesseract
        from PIL import Image

        try:
            import fitz
        except ImportError:
            import pymupdf as fitz

        ocr_pages = []

        with fitz.open(str(path)) as pdf:

            for page in pdf:
                pixmap = page.get_pixmap(
                    dpi=300,
                    alpha=False
                )

                image = Image.open(
                    io.BytesIO(pixmap.tobytes("png"))
                ).convert("RGB")

                page_text = pytesseract.image_to_string(
                    image,
                    lang="hin+eng",
                    config="--psm 6"
                )

                ocr_pages.append(page_text or "")

        text = "\n".join(ocr_pages).strip()

        if text:
            log(
                f"[pdf] OCR extracted {len(text)} characters "
                "using pytesseract."
            )

            return text

        record(
            "PyMuPDF/pytesseract OCR",
            "OCR completed, but returned no text."
        )

    except Exception as exc:
        record(
            "PyMuPDF/pytesseract OCR",
            f"{type(exc).__name__}: {exc}"
        )

    details = "\n".join(
        f"  - {item}" for item in errors
    )

    raise RuntimeError(
        "PDF text extraction failed after all available methods.\n"
        f"PDF: {path}\n"
        f"Size: {path.stat().st_size} bytes\n"
        "Extraction diagnostics:\n"
        f"{details}"
    )


def parse_dialogue(
    text: str
) -> tuple[list[str], list[dict[str, str]]]:

    """
    Read speaker-labelled dialogue:
        Speaker A: First dialogue.
        Speaker B: Reply.
        Speaker A: Next dialogue.

    Wrapped lines without a new speaker label continue the current turn.
    """

    label_pattern = re.compile(
        r"^\s*([^:\n]{1,70}?)\s*:\s*(.*?)\s*$"
    )

    speakers: list[str] = []
    turns: list[dict[str, str]] = []

    current_speaker = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines, current_speaker

        body = " ".join(
            " ".join(current_lines).split()
        ).strip()

        if current_speaker and body:
            turns.append({
                "speaker": current_speaker,
                "text": body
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

            if not re.search(
                r"[A-Za-z\u0900-\u097F]",
                possible_name
            ):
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
            f"Exactly two labelled speakers are required; "
            f"found {len(speakers)}: {speakers}. "
            "Format each turn as 'Speaker Name: dialogue'."
        )

    if not turns:
        raise ValueError(
            "No speaker dialogue was found in the PDF."
        )

    if any(
        turn["speaker"] not in speakers
        for turn in turns
    ):
        raise ValueError(
            "Unexpected speaker label found."
        )

    return speakers, turns


def normalize(value: str) -> str:
    value = unicodedata.normalize(
        "NFKC", value
    ).lower()

    value = re.sub(
        r"[\W_]+",
        " ",
        value,
        flags=re.UNICODE
    )

    return " ".join(value.split())


def discover_assets() -> list[dict[str, str]]:

    if not ASSET_DIR.exists():
        log(
            "[assets] input/assets directory not found; "
            "continuing without overlays."
        )

        return []

    assets = []

    for path in sorted(ASSET_DIR.iterdir()):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):

            stem = normalize(path.stem)

            if stem:
                assets.append({
                    "name": path.name,
                    "path": str(
                        path.relative_to(ROOT)
                    ).replace("\\", "/"),
                    "key": stem,
                })

    log(
        f"[assets] Found {len(assets)} image asset(s)."
    )

    return assets


def match_assets(
    dialogue: str,
    assets: list[dict[str, str]]
) -> list[dict[str, str]]:

    """
    Match asset filename concepts against dialogue words and phrases.
    No episode-specific keywords or filenames are hardcoded.
    """

    normalized_text = f" {normalize(dialogue)} "
    words = set(normalized_text.split())

    matches = []

    for asset in assets:

        key = asset["key"]
        key_words = key.split()

        exact_phrase = (
            f" {key} " in normalized_text
        )

        exact_tokens = (
            bool(key_words)
            and all(word in words for word in key_words)
        )

        fuzzy = False

        if not exact_phrase and not exact_tokens:

            for token in key_words:

                if len(token) >= 5:

                    if any(
                        len(word) >= 5
                        and SequenceMatcher(
                            None,
                            token,
                            word
                        ).ratio() >= 0.88
                        for word in words
                    ):

                        fuzzy = True
                        break

        if exact_phrase or exact_tokens or fuzzy:

            matches.append({
                "name": asset["name"],
                "path": asset["path"],
            })

    return matches


def get_pipeline() -> KPipeline:

    global PIPELINE

    if PIPELINE is None:

        log(
            "[kokoro] Loading Hindi TTS model on CPU..."
        )

        try:
            PIPELINE = KPipeline(
                lang_code="h",
                repo_id="hexgrad/Kokoro-82M",
                device="cpu"
            )

        except TypeError:
            PIPELINE = KPipeline(
                lang_code="h",
                repo_id="hexgrad/Kokoro-82M"
            )

    return PIPELINE


def audio_to_numpy(audio: Any) -> np.ndarray:

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    return np.asarray(
        audio,
        dtype=np.float32
    ).reshape(-1)


def run_ffmpeg(
    command: list[str],
    label: str
) -> None:

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode:
        raise RuntimeError(
            f"FFmpeg failed ({label}):\n"
            f"{result.stderr[-5000:]}"
        )


def synthesize(
    text: str,
    voice: str,
    speed: float,
    output_wav: Path,
    output_mp3: Path
) -> None:

    output_wav.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_wav = output_wav.with_name(
        output_wav.stem + ".tmp.wav"
    )

    chunks = []

    for attempt in range(2):

        try:
            temporary_wav.unlink(missing_ok=True)
            output_wav.unlink(missing_ok=True)
            output_mp3.unlink(missing_ok=True)

            for _, _, audio in get_pipeline()(
                text,
                voice=voice,
                speed=speed
            ):

                chunk = audio_to_numpy(audio)

                if chunk.size:
                    chunks.append(chunk)

            if not chunks:
                raise RuntimeError(
                    "TTS returned no audio."
                )

            sf.write(
                str(temporary_wav),
                np.concatenate(chunks),
                24000
            )

            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-i", str(temporary_wav),
                    "-ar", "16000",
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    str(output_wav),
                ],
                "TTS WAV conversion"
            )

            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-i", str(temporary_wav),
                    "-ar", "44100",
                    "-ac", "2",
                    "-c:a", "libmp3lame",
                    "-b:a", "192k",
                    str(output_mp3),
                ],
                "TTS MP3 conversion"
            )

            if (
                output_wav.stat().st_size
                and output_mp3.stat().st_size
            ):

                temporary_wav.unlink(
                    missing_ok=True
                )

                return

            raise RuntimeError(
                "TTS output files are empty."
            )

        except Exception:

            chunks.clear()

            temporary_wav.unlink(
                missing_ok=True
            )

            output_wav.unlink(
                missing_ok=True
            )

            output_mp3.unlink(
                missing_ok=True
            )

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

    duration = float(result.stdout.strip())

    if duration <= 0:
        raise RuntimeError(
            f"Invalid audio duration for {path}"
        )

    return duration


def main() -> None:

    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"Missing input PDF: {PDF_PATH}. "
            "Expected input/rohan_tarun_podcast.pdf"
        )

    # Remove only generated audio/timeline data from previous runs.
    if AUDIO_DIR.exists():

        for old_file in AUDIO_DIR.iterdir():

            if old_file.is_file():
                old_file.unlink()

    AUDIO_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log(
        f"[pdf] Reading {PDF_PATH.name}"
    )

    speakers, turns = parse_dialogue(
        extract_pdf_text(PDF_PATH)
    )

    log(
        f"[speakers] First/left: {speakers[0]}; "
        f"second/right: {speakers[1]}"
    )

    assets = discover_assets()

    speaker_slots = {
        speakers[0]: 0,
        speakers[1]: 1
    }

    segments = []
    cursor = 0.0
    speech_index = 0

    for turn_number, turn in enumerate(
        turns,
        start=1
    ):

        speaker = turn["speaker"]
        slot = speaker_slots[speaker]
        voice = VOICE_CONFIG[slot]

        text = " ".join(
            turn["text"].split()
        )

        if not text:
            continue

        base = f"speech_{speech_index:04d}"

        wav_path = AUDIO_DIR / f"{base}.wav"
        mp3_path = AUDIO_DIR / f"{base}.mp3"

        log(
            f"[tts] {turn_number}/{len(turns)} "
            f"speaker={speaker} "
            f"voice={voice['voice']} "
            f"chars={len(text)}"
        )

        synthesize(
            text,
            voice["voice"],
            voice["speed"],
            wav_path,
            mp3_path
        )

        duration = duration_of(mp3_path)

        segments.append({
            "index": speech_index,
            "type": "speech",
            "turn_number": turn_number,
            "speaker": speaker,
            "speaker_slot": slot,
            "text": text,
            "audio_mp3": str(
                mp3_path.relative_to(ROOT)
            ).replace("\\", "/"),
            "audio_wav": str(
                wav_path.relative_to(ROOT)
            ).replace("\\", "/"),
            "duration": round(duration, 6),
            "start": round(cursor, 6),
            "end": round(cursor + duration, 6),
            "assets": match_assets(text, assets),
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
                "end": round(
                    cursor + PAUSE_SECONDS,
                    6
                ),
                "assets": [],
            })

            cursor += PAUSE_SECONDS
            speech_index += 1

    if not any(
        item["type"] == "speech"
        for item in segments
    ):
        raise RuntimeError(
            "No speech audio was generated."
        )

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
            ensure_ascii=False
        ),
        encoding="utf-8",
    )

    log(
        f"[done] Timeline: {TIMELINE_PATH}"
    )

    log(
        f"[done] Speech turns: {speech_index}"
    )

    log(
        f"[done] Duration: {cursor:.2f}s"
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"[fatal] {exc}",
            file=sys.stderr,
            flush=True
        )

        raise
