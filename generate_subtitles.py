#!/usr/bin/env python3

import sys
from pathlib import Path

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv",
    ".m4v", ".mpg", ".mpeg", ".ts", ".3gp",
    # audio formats work too since whisper only needs audio
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac",
}

MODEL_NAME = "small"

# Language list
LANGUAGES = [
    ("Auto-detect", None),
    ("English", "en"),
    ("Polish", "pl"),
    ("Spanish", "es"),
    ("French", "fr"),
    ("German", "de"),
    ("Italian", "it"),
    ("Portuguese", "pt"),
    ("Russian", "ru"),
    ("Ukrainian", "uk"),
    ("Japanese", "ja"),
    ("Korean", "ko"),
    ("Chinese", "zh"),
]


def prompt_path() -> Path:
    while True:
        raw = input("Enter the path to a video file or a folder containing video files: ").strip().strip('"')
        path = Path(raw).expanduser()
        if path.exists():
            return path
        print(f"  '{path}' does not exist. Please try again.\n")


def prompt_language():
    print("\nLanguage of the audio:")
    for i, (name, _) in enumerate(LANGUAGES, 1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"Choose a number [default: 1 - Auto-detect]: ").strip()
        if not choice:
            return LANGUAGES[0][1]
        if choice.isdigit() and 1 <= int(choice) <= len(LANGUAGES):
            return LANGUAGES[int(choice) - 1][1]
        print("  Not a valid option, try again.")


def collect_video_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            print(f"Warning: '{path.name}' does not have a recognized video/audio extension; attempting anyway.")
        return [path]
    elif path.is_dir():
        return sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
    return []


def check_ffmpeg():
    import shutil
    if shutil.which("ffmpeg") is None:
        print("\nERROR: ffmpeg was not found on your PATH.")
        print("faster-whisper requires ffmpeg to read audio/video files.")
        print("Install it and re-run this script:")
        print("  Windows: https://ffmpeg.org/download.html  (or `choco install ffmpeg`)")
        print("  macOS:   brew install ffmpeg")
        print("  Linux:   sudo apt install ffmpeg")
        sys.exit(1)


def detect_device_and_compute_type():
    """Use GPU if a usable CUDA device is available, otherwise fall back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
    except ImportError:
        pass
    return "cpu", "int8"


def format_timestamp_srt(seconds: float) -> str:
    ms = round(seconds * 1000)
    hh, ms = divmod(ms, 3_600_000)
    mm, ms = divmod(ms, 60_000)
    ss, ms = divmod(ms, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def write_srt(segments, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{format_timestamp_srt(seg.start)} --> {format_timestamp_srt(seg.end)}\n")
            f.write(f"{seg.text.strip()}\n\n")


def main():
    print("=== subgen ===\n")

    check_ffmpeg()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("ERROR: the 'faster-whisper' package is not installed.")
        print("Install it with:\n    pip install faster-whisper")
        sys.exit(1)

    target = prompt_path()
    language = prompt_language()

    files = collect_video_files(target)
    if not files:
        print(f"\nNo video/audio files found at '{target}'.")
        sys.exit(1)

    print(f"\nFound {len(files)} file(s) to process:")
    for f in files:
        print(f"  - {f}")

    device, compute_type = detect_device_and_compute_type()
    print(f"\nUsing device: {device} (compute type: {compute_type})")
    print(f"Loading model '{MODEL_NAME}'...")
    print("(first run will download the model, which may take a while)")
    model = WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)

    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Transcribing: {file_path.name}")
        try:
            segments_iter, info = model.transcribe(str(file_path), language=language)
            print(f"  Detected language: {info.language} (probability {info.language_probability:.2f})")
            segments = list(segments_iter)  # materialize the generator
        except Exception as e:
            print(f"  Failed to transcribe '{file_path.name}': {e}")
            continue

        if not segments:
            print("  No speech detected, skipping.")
            continue

        out_path = file_path.with_suffix(".srt")
        write_srt(segments, out_path)
        print(f"  Saved: {out_path}")

    print("\nDone! Subtitles generated for all files (see any errors above).")


if __name__ == "__main__":
    main()
