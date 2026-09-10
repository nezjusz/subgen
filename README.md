# subgen

Generate `.srt` subtitles from video/audio files using OpenAI Whisper.

## Install

```bash
git clone https://github.com/nezjusz/subgen.git
cd subgen
pip install -r requirements.txt
```

Requires `ffmpeg`:
- **Windows**: `choco install ffmpeg` or [ffmpeg.org](https://ffmpeg.org/download.html)
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt install ffmpeg`

## Usage

```bash
python generate_subtitles.py
```

You'll be asked for:
1. A video/audio file or folder path
2. Language (or auto-detect)

That's it. Subtitles are saved as `.srt` files next to your media.

## Features

- Batch process entire folders
- Fast transcription via `faster-whisper` (4x faster than standard Whisper)
- Auto GPU detection (CUDA if available)
- Language detection or manual selection

## Supported Formats

**Video**: mp4, mkv, mov, avi, webm, flv, wmv, m4v, mpg, mpeg, ts, 3gp  
**Audio**: mp3, wav, m4a, flac, ogg, aac

## Performance

- First run downloads the model (~400 MB)
- GPU: ~2–3 min/hr of audio
- CPU: ~10–15 min/hr of audio

## License

MIT — see [LICENSE](LICENSE)
