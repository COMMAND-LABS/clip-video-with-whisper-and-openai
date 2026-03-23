# Viral Clips Generator

Turn any long-form video into **18 viral short-form clips** ready to post on TikTok, Instagram Reels, and YouTube Shorts.

```
3-hour recording  →  transcript  →  18 × 1080×1920 clips  +  report
```

**Pipeline:** `faster-whisper` (transcription) → `GPT-4o` (viral moment detection) → `FFmpeg` (clip rendering)

---

## Requirements

| Tool | Version | Install |
|------|---------|---------|
| Python | ≥ 3.11 | [python.org](https://python.org) |
| uv | any | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| FFmpeg | ≥ 6 | `brew install ffmpeg` |

---

## Setup

**1. Clone and install dependencies**

```bash
git clone <your-repo>
cd viral-clips-generator
uv sync
```

**2. Add your OpenAI API key**

```bash
cp .env.example .env
# Edit .env and paste your key from https://platform.openai.com/api-keys
```

**3. Drop your video in the `media/` folder**

```bash
mkdir -p media
# Copy your .mp4 here — the script expects:
# media/BUSINESS IDEAS AI MASTERCLASS.mp4
```

---

## Usage

```bash
uv run python generate_viral_clips.py
```

That's it. The script runs the full pipeline automatically and prints progress as it goes.

**Every step is resumable** — if interrupted, just re-run the same command and it skips any work already done.

---

## What happens

```
Step 1  Extract audio        →  audio_extract.wav     (~2 min)
Step 2  Transcribe (Whisper) →  transcript.json        (~30-45 min for 3hr video)
Step 3  Detect viral moments →  viral_clips_data.json  (~2 min, 4 GPT-4o calls)
Step 4  Render clips         →  clips/*.mp4            (~10 min for 18 clips)
```

**Transcription** uses `faster-whisper large-v2` with INT8 quantization — ~2× real-time on Apple Silicon CPU, no GPU required.

**Viral moment detection** splits the transcript into four equal time blocks and calls GPT-4o once per block, guaranteeing clips are spread across the **full duration** of the video.

**Clip rendering** via FFmpeg applies per-clip:
- Center 9:16 portrait crop (no black bars)
- 1080 × 1920 output scaled with Lanczos
- Color grade: +6% contrast, +20% saturation, vignette
- Burned-in subtitles: Arial Bold 28pt, white text, dark box
- Audio normalized to −14 LUFS (TikTok/Reels/Shorts broadcast standard)
- H.264 CRF 18, AAC 192 kbps, `+faststart` for instant streaming

---

## Output

```
clips/
├── clip_01_The_85K_Business_Breakdown.mp4     (+ .srt)
├── clip_02_AI_Funding_Giants_Revealed.mp4     (+ .srt)
├── ...
└── clip_18_The_5_Ad_Test_for_Business.mp4     (+ .srt)

VIRAL_CLIPS_REPORT.md   ← timestamps, captions, thumbnail concepts for all 18 clips
viral_clips_data.json   ← full GPT-4o analysis (viral scores, hooks, platform recs)
transcript.txt          ← human-readable timestamped transcript
```

**`VIRAL_CLIPS_REPORT.md`** includes for every clip:
- Exact timestamps (`HH:MM:SS → HH:MM:SS`)
- Viral score (1–10)
- Hook line (the scroll-stopping opener)
- Ready-to-paste social media caption with hashtags
- Thumbnail concept description
- Platform recommendation (TikTok / Reels / Shorts / All)
- Full FFmpeg production settings applied

---

## Configuration

All settings are at the top of `generate_viral_clips.py`:

```python
TARGET_CLIPS  = 18          # number of clips to generate
MIN_CLIP_SEC  = 45          # minimum clip length in seconds
MAX_CLIP_SEC  = 90          # maximum clip length in seconds
WHISPER_MODEL = "large-v2"  # or "medium" for ~2× faster, slightly less accurate
OPENAI_MODEL  = "gpt-4o"    # or "gpt-4o-mini" to reduce API cost
```

To use a different video, update `INPUT_VIDEO` at the top of the script.

---

## Regenerating clips without re-transcribing

Delete only the outputs you want to regenerate:

```bash
# Re-run viral analysis + re-render all clips (keep transcript):
rm viral_clips_data.json && rm -rf clips/
uv run python generate_viral_clips.py

# Re-render a single clip (e.g. clip 07) without re-analysing:
rm clips/clip_07_*
uv run python generate_viral_clips.py
```

---

## Tech stack

| Component | Library | Why |
|-----------|---------|-----|
| Transcription | [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) | CTranslate2 INT8 — 4–8× faster than openai-whisper on CPU |
| Viral analysis | [`openai`](https://github.com/openai/openai-python) | GPT-4o with per-hour chunking for full-video coverage |
| Video rendering | `ffmpeg` (subprocess) | Industry-standard, frame-accurate, full filter pipeline |
| Env management | [`python-dotenv`](https://github.com/theskumar/python-dotenv) | Keeps API keys out of source code |
