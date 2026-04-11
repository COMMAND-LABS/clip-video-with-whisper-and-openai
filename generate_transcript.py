#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        BUSINESS IDEAS AI MASTERCLASS — Viral Clips Generator                ║
║  Pipeline: Audio Extract → Whisper Transcript → Claude Analysis → FFmpeg    ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage:
    python3 generate_viral_clips.py

Each step is skipped automatically if its output already exists,
so you can re-run safely at any point to resume from where you left off.
"""

import os
import sys
import json
import subprocess
import time
import re
import shutil
from pathlib import Path

import openai
from dotenv import load_dotenv
from faster_whisper import WhisperModel

load_dotenv(Path(__file__).parent / ".env")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).parent
MEDIA_DIR     = BASE_DIR / "media"
INPUT_VIDEO   = MEDIA_DIR / "BUSINESS IDEAS AI MASTERCLASS.mp4"
AUDIO_FILE    = BASE_DIR / "audio_extract.wav"
TRANSCRIPT_JSON = BASE_DIR / "transcript.json"
TRANSCRIPT_TXT  = BASE_DIR / "transcript.txt"
CLIPS_DATA_JSON = BASE_DIR / "viral_clips_data.json"
REPORT_FILE   = BASE_DIR / "VIRAL_CLIPS_REPORT.md"
OUTPUT_DIR    = BASE_DIR / "clips"

# Video specs
SRC_W, SRC_H  = 1920, 1080
CROP_W        = int(SRC_H * 9 / 16)      # 607 — portrait crop from landscape
CROP_X        = (SRC_W - CROP_W) // 2    # 656 — center horizontally
OUT_W, OUT_H  = 1080, 1920               # Final vertical resolution

# Clip targets
TARGET_CLIPS  = 18
MIN_CLIP_SEC  = 45
MAX_CLIP_SEC  = 90

# faster-whisper: large-v2 INT8 on CPU — ~4-8x faster than openai-whisper on Apple Silicon
WHISPER_MODEL    = "large-v2"
WHISPER_DEVICE   = "cpu"          # faster-whisper CTranslate2 uses ARM NEON (no MPS needed)
WHISPER_COMPUTE  = "int8"         # INT8 quantization: 2x smaller, 2x faster, near-identical accuracy

# OpenAI model for viral moment analysis
OPENAI_MODEL  = "gpt-4o"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def hms(seconds: float) -> str:
    """Convert float seconds → HH:MM:SS.mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def sec(timestamp: str) -> float:
    """Convert HH:MM:SS[.mmm] → float seconds"""
    parts = timestamp.strip().split(":")
    if len(parts) == 3:
        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    elif len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def banner(text: str) -> None:
    w = 70
    print("\n" + "─" * w)
    print(f"  {text}")
    print("─" * w)


def safe_filename(title: str, maxlen: int = 50) -> str:
    """Slugify a title for use as part of a filename."""
    slug = re.sub(r"[^\w\s-]", "", title).strip()
    slug = re.sub(r"[\s]+", "_", slug)
    return slug[:maxlen]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — EXTRACT AUDIO
# ─────────────────────────────────────────────────────────────────────────────

def extract_audio() -> None:
    if AUDIO_FILE.exists():
        print(f"[SKIP] Audio already extracted → {AUDIO_FILE.name}")
        return

    banner("STEP 1 / 4 — Extracting audio from video")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(INPUT_VIDEO),
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # 16-bit PCM — required by Whisper
        "-ar", "16000",           # 16 kHz sample rate
        "-ac", "1",               # mono
        str(AUDIO_FILE),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] ffmpeg failed:\n{result.stderr[-1000:]}")
        sys.exit(1)
    size_mb = AUDIO_FILE.stat().st_size / 1024 / 1024
    print(f"[OK] Extracted → {AUDIO_FILE.name} ({size_mb:.0f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — TRANSCRIBE WITH FASTER-WHISPER (CTranslate2 INT8)
# ─────────────────────────────────────────────────────────────────────────────

def transcribe() -> dict:
    if TRANSCRIPT_JSON.exists():
        print(f"[SKIP] Transcript already exists → {TRANSCRIPT_JSON.name}")
        with open(TRANSCRIPT_JSON) as f:
            return json.load(f)

    banner(f"STEP 2 / 4 — Transcribing with faster-whisper ({WHISPER_MODEL}, {WHISPER_COMPUTE})")
    print("  Using CTranslate2 INT8 — ~4-8x faster than openai-whisper on Apple Silicon.")
    print("  Estimated time for 3.8-hour video: 25-45 minutes.\n")

    print(f"  Loading faster-whisper {WHISPER_MODEL} [{WHISPER_COMPUTE}] …")
    model = WhisperModel(
        WHISPER_MODEL,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE,
        num_workers=4,
    )
    print("  Model loaded. Starting transcription …\n")

    # Transcribe — faster-whisper returns a generator of Segment objects
    segments_gen, info = model.transcribe(
        str(AUDIO_FILE),
        beam_size=5,
        word_timestamps=True,
        language="en",
        condition_on_previous_text=True,
        vad_filter=True,          # skip silent sections — speeds up transcription
        vad_parameters=dict(
            min_silence_duration_ms=500,
        ),
    )

    print(f"  Detected language: {info.language} (prob={info.language_probability:.2f})")
    print(f"  Audio duration:    {info.duration/60:.1f} min\n")

    # Consume generator and show progress
    segments_list = []
    last_reported = 0
    total_min = info.duration / 60

    for seg in segments_gen:
        segments_list.append(seg)
        current_min = seg.end / 60
        pct = current_min / total_min * 100
        if current_min - last_reported >= 5:   # print every 5 min of audio
            print(f"  [{current_min:6.1f} / {total_min:.1f} min  {pct:5.1f}%]  {seg.text.strip()[:70]}")
            last_reported = current_min

    # Convert to JSON-serialisable dict (same schema the rest of the script expects)
    def word_to_dict(w):
        return {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}

    def seg_to_dict(s):
        d = {
            "id":    s.id,
            "start": s.start,
            "end":   s.end,
            "text":  s.text,
            "words": [word_to_dict(w) for w in (s.words or [])],
        }
        return d

    result = {
        "language": info.language,
        "duration": info.duration,
        "segments": [seg_to_dict(s) for s in segments_list],
    }

    # Save full JSON
    with open(TRANSCRIPT_JSON, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Save human-readable version
    with open(TRANSCRIPT_TXT, "w") as f:
        for seg in result["segments"]:
            f.write(f"[{hms(seg['start'])}] {seg['text'].strip()}\n")

    total_words = sum(len(s["text"].split()) for s in result["segments"])
    print(f"\n[OK] Transcript: {len(result['segments'])} segments, ~{total_words:,} words")
    print(f"[OK] Saved → {TRANSCRIPT_JSON.name}")
    print(f"[OK] Readable → {TRANSCRIPT_TXT.name}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — IDENTIFY VIRAL MOMENTS WITH CLAUDE
# ─────────────────────────────────────────────────────────────────────────────

VIRAL_ANALYSIS_PROMPT = """\
You are a world-class social media content strategist and viral video producer \
with deep expertise in short-form content for TikTok, Instagram Reels, and YouTube Shorts. \
You have been given the full timestamped transcript of a 3-hour live stream titled \
"BUSINESS IDEAS AI MASTERCLASS."

Your job is to identify exactly {n} moments from this transcript that have the \
highest potential to go viral as 60-90 second vertical video clips.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT MAKES A MOMENT VIRAL (ranked by impact):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. PATTERN INTERRUPT HOOK — Counter-intuitive or shocking opening that stops the scroll
2. SPECIFIC MONEY CLAIM — "I made $X in Y days doing Z" or "This business does $X/month"
3. STEP-BY-STEP REVEAL — Clear "here's exactly how I do it" moments
4. AI MIND-BLOW — Demonstrating an AI capability that feels like magic
5. COMMON MISTAKE CALLOUT — "Everyone gets this wrong..." moments
6. TRANSFORMATION STORY — Before/after with emotional weight
7. HOT TAKE / CONTROVERSY — Polarizing opinion that forces a reaction
8. URGENCY TRIGGER — "The window for this is closing..." moments
9. BEST BUSINESS IDEA REVEAL — The "you've never heard of this" business model
10. QUOTABLE WISDOM — A single sentence that changes how people think

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CLIP REQUIREMENTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Duration: {min_sec}–{max_sec} seconds (STRICT — no longer, no shorter)
- Must start BEFORE the viral moment so there's 3-5 seconds of context/build-up
- Must end at a natural conclusion (not mid-sentence)
- Each clip must cover a DIFFERENT topic or business idea
- NO DUPLICATE timestamps — every clip must have a unique start time

MANDATORY TIME DISTRIBUTION — you MUST pick clips from ALL four hours:
- Hour 1 (00:00–01:00): at least 4 clips
- Hour 2 (01:00–02:00): at least 4 clips
- Hour 3 (02:00–03:00): at least 4 clips
- Hour 4 (03:00–03:48): at least 3 clips
Read the ENTIRE transcript before deciding — the best moments may be in the later hours.
- Prioritize moments with concrete numbers, names, or specific examples

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT (JSON array, exactly {n} objects):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[
  {{
    "clip_number": 1,
    "title": "Short punchy title (max 55 chars, no quotes)",
    "start_time": "HH:MM:SS",
    "end_time": "HH:MM:SS",
    "hook": "First spoken sentence of the clip that acts as the scroll-stopper",
    "viral_score": 9,
    "clip_type": "One of: Money Claim | Step-by-Step | AI Demo | Hot Take | Story | Business Idea | Mistake | Urgency | Wisdom",
    "why_viral": "2-3 sentences explaining exactly why this moment will perform well on social media",
    "caption": "Full social media caption (150-220 chars) including 5-8 relevant hashtags",
    "thumbnail_concept": "Describe the exact freeze-frame, text overlay, and expression that makes the best thumbnail",
    "platform": "TikTok | Reels | Shorts | All"
  }}
]

Return ONLY the JSON array — no markdown fences, no preamble, no explanation.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FULL TRANSCRIPT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{transcript}
"""


def _call_openai(client, chunk_transcript: str, n_clips: int, hour_label: str) -> list:
    """Call OpenAI for a single transcript chunk. Returns a list of clip dicts."""
    prompt = VIRAL_ANALYSIS_PROMPT.format(
        n=n_clips,
        min_sec=MIN_CLIP_SEC,
        max_sec=MAX_CLIP_SEC,
        transcript=chunk_transcript,
    )
    print(f"  → {hour_label}: {len(chunk_transcript):,} chars, requesting {n_clips} clips…")

    for attempt in range(1, 4):   # up to 3 attempts
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        text = response.choices[0].message.content.strip()
        text = re.sub(r"^```[a-z]*\n?", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n?```$",        "", text, flags=re.MULTILINE)
        try:
            clips = json.loads(text)
            return clips
        except json.JSONDecodeError:
            m = re.search(r"\[[\s\S]+\]", text)
            if m:
                try:
                    return json.loads(m.group())
                except json.JSONDecodeError:
                    pass
            # Save raw for inspection and retry
            raw_path = BASE_DIR / f"openai_raw_{hour_label[:6].replace(' ','_')}_attempt{attempt}.txt"
            raw_path.write_text(text, encoding="utf-8")
            print(f"  [WARN] JSON parse failed (attempt {attempt}/3) — saved to {raw_path.name}, retrying…")

    print(f"  [ERROR] All retries failed for {hour_label} — skipping")
    return []


def identify_viral_moments(transcript_data: dict) -> list:
    if CLIPS_DATA_JSON.exists():
        print(f"[SKIP] Viral moments already identified → {CLIPS_DATA_JSON.name}")
        with open(CLIPS_DATA_JSON) as f:
            return json.load(f)

    banner(f"STEP 3 / 4 — Identifying viral moments with OpenAI ({OPENAI_MODEL})")

    segs = transcript_data["segments"]
    duration_sec = transcript_data.get("duration", segs[-1]["end"])

    # ── Split segments into 4 equal time blocks ───────────────────────────────
    # Each block gets its own API call → guaranteed coverage of all 4 hours
    block_size = duration_sec / 4          # seconds per block
    blocks = []
    for i in range(4):
        lo = i * block_size
        hi = (i + 1) * block_size
        chunk_segs = [s for s in segs if lo <= s["start"] < hi]
        chunk_lines = [f"[{hms(s['start'])} → {hms(s['end'])}] {s['text'].strip()}"
                       for s in chunk_segs]
        blocks.append({
            "label":      f"Hour {i+1} ({hms(lo)} – {hms(hi)})",
            "transcript": "\n".join(chunk_lines),
            "n_clips":    5 if i < 3 else 3,   # 5+5+5+3 = 18
        })

    client = openai.OpenAI()
    all_clips: list = []
    for block in blocks:
        clips = _call_openai(client, block["transcript"], block["n_clips"], block["label"])
        all_clips.extend(clips)

    # Re-number sequentially and deduplicate by start_time
    seen_starts: set = set()
    final_clips = []
    for clip in all_clips:
        st = clip.get("start_time", "")
        if st in seen_starts:
            continue
        seen_starts.add(st)
        clip["clip_number"] = len(final_clips) + 1
        final_clips.append(clip)

    # Sort chronologically
    final_clips.sort(key=lambda c: sec(c.get("start_time", "00:00:00")))
    for i, c in enumerate(final_clips, 1):
        c["clip_number"] = i

    with open(CLIPS_DATA_JSON, "w") as f:
        json.dump(final_clips, f, indent=2, ensure_ascii=False)

    print(f"[OK] Identified {len(final_clips)} viral moments → {CLIPS_DATA_JSON.name}")
    return final_clips


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — CREATE VERTICAL CLIPS WITH FFMPEG
# ─────────────────────────────────────────────────────────────────────────────

def _make_srt(segments: list, start_sec: float, end_sec: float, srt_path: Path) -> None:
    """Write a .srt subtitle file clipped and re-timed to the excerpt."""

    def to_srt_ts(s: float) -> str:
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        ss = int(s % 60)
        ms = int((s % 1) * 1000)
        return f"{h:02d}:{m:02d}:{ss:02d},{ms:03d}"

    entries = []
    idx = 1
    for seg in segments:
        if seg["end"] <= start_sec or seg["start"] >= end_sec:
            continue
        adj_s = max(0.0, seg["start"] - start_sec)
        adj_e = min(end_sec - start_sec, seg["end"] - start_sec)
        if adj_e <= adj_s:
            continue

        # Word-wrap: max 42 chars per line, max 2 lines
        words = seg["text"].strip().split()
        lines = []
        cur = []
        for w in words:
            if len(" ".join(cur + [w])) > 42 and cur:
                lines.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            lines.append(" ".join(cur))
        text = "\n".join(lines[:2])

        entries.append(f"{idx}\n{to_srt_ts(adj_s)} --> {to_srt_ts(adj_e)}\n{text}")
        idx += 1

    srt_path.write_text("\n\n".join(entries) + "\n", encoding="utf-8")


def create_clip(clip: dict, transcript_data: dict, clip_num: int) -> Path | None:
    """Render one vertical clip using FFmpeg with burned-in captions."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    title     = clip.get("title", f"Clip {clip_num}")
    start_str = clip.get("start_time", "00:00:00")
    end_str   = clip.get("end_time",   "00:00:00")

    try:
        start_s  = sec(start_str)
        end_s    = sec(end_str)
        duration = end_s - start_s
    except Exception as e:
        print(f"[WARN] Clip {clip_num}: bad timestamps ({start_str} → {end_str}): {e}")
        return None

    # Enforce duration limits
    if duration < 10:
        print(f"[WARN] Clip {clip_num}: duration {duration:.1f}s too short — skipping")
        return None
    if duration > 180:
        print(f"[WARN] Clip {clip_num}: duration {duration:.1f}s exceeds 3 min — clamping to {MAX_CLIP_SEC}s")
        end_s    = start_s + MAX_CLIP_SEC
        duration = MAX_CLIP_SEC

    slug        = safe_filename(title)
    out_path    = OUTPUT_DIR / f"clip_{clip_num:02d}_{slug}.mp4"
    srt_path    = OUTPUT_DIR / f"clip_{clip_num:02d}_{slug}.srt"

    if out_path.exists():
        print(f"[SKIP] Clip {clip_num:02d} already exists → {out_path.name}")
        return out_path

    # Create subtitle file
    _make_srt(transcript_data["segments"], start_s, end_s, srt_path)

    # Fade timing
    fade_d = min(0.5, duration * 0.06)
    fade_out_st = duration - fade_d

    # ── Video filter chain ───────────────────────────────────────────────────
    # 1. Crop center-portrait from landscape source
    # 2. Scale to 1080 × 1920 (Lanczos — high quality)
    # 3. Color grading: slightly boost contrast + saturation for phone screens
    # 4. Subtle vignette for cinematic feel
    # 5. Fade in / fade out
    # 6. Burn-in subtitles (ASS/SRT via libass)
    #    Style: large bold white text with opaque dark pill background
    # ─────────────────────────────────────────────────────────────────────────

    # Escape the SRT path for FFmpeg's subtitle filter (colons need escaping)
    srt_escaped = str(srt_path).replace("\\", "/").replace(":", "\\:")

    # ASS force_style string (used by subtitles= filter)
    sub_style = (
        "FontName=Arial,"
        "FontSize=28,"
        "Bold=1,"
        "PrimaryColour=&H00FFFFFF,"   # white fill
        "OutlineColour=&H00000000,"   # black outline
        "BackColour=&H99000000,"      # semi-transparent black box
        "BorderStyle=4,"              # opaque box background
        "Outline=2,"
        "Shadow=0,"
        "Alignment=2,"                # bottom-center
        "MarginV=90"                  # px from bottom
    )

    vf = (
        f"crop={CROP_W}:{SRC_H}:{CROP_X}:0,"
        f"scale={OUT_W}:{OUT_H}:flags=lanczos,"
        f"eq=contrast=1.06:brightness=0.015:saturation=1.20:gamma=0.97,"
        f"vignette=PI/5,"
        f"fade=t=in:st=0:d={fade_d:.3f},"
        f"fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
        f"subtitles={srt_escaped}:force_style='{sub_style}'"
    )

    # Audio filter chain:
    # - loudnorm: broadcast-standard loudness (-14 LUFS, per Spotify/YouTube spec)
    # - high-shelf EQ boost at 3 kHz for voice clarity on phone speakers
    # - gentle low-cut to remove rumble below 80 Hz
    af = "highpass=f=80,equalizer=f=3000:t=o:w=200:g=1.5,loudnorm=I=-14:TP=-1.5:LRA=11"

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_s:.3f}",          # seek before input for speed
        "-i", str(INPUT_VIDEO),
        "-t", f"{duration:.3f}",
        "-vf", vf,
        "-af", af,
        "-c:v", "libx264",
        "-preset", "slow",               # better compression, still reasonable speed
        "-crf", "18",                    # visually lossless for social media
        "-profile:v", "high",
        "-level", "4.1",
        "-pix_fmt", "yuv420p",           # maximum compatibility
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-movflags", "+faststart",       # web/streaming optimized
        "-metadata", f"title={title}",
        "-metadata", f"comment=Viral clip {clip_num} | {start_str} → {end_str}",
        str(out_path),
    ]

    print(f"\n  [{clip_num:02d}/{TARGET_CLIPS}] {title}")
    print(f"        {start_str} → {end_str}  ({duration:.0f}s)")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] FFmpeg failed for clip {clip_num}:")
        # Print last 600 chars of stderr for diagnosis
        print("  " + result.stderr[-600:].replace("\n", "\n  "))
        return None

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  [OK] → {out_path.name}  ({size_mb:.1f} MB)")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — GENERATE MARKDOWN REPORT
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(clips_data: list, output_files: list) -> None:
    banner("Generating VIRAL_CLIPS_REPORT.md")

    lines = [
        "# BUSINESS IDEAS AI MASTERCLASS — Viral Clips Report",
        "",
        f"> **Generated:** {time.strftime('%Y-%m-%d at %H:%M:%S')}  ",
        f"> **Source Video:** `BUSINESS IDEAS AI MASTERCLASS.mp4`  ",
        f"> **Clips Generated:** {len(clips_data)}  ",
        f"> **Output Directory:** `clips/`",
        "",
        "---",
        "",
        "## Quick Reference — All Clips",
        "",
        "| # | File | Title | Start | End | Duration | Score | Type | Platform |",
        "|:-:|------|-------|-------|-----|:--------:|:-----:|------|----------|",
    ]

    for i, clip in enumerate(clips_data, 1):
        title  = clip.get("title", f"Clip {i}")
        start  = clip.get("start_time", "??:??:??")
        end    = clip.get("end_time",   "??:??:??")
        score  = clip.get("viral_score", "?")
        ctype  = clip.get("clip_type",  "—")
        plat   = clip.get("platform",   "All")
        slug   = safe_filename(title)
        fname  = f"clip_{i:02d}_{slug}.mp4"
        try:
            dur_s = sec(end) - sec(start)
            dur   = f"{int(dur_s)}s"
        except Exception:
            dur   = "?"
        lines.append(
            f"| {i:02d} | `{fname}` | {title[:40]} | `{start}` | `{end}` | {dur} | {score}/10 | {ctype} | {plat} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Detailed Breakdown — Each Clip",
        "",
    ]

    for i, clip in enumerate(clips_data, 1):
        title     = clip.get("title", f"Clip {i}")
        start     = clip.get("start_time", "??:??:??")
        end       = clip.get("end_time",   "??:??:??")
        hook      = clip.get("hook", "")
        score     = clip.get("viral_score", "?")
        ctype     = clip.get("clip_type",  "")
        why       = clip.get("why_viral",  "")
        caption   = clip.get("caption",    "")
        thumbnail = clip.get("thumbnail_concept", "")
        platform  = clip.get("platform",   "All")

        slug      = safe_filename(title)
        fname     = f"clip_{i:02d}_{slug}.mp4"
        srt_name  = f"clip_{i:02d}_{slug}.srt"

        try:
            dur_s   = sec(end) - sec(start)
            dur_str = f"{int(dur_s)} seconds ({dur_s/60:.1f} min)"
            fade_d  = min(0.5, dur_s * 0.06)
        except Exception:
            dur_str = "unknown"
            fade_d  = 0.5

        star_score = "⭐" * min(int(score) if isinstance(score, (int, float)) else 0, 10)

        lines += [
            f"### Clip {i:02d} — {title}",
            "",
            f"| Field | Value |",
            f"|-------|-------|",
            f"| **Output file** | `{fname}` |",
            f"| **Subtitle file** | `{srt_name}` |",
            f"| **Start timestamp** | `{start}` |",
            f"| **End timestamp** | `{end}` |",
            f"| **Duration** | {dur_str} |",
            f"| **Viral score** | {star_score} {score}/10 |",
            f"| **Clip type** | {ctype} |",
            f"| **Best platform** | {platform} |",
            "",
            "**Hook (scroll-stopping opener):**",
            f"> *{hook}*",
            "",
            "**Why this moment goes viral:**",
            f"{why}",
            "",
            "**Suggested social media caption:**",
            "```",
            caption,
            "```",
            "",
            "**Thumbnail concept:**",
            f"{thumbnail}",
            "",
            "**Production settings applied:**",
            f"- Crop: Center-portrait crop `{CROP_W}×{SRC_H}` from `{SRC_W}×{SRC_H}` source (offset x={CROP_X})",
            f"- Scale: `{OUT_W}×{OUT_H}` (Lanczos resampling)",
            f"- Color grade: contrast +6%, brightness +1.5%, saturation +20%, gamma 0.97",
            f"- Vignette: π/5 aperture (subtle cinematic frame darkening)",
            f"- Fade: {fade_d:.2f}s fade-in / {fade_d:.2f}s fade-out",
            f"- Subtitles: SRT burned in — Arial Bold 28pt, white fill, black outline, semi-transparent dark box, 90px bottom margin",
            f"- Audio: 80 Hz high-pass → +1.5 dB @ 3 kHz presence boost → loudnorm I=-14 LUFS / TP=-1.5 dBFS",
            f"- Video codec: H.264 CRF 18, slow preset, High profile 4.1, yuv420p",
            f"- Audio codec: AAC 192 kbps, 44.1 kHz",
            f"- Container: MP4 with `+faststart` (streaming-optimized)",
            "",
            "---",
            "",
        ]

    lines += [
        "## Full Pipeline Overview",
        "",
        "```",
        "generate_viral_clips.py",
        "│",
        "├─ 1. AUDIO EXTRACT",
        "│      ffmpeg  →  audio_extract.wav  (16 kHz mono PCM)",
        "│",
        "├─ 2. WHISPER TRANSCRIPTION",
        "│      whisper large-v2  →  transcript.json  (segments + word timestamps)",
        "│                        →  transcript.txt   (human-readable timestamped text)",
        "│",
        "├─ 3. OPENAI VIRAL ANALYSIS",
        "│      gpt-4o            →  viral_clips_data.json",
        "│      (full transcript sent; 18 viral moments identified with metadata)",
        "│",
        "├─ 4. FFMPEG CLIP RENDERING  (per clip)",
        "│      • Center-portrait crop  →  9:16 vertical",
        "│      • Scale  1080 × 1920",
        "│      • Color grade (contrast / saturation / vignette)",
        "│      • Fade in / fade out",
        "│      • Burn-in SRT subtitles",
        "│      • Audio normalize  (-14 LUFS broadcast standard)",
        "│      • H.264 CRF 18 / AAC 192k",
        "│",
        "└─ 5. REPORT",
        "       VIRAL_CLIPS_REPORT.md  (this file)",
        "```",
        "",
        "---",
        "",
        "## File Layout",
        "",
        "```",
        "2_27_BUSINESS_IDEAS_AI_MASTERCLASS/",
        "├── media/",
        "│   └── BUSINESS IDEAS AI MASTERCLASS.mp4   ← source",
        "├── clips/",
        "│   ├── clip_01_<title>.mp4",
        "│   ├── clip_01_<title>.srt",
        "│   ├── clip_02_<title>.mp4",
        "│   ├── clip_02_<title>.srt",
        "│   └── … (18 pairs)",
        "├── transcript.json         ← full Whisper output",
        "├── transcript.txt          ← human-readable transcript",
        "├── viral_clips_data.json   ← Claude's viral moment analysis",
        "├── VIRAL_CLIPS_REPORT.md   ← this report",
        "└── generate_viral_clips.py ← pipeline script",
        "```",
        "",
        "---",
        "*Viral Clips Generator — Business Ideas AI Masterclass*  ",
        f"*Powered by faster-whisper {WHISPER_MODEL} · OpenAI {OPENAI_MODEL} · FFmpeg 7*",
    ]

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Report → {REPORT_FILE.name}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║   BUSINESS IDEAS AI MASTERCLASS — Viral Clips Generator         ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print(f"\n  Source : {INPUT_VIDEO}")
    print(f"  Output : {OUTPUT_DIR}/")
    print(f"  Target : {TARGET_CLIPS} clips  ({MIN_CLIP_SEC}–{MAX_CLIP_SEC}s each, 1080×1920)\n")

    if not INPUT_VIDEO.exists():
        print(f"[ERROR] Source video not found: {INPUT_VIDEO}")
        sys.exit(1)

    t0 = time.time()

    # ── Pipeline ──────────────────────────────────────────────────────────────
    extract_audio()                                   # Step 1
    transcript_data = transcribe()                    # Step 2
    clips_data      = identify_viral_moments(         # Step 3
                          transcript_data
                      )

    banner(f"STEP 4 / 4 — Rendering {len(clips_data)} vertical clips")
    OUTPUT_DIR.mkdir(exist_ok=True)

    output_files = []
    for i, clip in enumerate(clips_data, 1):
        out = create_clip(clip, transcript_data, i)
        output_files.append(out)

    generate_report(clips_data, output_files)         # Step 5

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed   = time.time() - t0
    succeeded = sum(1 for f in output_files if f is not None)
    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print(f"║  DONE!  {succeeded}/{len(clips_data)} clips created in {elapsed/60:.1f} min")
    print(f"║  Clips  → {OUTPUT_DIR}")
    print(f"║  Report → {REPORT_FILE}")
    print("╚══════════════════════════════════════════════════════════════════╝\n")


if __name__ == "__main__":
    main()
