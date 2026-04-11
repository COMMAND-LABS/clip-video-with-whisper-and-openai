#!/usr/bin/env python3
"""
Viral Moment Finder
-------------------
Scans a WebVTT transcript and uses the OpenAI API to identify the most
viral-worthy moments for social media clipping.

Usage:
    python find_viral_moments.py                          # auto-detects .vtt, returns top 10
    python find_viral_moments.py transcript.vtt           # explicit file, returns top 10
    python find_viral_moments.py transcript.vtt --count 20
    python find_viral_moments.py --count 30               # auto-detect + 30 moments

Clips are guaranteed non-overlapping. Fewer than --count clips may be returned
if the video is too short to contain that many distinct viral moments.

Requirements:
    pip install -r requirements.txt
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load variables from a .env file in the project root (or any parent directory).
# Variables already set in the environment take precedence.
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ---------------------------------------------------------------------------
# VTT Parsing
# ---------------------------------------------------------------------------

TIMESTAMP_RE = re.compile(
    r"(\d{2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
    r"\s+-->\s+"
    r"(\d{2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
)


def parse_vtt(file_path: str) -> list[dict]:
    """Return a list of {start, end, text} dicts from a WebVTT file."""
    with open(file_path, "r", encoding="utf-8") as fh:
        raw = fh.read()

    segments: list[dict] = []
    for block in re.split(r"\n{2,}", raw.strip()):
        lines = block.strip().splitlines()
        if not lines or lines[0].startswith("WEBVTT") or lines[0].startswith("NOTE"):
            continue

        timestamp_idx = None
        for i, line in enumerate(lines):
            if TIMESTAMP_RE.match(line):
                timestamp_idx = i
                break

        if timestamp_idx is None:
            continue

        match = TIMESTAMP_RE.match(lines[timestamp_idx])
        text_lines = [l for l in lines[timestamp_idx + 1:] if l.strip()]
        if not text_lines:
            continue

        segments.append(
            {
                "start": match.group(1).replace(",", "."),
                "end": match.group(2).replace(",", "."),
                "text": " ".join(text_lines),
            }
        )

    return segments


def ts_to_seconds(ts: str) -> float:
    """Convert HH:MM:SS.mmm or MM:SS.mmm to float seconds."""
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
    else:
        h, m, s = "0", parts[0], parts[1]
    return int(h) * 3600 + int(m) * 60 + float(s)


def seconds_to_ts(secs: float) -> str:
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = secs % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


# ---------------------------------------------------------------------------
# Transcript chunking
# ---------------------------------------------------------------------------

MAX_CHARS_PER_CHUNK = 80_000  # well within 128 k-token context limits


def build_transcript_text(segments: list[dict]) -> str:
    return "".join(f"[{s['start']}] {s['text']}\n" for s in segments)


def split_into_chunks(segments: list[dict], max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Split segments into text chunks that each fit within max_chars."""
    chunks: list[str] = []
    current = ""
    for seg in segments:
        line = f"[{seg['start']}] {seg['text']}\n"
        if len(current) + len(line) > max_chars and current:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# OpenAI analysis
# ---------------------------------------------------------------------------

CHUNK_SYSTEM_PROMPT = """\
You are a viral social-media content strategist specialising in short-form video.
Analyse the transcript excerpt and identify its most viral-worthy moments based on:

  • Surprising, counterintuitive, or mind-blowing insights
  • Punchy one-liners and quotable soundbites
  • Emotional peaks: excitement, humour, shock, inspiration
  • Controversial or debate-sparking statements
  • Clear "aha" moments or actionable tips
  • Vivid stories or relatable examples
  • High-energy or passionate delivery passages
  • Anything that would make a viewer stop scrolling

Timestamps in the transcript are in HH:MM:SS.mmm format.
For each moment, estimate an end timestamp that makes for a complete, satisfying clip
(typically 30–90 seconds after the start).

Return ONLY a JSON object with a single key "moments" whose value is an array.
Each element must have:
  start_timestamp    – exact timestamp from the transcript
  end_timestamp      – estimated clip end (HH:MM:SS.mmm)
  title              – catchy clip title, ≤ 60 characters
  hook               – opening line / key quote, ≤ 150 characters
  why_viral          – brief reason this will perform well, ≤ 200 characters
  platforms          – array of best platforms e.g. ["TikTok","Instagram Reels","YouTube Shorts"]
  virality_score     – integer 1–10
  clip_duration_secs – estimated integer clip duration in seconds
"""

CHUNK_USER_TEMPLATE = """\
We are building a final list of {count} non-overlapping viral clips from this video.
Identify every noteworthy viral moment in the transcript segment below — aim for
at least {candidates_per_chunk} strong candidates so we have enough to choose from.

TRANSCRIPT:
{chunk}
"""

SYNTHESIS_SYSTEM_PROMPT = """\
You are a viral content strategist. You will be given a list of candidate viral
moments extracted from multiple sections of a single video.

Select the definitive TOP {count}, optimising for:
  1. Highest individual virality potential
  2. Diversity of topic, tone, and emotion (no two nearly-identical moments)
  3. Good spread across the full runtime of the video
  4. Maximum collective shareability

IMPORTANT: clips may overlap in this candidate list — that will be resolved
after your selection, so focus purely on quality and diversity.

Return ONLY a JSON object:
{{
  "top_moments": [
    {{
      "rank": 1,
      "start_timestamp": "...",
      "end_timestamp": "...",
      "title": "...",
      "hook": "...",
      "why_viral": "...",
      "platforms": [...],
      "virality_score": ...,
      "clip_duration_secs": ...
    }},
    ...
  ]
}}
"""

SYNTHESIS_USER_TEMPLATE = """\
Here are {n} candidate viral moments from across the video.
Pick and rank the top {count}.

CANDIDATES:
{candidates_json}
"""


def analyse_chunks(client: OpenAI, chunks: list[str], count: int) -> list[dict]:
    """Run per-chunk analysis and collect all candidate moments."""
    candidates: list[dict] = []
    # Ask for enough candidates per chunk so the synthesis has plenty to work with
    candidates_per_chunk = max(count, round(count * 2 / len(chunks)) + 2)

    for i, chunk in enumerate(chunks, 1):
        print(f"  Analysing chunk {i}/{len(chunks)} ({len(chunk):,} chars)…")
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": CHUNK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": CHUNK_USER_TEMPLATE.format(
                        count=count,
                        candidates_per_chunk=candidates_per_chunk,
                        chunk=chunk,
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
        )

        raw = response.choices[0].message.content
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(f"    Warning: JSON parse error on chunk {i}: {exc}")
            continue

        # Tolerate various wrapper keys
        moments: list = []
        if isinstance(data, list):
            moments = data
        else:
            for key in ("moments", "viral_moments", "results", "clips", "top_moments"):
                if isinstance(data.get(key), list):
                    moments = data[key]
                    break
            if not moments:
                for val in data.values():
                    if isinstance(val, list):
                        moments = val
                        break

        print(f"    → {len(moments)} candidate moment(s) found")
        candidates.extend(moments)

    return candidates


def synthesise_top_n(client: OpenAI, candidates: list[dict], count: int) -> list[dict]:
    """Ask the model to pick and rank the final top N from all candidates."""
    print(f"\n  Running final synthesis over {len(candidates)} candidates…")
    response = client.chat.completions.create(
        model="gpt-5.4",
        messages=[
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT.format(count=count)},
            {
                "role": "user",
                "content": SYNTHESIS_USER_TEMPLATE.format(
                    n=len(candidates),
                    count=count,
                    candidates_json=json.dumps(candidates, indent=2),
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    data = json.loads(response.choices[0].message.content)
    # Accept either "top_moments" (new) or legacy "top_10" key
    result: list = data.get("top_moments") or data.get("top_10", [])

    for idx, moment in enumerate(result, 1):
        moment.setdefault("rank", idx)

    return result[:count]


# ---------------------------------------------------------------------------
# Non-overlapping enforcement
# ---------------------------------------------------------------------------

def remove_overlapping(moments: list[dict]) -> list[dict]:
    """
    Given a list of moments (any order), sort by start time and greedily
    keep each moment only if it starts after the end of the last kept moment.
    """
    valid = []
    for m in moments:
        try:
            ts_to_seconds(m["start_timestamp"])
            ts_to_seconds(m["end_timestamp"])
        except (KeyError, ValueError):
            continue
        valid.append(m)

    valid.sort(key=lambda m: ts_to_seconds(m["start_timestamp"]))

    kept: list[dict] = []
    last_end: float = -1.0

    for m in valid:
        start = ts_to_seconds(m["start_timestamp"])
        end = ts_to_seconds(m["end_timestamp"])
        if start >= last_end:
            kept.append(m)
            last_end = end

    # Re-rank after filtering
    for idx, m in enumerate(kept, 1):
        m["rank"] = idx

    return kept


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

PLATFORM_ICONS = {
    "TikTok": "TikTok",
    "Instagram Reels": "IG Reels",
    "YouTube Shorts": "YT Shorts",
    "Twitter": "Twitter/X",
    "X": "Twitter/X",
    "LinkedIn": "LinkedIn",
    "Facebook": "Facebook",
}


def format_results(moments: list[dict], count: int) -> str:
    bar = "─" * 72
    n = len(moments)
    heading = f"  TOP {n} VIRAL-WORTHY MOMENTS"
    if n < count:
        heading += f"  (requested {count} — {count - n} removed due to overlap or insufficient content)"
    lines = [
        "",
        "=" * 72,
        heading,
        "=" * 72,
        "",
    ]

    for moment in moments:
        rank = moment.get("rank", "?")
        score = int(moment.get("virality_score", 0))
        stars = "★" * score + "☆" * (10 - score)
        platforms = ", ".join(
            PLATFORM_ICONS.get(p, p) for p in moment.get("platforms", [])
        )
        duration = moment.get("clip_duration_secs", "?")

        lines += [
            f"  #{rank}  {moment.get('title', 'Untitled')}",
            bar,
            f"  Virality   {stars}  ({score}/10)",
            f"  Clip       {moment.get('start_timestamp','?')}  →  {moment.get('end_timestamp','?')}  ({duration}s)",
            f"  Platforms  {platforms}",
            f"  Hook       \"{moment.get('hook','')}\"",
            f"  Why viral  {moment.get('why_viral','')}",
            "",
        ]

    lines += ["=" * 72, ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find the most viral-worthy moments in a WebVTT transcript."
    )
    parser.add_argument(
        "transcript",
        nargs="?",
        help="Path to a .vtt transcript file (auto-detected if omitted).",
    )
    parser.add_argument(
        "--count",
        "-n",
        type=int,
        default=10,
        metavar="N",
        help="Number of viral moments to return (default: 10). "
             "Fewer may be returned if clips would overlap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count: int = max(1, args.count)

    # Locate transcript file
    if args.transcript:
        transcript_file = args.transcript
    else:
        vtt_files = sorted(Path(".").glob("*.vtt"))
        if not vtt_files:
            print("Error: no .vtt file found in the current directory.")
            print("Usage: python find_viral_moments.py [transcript.vtt] [--count N]")
            sys.exit(1)
        transcript_file = str(vtt_files[0])
        print(f"Auto-detected transcript: {transcript_file}")

    if not os.path.exists(transcript_file):
        print(f"Error: file not found – {transcript_file}")
        sys.exit(1)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Parse
    print(f"\nParsing: {transcript_file}")
    segments = parse_vtt(transcript_file)
    if not segments:
        print("Error: could not parse any segments from the transcript.")
        sys.exit(1)

    total_duration = ts_to_seconds(segments[-1]["end"])
    print(
        f"  {len(segments):,} segments | "
        f"duration ≈ {seconds_to_ts(total_duration)} "
        f"({total_duration/60:.0f} min)"
    )
    print(f"  Requesting {count} non-overlapping viral moments")

    # Chunk
    full_text = build_transcript_text(segments)
    print(f"  Transcript text: {len(full_text):,} characters")
    chunks = split_into_chunks(segments)
    print(f"  Split into {len(chunks)} chunk(s) for API processing\n")

    # Analyse
    candidates = analyse_chunks(client, chunks, count)
    print(f"\n  Total candidates collected: {len(candidates)}")

    if not candidates:
        print("Error: no viral moments were identified. Check the transcript content.")
        sys.exit(1)

    # Synthesise final top N (or just sort if we already have few enough)
    if len(candidates) <= count:
        selected = sorted(candidates, key=lambda x: x.get("virality_score", 0), reverse=True)
        for i, m in enumerate(selected, 1):
            m["rank"] = i
    else:
        selected = synthesise_top_n(client, candidates, count)

    # Enforce non-overlapping clips
    final = remove_overlapping(selected)
    if len(final) < len(selected):
        removed = len(selected) - len(final)
        print(f"  Removed {removed} overlapping clip(s) → {len(final)} final clip(s)")

    # Print
    print(format_results(final, count))

    # Save JSON
    stem = Path(transcript_file).stem
    out_path = Path(transcript_file).parent / f"{stem}_viral_moments.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(final, fh, indent=2, ensure_ascii=False)
    print(f"Full results saved → {out_path}\n")


if __name__ == "__main__":
    main()
