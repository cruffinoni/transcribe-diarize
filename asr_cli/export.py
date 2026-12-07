import json
import logging
from pathlib import Path
from typing import Dict, List


def format_srt_ts(t: float) -> str:
    t_ms = max(0, int(round(t * 1000)))
    h = t_ms // 3_600_000
    m = (t_ms % 3_600_000) // 60_000
    s = (t_ms % 60_000) // 1000
    ms = t_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_hhmmss(t: float) -> str:
    t_ms = max(0, int(round(t * 1000)))
    h = t_ms // 3_600_000
    m = (t_ms % 3_600_000) // 60_000
    s = (t_ms % 60_000) // 1000
    return f"{h:02d}:{m:02d}:{s:02d}"


def export_srt(segments: List[Dict], out_path: Path) -> None:
    logging.info("Writing SRT to %s", out_path)
    with out_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{format_srt_ts(seg['start'])} --> {format_srt_ts(seg['end'])}\n")
            f.write(f"{seg['speaker']}: {seg['text']}\n\n")


def export_txt(segments: List[Dict], out_path: Path) -> None:
    logging.info("Writing TXT to %s", out_path)
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            f.write(f"{seg['speaker']}: {seg['text']}\n")


def export_dialog(segments: List[Dict], out_path: Path) -> None:
    """
    Human-friendly dialog view: [HH:MM:SS] Speaker: text
    """
    logging.info("Writing dialog TXT to %s", out_path)
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            ts = format_hhmmss(seg["start"])
            f.write(f"[{ts}] {seg['speaker']}: {seg['text']}\n")


def export_json(
    segments: List[Dict],
    out_path: Path,
    metadata: Dict,
    speakers: List[str],
) -> None:
    logging.info("Writing JSON to %s", out_path)
    payload = {
        "metadata": metadata,
        "speakers": [{"id": s, "display_name": s} for s in speakers],
        "segments": segments,
    }
    with out_path.open("w", encoding="utf-8") as jf:
        json.dump(payload, jf, ensure_ascii=False, indent=2)


def export_rttm(diarization, out_path: Path) -> None:
    logging.info("Writing RTTM to %s", out_path)
    with out_path.open("w") as rttm:
        diarization.write_rttm(rttm)


def _segments_to_rttm_lines(segments: List[Dict], uri: str) -> List[str]:
    """
    Build RTTM lines from enriched segments, merging consecutive turns that
    share the same speaker into a single span.
    """
    turns: List[Dict] = []
    for seg in sorted(segments, key=lambda s: float(s["start"])):
        speaker = seg["speaker"]
        start = float(seg["start"])
        end = float(seg["end"])
        if turns and turns[-1]["speaker"] == speaker and abs(turns[-1]["end"] - start) < 1e-3:
            turns[-1]["end"] = end
        else:
            turns.append({"speaker": speaker, "start": start, "end": end})

    lines: List[str] = []
    for t in turns:
        dur = max(0.0, t["end"] - t["start"])
        lines.append(
            f"SPEAKER {uri} 1 {t['start']:.3f} {dur:.3f} <NA> <NA> {t['speaker']} <NA> <NA>"
        )
    return lines


def export_rttm_from_segments(segments: List[Dict], uri: str, out_path: Path) -> None:
    """
    Write an RTTM file synthesized from enriched segments (no pyannote object).
    """
    logging.info("Writing RTTM to %s", out_path)
    lines = _segments_to_rttm_lines(segments, uri)
    with out_path.open("w") as rttm:
        if lines:
            rttm.write("\n".join(lines) + "\n")
