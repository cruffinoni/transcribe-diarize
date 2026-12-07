import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import click
from dotenv import load_dotenv

from . import audio, backends, diarization, export, speakers, whisper_infer
from .backends.base import _build_diar_kwargs
from .backends.moss_backend import export_moss_cache
from .utils import fatal, format_duration, setup_logging, step_status


VALID_FORMATS: Set[str] = {"srt", "txt", "json", "rttm", "dialog"}

def parse_formats(fmt: str) -> Set[str]:
    formats = {f.strip().lower() for f in fmt.split(",") if f.strip()}
    unknown = formats - VALID_FORMATS
    if unknown:
        fatal(
            f"Unknown format(s): {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(sorted(VALID_FORMATS))}."
        )
    return formats


def _duration_from_segments(segments: List[Dict]) -> float:
    return float(segments[-1]["end"]) if segments else 0.0


def _resolve_hf_token(token: Optional[str]) -> Optional[str]:
    if token:
        return token.strip()
    env_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()
    if env_token:
        logging.info("Using HF token from environment.")
    return env_token or None


def _ensure_out_dir(out_dir: Optional[Path], fallback: Path) -> Path:
    resolved = (out_dir or fallback).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _resolve_cache_dir(cache_root: Optional[Path], model: str, fingerprint: str) -> Path:
    root = (cache_root or Path.home() / ".cache" / "asr-mps").expanduser().resolve()
    model_tag = whisper_infer.safe_tag(model)
    # Keep cache directories short (match file names) by truncating the fingerprint.
    short_fp = fingerprint[:12]
    target = root / model_tag / short_fp
    target.mkdir(parents=True, exist_ok=True)
    return target


def _export_outputs(
    enriched_segments: List[Dict],
    diarization_result,
    formats: Set[str],
    out_dir: Path,
    base_name: str,
    metadata: Dict,
) -> None:
    speaker_labels = speakers.collect_speakers(enriched_segments) if enriched_segments else []

    if "rttm" in formats:
        if diarization_result is not None:
            export.export_rttm(diarization_result, out_dir / f"{base_name}.rttm")
        elif enriched_segments:
            export.export_rttm_from_segments(enriched_segments, base_name, out_dir / f"{base_name}.rttm")
        else:
            logging.warning("Skipping RTTM export; no diarization result or segments.")
    if "srt" in formats:
        export.export_srt(enriched_segments, out_dir / f"{base_name}.srt")
    if "txt" in formats:
        export.export_txt(enriched_segments, out_dir / f"{base_name}.txt")
    if "dialog" in formats:
        export.export_dialog(enriched_segments, out_dir / f"{base_name}.dialog.txt")
    if "json" in formats:
        export.export_json(enriched_segments, out_dir / f"{base_name}.json", metadata, speaker_labels)


def _load_whisper_cache(cache_path: Path) -> Tuple[Dict, Dict]:
    cache_path = cache_path.expanduser().resolve()
    if not cache_path.exists():
        fatal(f"Whisper cache not found: {cache_path}")
    try:
        data = json.loads(cache_path.read_text())
    except Exception as exc:  # pragma: no cover - defensive
        fatal(f"Failed to read Whisper cache: {exc}")
    if "result" not in data:
        fatal("Invalid Whisper cache: missing 'result' key.")
    return data["result"], data.get("metadata", {})


def _resolve_cached_audio(
    audio_override: Optional[Path],
    metadata: Dict,
    cache_path: Path,
) -> Path:
    candidates = []
    if audio_override:
        candidates.append(audio_override.expanduser())
    meta_audio = metadata.get("cached_audio")
    if meta_audio:
        candidates.append(Path(meta_audio).expanduser())
    name = cache_path.name
    if name.endswith(".whisper.json"):
        candidates.append(cache_path.with_name(name.replace(".whisper.json", ".audio.wav")))

    for cand in candidates:
        if cand and cand.exists():
            return cand
    fatal(
        "Could not locate cached audio. Provide --audio or ensure the cache metadata has 'cached_audio'."
    )


def _base_name_from_metadata(
    cache_path: Path,
    metadata: Dict,
    audio_path: Optional[Path],
    input_path: Optional[Path] = None,
) -> str:
    if input_path:
        return input_path.stem
    if metadata.get("input_file"):
        return Path(metadata["input_file"]).stem

    def _trim_name(name: str, suffix: str, drop_parts: int) -> str:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
        parts = name.split(".")
        if len(parts) > drop_parts:
            return ".".join(parts[:-drop_parts])
        return name

    if audio_path:
        trimmed = _trim_name(audio_path.name, ".audio.wav", drop_parts=2)
        if trimmed:
            return trimmed

    trimmed = _trim_name(cache_path.name, ".whisper.json", drop_parts=2)
    if trimmed and trimmed != cache_path.name:
        return trimmed
    return cache_path.stem


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def cli() -> None:
    """ASR CLI with subcommands for full pipeline, transcription only, diarization only, and exports."""


@cli.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", default="medium", show_default=True, help="Whisper model name.")
@click.option(
    "--whisper-device",
    default="auto",
    type=click.Choice(["cpu", "cuda", "mps", "auto"], case_sensitive=False),
    show_default=True,
    help="Device for Whisper.",
)
@click.option(
    "--diar-device",
    default="auto",
    type=click.Choice(["cpu", "cuda", "mps", "auto"], case_sensitive=False),
    show_default=True,
    help="Device for diarization.",
)
@click.option("--num-speakers", type=int, default=None, help="Exact number of speakers.")
@click.option("--min-speakers", type=int, default=None, help="Minimum number of speakers.")
@click.option("--max-speakers", type=int, default=None, help="Maximum number of speakers.")
@click.option("--language", type=str, default=None, help="Force language for Whisper (optional).")
@click.option("--hf-token", type=str, default=None, help="HF token; assumes terms already accepted.")
@click.option(
    "--out",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Output directory (default: same as input file).",
)
@click.option(
    "--format",
    "format_",
    default="srt,txt,json,rttm,dialog",
    show_default=True,
    help="Comma-separated output formats: srt,txt,json,rttm,dialog",
)
@click.option(
    "--cache",
    "cache_enable",
    is_flag=True,
    help="Also store Whisper cache under a cache directory (default: ~/.cache/asr-mps/<model>/<fingerprint>).",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Root directory for Whisper cache; implies --cache (default root: ~/.cache/asr-mps/<model>/<fingerprint>).",
)
@click.option(
    "--interactive-speakers",
    is_flag=True,
    help="Prompt to rename speakers after diarization.",
)
@click.option(
    "--backend",
    "backend_name",
    type=click.Choice(["whisper", "moss"], case_sensitive=False),
    default="whisper",
    show_default=True,
    help="ASR backend. 'whisper' = Whisper + pyannote (default). "
    "'moss' = MOSS-Transcribe-Diarize (joint ASR+diarization; requires a separate venv).",
)
@click.option(
    "--moss-endpoint",
    type=str,
    default=None,
    help="MOSS OpenAI-compatible endpoint URL (MOSS backend only). "
    "If omitted, MOSS runs locally.",
)
@click.option(
    "--moss-chunk-seconds",
    type=float,
    default=None,
    help="MOSS only: split audio longer than this into overlapping windows "
    "(default 1200s). MOSS emits an early EOS on long single-pass audio, so "
    "chunking recovers the truncated tail. Set 0 to disable chunking.",
)
@click.option(
    "--moss-chunk-overlap",
    type=float,
    default=30.0,
    show_default=True,
    help="MOSS only: seconds of overlap between audio chunks (used to reconcile "
    "speaker labels and avoid cutting words at boundaries).",
)
@click.option(
    "--moss-speakers",
    type=int,
    default=None,
    help="MOSS only: enforce exactly N speakers. The count is applied acoustically "
    "over MOSS's transcription (MOSS over-segments on code-switching audio, and a "
    "prompt constraint would break its output format). Uses pyannote diarization "
    "when an HF token with gated access is set, otherwise falls back to the "
    "token-free WavLM speaker-embedding clustering. The original MOSS label is "
    "kept per segment in 'moss_speaker'.",
)
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    help="Logging level (DEBUG, INFO, WARNING, ERROR).",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Show tracebacks on unexpected errors.",
)
def full(
    input: Path,
    model: str,
    whisper_device: str,
    diar_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    language: Optional[str],
    hf_token: Optional[str],
    out: Optional[Path],
    format_: str,
    cache_enable: bool,
    cache_dir: Optional[Path],
    interactive_speakers: bool,
    backend_name: str,
    moss_endpoint: Optional[str],
    moss_chunk_seconds: Optional[float],
    moss_chunk_overlap: Optional[float],
    moss_speakers: Optional[int],
    log_level: str,
    debug: bool,
) -> None:
    """Run the full pipeline: extract audio -> transcribe + diarize -> exports."""
    setup_logging(log_level)
    hf_token = _resolve_hf_token(hf_token)
    try:
        _run_full_pipeline(
            input,
            model,
            whisper_device,
            diar_device,
            num_speakers,
            min_speakers,
            max_speakers,
            language,
            hf_token,
            out,
            format_,
            cache_enable or cache_dir is not None,
            cache_dir,
            interactive_speakers,
            backend_name,
            moss_endpoint,
            moss_chunk_seconds,
            moss_chunk_overlap,
            moss_speakers,
        )
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        if debug:
            raise
        fatal(str(exc))


def _run_full_pipeline(
    input_path: Path,
    model: str,
    whisper_device: str,
    diar_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    language: Optional[str],
    hf_token: Optional[str],
    out_dir: Optional[Path],
    formats_raw: str,
    cache_enable: bool,
    cache_root: Optional[Path],
    interactive_speakers: bool,
    backend_name: str = "whisper",
    moss_endpoint: Optional[str] = None,
    moss_chunk_seconds: Optional[float] = None,
    moss_chunk_overlap: Optional[float] = None,
    moss_speakers: Optional[int] = None,
) -> None:
    in_path = input_path.expanduser().resolve()
    if not in_path.exists():
        fatal(f"Input not found: {in_path}")

    out_dir = _ensure_out_dir(out_dir, in_path.parent)
    formats = parse_formats(formats_raw)
    diar_kwargs = _build_diar_kwargs(num_speakers, min_speakers, max_speakers)
    diar_meta = {
        "num_speakers_param": diar_kwargs.get("num_speakers"),
        "min_speakers_param": diar_kwargs.get("min_speakers"),
        "max_speakers_param": diar_kwargs.get("max_speakers"),
        "hf_token": hf_token,
        "interactive_speakers": interactive_speakers,
    }
    base_name = in_path.stem

    backend = backends.get_backend(backend_name)
    opts = backends.RunOptions(
        model=model,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        language=language,
        hf_token=hf_token,
        interactive_speakers=interactive_speakers,
        whisper_device=whisper_device,
        diar_device=diar_device,
        moss_endpoint=moss_endpoint,
        moss_chunk_seconds=moss_chunk_seconds,
        moss_chunk_overlap=moss_chunk_overlap,
        moss_speakers=moss_speakers,
    )

    with tempfile.TemporaryDirectory() as tmpd:
        wav_path = Path(tmpd) / "audio_16k.wav"
        with step_status("Extracting audio (ffmpeg)"):
            audio.extract_wav(in_path, wav_path)

        with step_status(f"Running {backend.name} pipeline"):
            result = backend.run(wav_path, opts)

        _write_cache(
            backend_name,
            result,
            wav_path,
            out_dir,
            cache_enable,
            cache_root,
            base_name,
            in_path,
            model,
            whisper_device,
            language,
            diar_meta,
        )

    enriched = result.segments
    if interactive_speakers and enriched:
        mapping = speakers.interactive_speaker_naming(enriched)
        speakers.apply_speaker_mapping(enriched, mapping)

    duration = _duration_from_segments(enriched)
    metadata = {
        **result.metadata,
        "input_file": str(in_path),
        "duration": duration,
    }
    _export_outputs(enriched, result.diarization, formats, out_dir, base_name, metadata)
    logging.info("Done. Outputs written to %s", out_dir)


def _write_cache(
    backend_name: str,
    result: "backends.BackendResult",
    wav_path: Path,
    out_dir: Path,
    cache_enable: bool,
    cache_root: Optional[Path],
    base_name: str,
    in_path: Path,
    model: str,
    whisper_device: str,
    language: Optional[str],
    diar_meta: Dict,
) -> None:
    """Persist backend output to the output dir and (optionally) the cache root."""
    if backend_name == "whisper":
        whisper_dev = whisper_infer.resolve_device(whisper_device)
        whisper_infer.export_whisper_cache(
            result.raw,
            wav_path,
            out_dir,
            base_name,
            model,
            str(whisper_dev),
            language,
            source_path=in_path,
            extra_metadata=diar_meta,
        )
        if cache_enable or cache_root is not None:
            cache_dir = _resolve_cache_dir(cache_root, model, result.audio_fingerprint)
            whisper_infer.export_whisper_cache(
                result.raw,
                wav_path,
                cache_dir,
                base_name,
                model,
                str(whisper_dev),
                language,
                source_path=in_path,
                extra_metadata=diar_meta,
            )
    else:
        export_moss_cache(
            result.segments,
            wav_path,
            out_dir,
            base_name,
            model,
            result.audio_fingerprint,
            source_path=in_path,
            extra_metadata=diar_meta,
        )
        if cache_enable or cache_root is not None:
            cache_dir = _resolve_cache_dir(cache_root, model, result.audio_fingerprint)
            export_moss_cache(
                result.segments,
                wav_path,
                cache_dir,
                base_name,
                model,
                result.audio_fingerprint,
                source_path=in_path,
                extra_metadata=diar_meta,
            )


@cli.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", default="medium", show_default=True, help="Whisper model name.")
@click.option(
    "--whisper-device",
    default="auto",
    type=click.Choice(["cpu", "cuda", "mps", "auto"], case_sensitive=False),
    show_default=True,
    help="Device for Whisper.",
)
@click.option("--num-speakers", type=int, default=None, help="Exact number of speakers (stored in cache for later diarization).")
@click.option("--min-speakers", type=int, default=None, help="Minimum number of speakers (stored in cache for later diarization).")
@click.option("--max-speakers", type=int, default=None, help="Maximum number of speakers (stored in cache for later diarization).")
@click.option("--hf-token", type=str, default=None, help="HF token (stored in cache for later diarization).")
@click.option(
    "--interactive-speakers",
    is_flag=True,
    help="Remember to prompt to rename speakers when diarizing from this cache.",
)
@click.option("--language", type=str, default=None, help="Force language for Whisper (optional).")
@click.option(
    "--out",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Output directory (default: same as input file).",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Root directory for Whisper cache (default: ~/.cache/asr-mps/<model>/<fingerprint>).",
)
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    help="Logging level (DEBUG, INFO, WARNING, ERROR).",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Show tracebacks on unexpected errors.",
)
def transcribe(
    input: Path,
    model: str,
    whisper_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    hf_token: Optional[str],
    interactive_speakers: bool,
    language: Optional[str],
    out: Optional[Path],
    cache_dir: Optional[Path],
    log_level: str,
    debug: bool,
) -> None:
    """Run Whisper only and write the cache (no diarization)."""
    setup_logging(log_level)
    hf_token = _resolve_hf_token(hf_token)
    try:
        cache_root = cache_dir or out
        _run_transcription_only(
            input,
            model,
            whisper_device,
            num_speakers,
            min_speakers,
            max_speakers,
            hf_token,
            interactive_speakers,
            language,
            cache_root,
        )
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        if debug:
            raise
        fatal(str(exc))


def _run_transcription_only(
    input_path: Path,
    model: str,
    whisper_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    hf_token: Optional[str],
    interactive_speakers: bool,
    language: Optional[str],
    cache_root: Optional[Path],
) -> None:
    in_path = input_path.expanduser().resolve()
    if not in_path.exists():
        fatal(f"Input not found: {in_path}")
    fallback = Path.home() / ".cache" / "asr-mps"
    cache_root = (cache_root or fallback).expanduser().resolve()
    whisper_dev = whisper_infer.resolve_device(whisper_device)
    diar_kwargs = _build_diar_kwargs(num_speakers, min_speakers, max_speakers)
    diar_meta = {
        "num_speakers_param": diar_kwargs.get("num_speakers"),
        "min_speakers_param": diar_kwargs.get("min_speakers"),
        "max_speakers_param": diar_kwargs.get("max_speakers"),
        "hf_token": hf_token,
        "interactive_speakers": interactive_speakers,
    }

    with tempfile.TemporaryDirectory() as tmpd:
        wav_path = Path(tmpd) / "audio_16k.wav"
        with step_status("Extracting audio (ffmpeg)"):
            audio.extract_wav(in_path, wav_path)

        with step_status(f"Loading Whisper model '{model}' on {whisper_dev}", spinner=False):
            w_model = whisper_infer.load_whisper(model, whisper_dev)
        audio_seconds = audio.wav_duration_seconds(wav_path)
        eta_seconds = whisper_infer.estimate_transcription_seconds(model, whisper_dev, audio_seconds)
        if eta_seconds is not None:
            logging.info(
                "Estimated Whisper time: ~%s (audio %s, model %s on %s)",
                format_duration(eta_seconds),
                format_duration(audio_seconds),
                model,
                whisper_dev,
            )
        with step_status("Running Whisper transcription", spinner=False):
            wres = whisper_infer.run_whisper(w_model, wav_path, language)
        fingerprint = whisper_infer.fingerprint_file(wav_path)
        cache_dir = _resolve_cache_dir(cache_root, model, fingerprint)
        whisper_infer.export_whisper_cache(
            wres,
            wav_path,
            cache_dir,
            in_path.stem,
            model,
            whisper_dev,
            language,
            source_path=in_path,
            extra_metadata=diar_meta,
        )
    logging.info("Whisper cache written to %s", cache_dir)


@cli.command()
@click.argument("whisper_cache", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--audio",
    "audio_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Override audio path (defaults to cached audio referenced by the whisper cache).",
)
@click.option(
    "--diar-device",
    default="auto",
    type=click.Choice(["cpu", "cuda", "mps", "auto"], case_sensitive=False),
    show_default=True,
    help="Device for diarization.",
)
@click.option("--num-speakers", type=int, default=None, help="Exact number of speakers.")
@click.option("--min-speakers", type=int, default=None, help="Minimum number of speakers.")
@click.option("--max-speakers", type=int, default=None, help="Maximum number of speakers.")
@click.option("--hf-token", type=str, default=None, help="HF token; assumes terms already accepted.")
@click.option(
    "--out",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Output directory (default: same as cache directory).",
)
@click.option(
    "--format",
    "format_",
    default="srt,txt,json,rttm,dialog",
    show_default=True,
    help="Comma-separated output formats: srt,txt,json,rttm,dialog",
)
@click.option(
    "--interactive-speakers",
    is_flag=True,
    help="Prompt to rename speakers after diarization.",
)
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    help="Logging level (DEBUG, INFO, WARNING, ERROR).",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Show tracebacks on unexpected errors.",
)
def diarize(
    whisper_cache: Path,
    audio_path: Optional[Path],
    diar_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    hf_token: Optional[str],
    out: Optional[Path],
    format_: str,
    interactive_speakers: bool,
    log_level: str,
    debug: bool,
) -> None:
    """Run diarization using an existing Whisper cache + audio, then export outputs."""
    setup_logging(log_level)
    hf_token = _resolve_hf_token(hf_token)
    try:
        _run_diarization_only(
            whisper_cache,
            audio_path,
            diar_device,
            num_speakers,
            min_speakers,
            max_speakers,
            hf_token,
            out,
            format_,
            interactive_speakers,
        )
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        if debug:
            raise
        fatal(str(exc))


def _run_diarization_only(
    whisper_cache: Path,
    audio_path_override: Optional[Path],
    diar_device: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    hf_token: Optional[str],
    out_dir: Optional[Path],
    formats_raw: str,
    interactive_speakers: bool,
) -> None:
    cache_path = whisper_cache.expanduser().resolve()
    logging.info("Using Whisper cache: %s", cache_path)
    wres, cache_metadata = _load_whisper_cache(cache_path)
    formats = parse_formats(formats_raw)
    diar_kwargs = _build_diar_kwargs(num_speakers, min_speakers, max_speakers)
    if not diar_kwargs:
        meta_num = cache_metadata.get("num_speakers_param")
        meta_min = cache_metadata.get("min_speakers_param")
        meta_max = cache_metadata.get("max_speakers_param")
        if any(v is not None for v in (meta_num, meta_min, meta_max)):
            diar_kwargs = _build_diar_kwargs(meta_num, meta_min, meta_max)
    if not interactive_speakers:
        interactive_speakers = bool(cache_metadata.get("interactive_speakers"))
    if not hf_token:
        hf_token = cache_metadata.get("hf_token")
    hf_token = _resolve_hf_token(hf_token)

    audio_path = _resolve_cached_audio(audio_path_override, cache_metadata, cache_path)
    logging.info("Using audio: %s", audio_path)
    out_dir = _ensure_out_dir(out_dir, cache_path.parent)
    base_name = _base_name_from_metadata(cache_path, cache_metadata, audio_path)

    diar_dev = diarization.resolve_device(diar_device)

    with step_status("Loading diarization pipeline", spinner=False):
        pipeline = diarization.load_pyannote(hf_token)
    with step_status(f"Moving diarization pipeline to {diar_dev}"):
        diarization.send_pipeline_to_device(pipeline, diar_dev)
    with step_status("Running diarization"):
        diar = diarization.run_diarization(pipeline, audio_path, diar_kwargs)

    w_segments = wres.get("segments", [])
    duration = _duration_from_segments(w_segments)
    enriched = speakers.attach_speakers_to_segments(w_segments, diar)
    if interactive_speakers and enriched:
        mapping = speakers.interactive_speaker_naming(enriched)
        speakers.apply_speaker_mapping(enriched, mapping)

    metadata = {
        **{k: v for k, v in cache_metadata.items() if k != "hf_token"},
        "diarization_model": "pyannote/speaker-diarization-3.1",
        "diar_device": str(diar_dev),
        "num_speakers_param": diar_kwargs.get("num_speakers"),
        "min_speakers_param": diar_kwargs.get("min_speakers"),
        "max_speakers_param": diar_kwargs.get("max_speakers"),
        "duration": cache_metadata.get("duration") or duration,
        "interactive_speakers": interactive_speakers,
    }
    _export_outputs(enriched, diar, formats, out_dir, base_name, metadata)
    logging.info("Done. Outputs written to %s", out_dir)


@cli.command("export")
@click.argument("aligned_json", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--out",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Output directory (default: same as aligned JSON).",
)
@click.option(
    "--format",
    "format_",
    default="srt,txt,json,dialog",
    show_default=True,
    help="Comma-separated output formats: srt,txt,json,dialog (RTTM not supported here).",
)
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    help="Logging level (DEBUG, INFO, WARNING, ERROR).",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Show tracebacks on unexpected errors.",
)
def export_cmd(
    aligned_json: Path,
    out: Optional[Path],
    format_: str,
    log_level: str,
    debug: bool,
) -> None:
    """
    Re-export human-readable formats from a final aligned JSON (speaker-tagged segments).
    """
    setup_logging(log_level)
    try:
        _run_export(aligned_json, out, format_)
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        if debug:
            raise
        fatal(str(exc))


def _run_export(aligned_json: Path, out_dir: Optional[Path], formats_raw: str) -> None:
    aligned_json = aligned_json.expanduser().resolve()
    out_dir = _ensure_out_dir(out_dir, aligned_json.parent)

    try:
        data = json.loads(aligned_json.read_text())
    except Exception as exc:  # pragma: no cover - defensive
        fatal(f"Failed to read aligned JSON: {exc}")

    segments = data.get("segments")
    if not isinstance(segments, list):
        fatal("Aligned JSON missing 'segments' list.")

    formats = parse_formats(formats_raw)
    if "rttm" in formats:
        logging.warning("RTTM export requires diarization; skipping RTTM for export command.")
        formats = {f for f in formats if f != "rttm"}

    metadata = data.get("metadata", {})
    base_name = _base_name_from_metadata(aligned_json, metadata, audio_path=None)

    _export_outputs(segments, None, formats, out_dir, base_name, metadata)
    logging.info("Exports written to %s", out_dir)


@cli.command("cache-info")
@click.argument("whisper_cache", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    help="Logging level (DEBUG, INFO, WARNING, ERROR).",
)
def cache_info(whisper_cache: Path, log_level: str) -> None:
    """Print metadata summary for a Whisper cache."""
    setup_logging(log_level)
    wres, metadata = _load_whisper_cache(whisper_cache)
    segments = wres.get("segments", [])
    duration = _duration_from_segments(segments)

    info = {
        "cache_path": str(whisper_cache),
        "cached_audio": metadata.get("cached_audio", "unknown"),
        "input_file": metadata.get("input_file", "unknown"),
        "whisper_model": metadata.get("whisper_model", "unknown"),
        "whisper_device": metadata.get("whisper_device", "unknown"),
        "language": metadata.get("language", "auto"),
        "audio_fingerprint_sha256": metadata.get("audio_fingerprint_sha256", "n/a"),
        "segment_count": len(segments),
        "duration": duration,
    }
    for k, v in info.items():
        click.echo(f"{k}: {v}")


def main(argv: Optional[List[str]] = None) -> None:
    # Best-effort warning if pyannote cannot be imported; keep CLI usable for
    # Whisper-only commands/help even on hosts with incompatible torchaudio.
    diarization.probe_pyannote_available()
    backends.probe_moss_available()
    load_dotenv(override=False)
    cli.main(args=argv, prog_name="asr-mps")


if __name__ == "__main__":
    main()
