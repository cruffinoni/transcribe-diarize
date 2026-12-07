"""
MOSS-Transcribe-Diarize backend (joint ASR + diarization audio-LLM).

MOSS replaces the separate Whisper + pyannote stages with a single joint model
call. This module imports ``moss_transcribe_diarize`` lazily so that the rest of
``asr-mps`` (Whisper, pyannote, export, cache) never depends on it.

Environment notes
------------------
* MOSS requires ``transformers>=5.0.0`` and ``torch>=2.8`` and runs its custom
  ``trust_remote_code`` modules at load time. It must be installed in a SEPARATE
  Python 3.12 venv from the rest of ``asr-mps``.
* ``resolve_device("auto")`` returns CUDA when available else CPU; there is no
  MPS branch, so on Apple Silicon MOSS runs on CPU float32.
* ``max_new_tokens`` must scale with audio length (handled below), and more
  importantly long single-pass audio triggers an early EOS: MOSS stops partway
  through (observed ~38 min on a 50 min file) even though it transcribes the
  remainder perfectly when given it in isolation. The backend therefore splits
  audio longer than ``--moss-chunk-seconds`` (default 1200s) into overlapping
  windows and merges them: timestamps are offset to absolute time, the overlap
  is de-duplicated, and speaker labels are reconciled across chunk boundaries
  using the shared overlap window so the same speaker keeps one label.
* The served ``speaker`` field over the OpenAI-compatible endpoint is not yet
  verified; the endpoint path falls back to per-turn ids when absent.
* A fixed speaker count (``--moss-speakers N``) is enforced acoustically, not
  via the prompt. MOSS over-segments on code-switching audio (a language
  switch re-opens a ``[Sxx]`` label, fragmenting a 2-person conversation into
  3-4 labels), and appending a "use only N speakers" instruction to the prompt
  makes MOSS abandon its ``[start][Sxx]text[end]`` format entirely (0 segments
  parsed). So ``--moss-speakers N`` keeps MOSS for ASR and re-tags the segments
  from a speaker-count-enforcing diarization: pyannote when an HF token with
  gated access is available, otherwise the token-free ``microsoft/wavlm-base-
  plus-sv`` embedding + clustering. The original MOSS label is preserved per
  segment in ``moss_speaker``.
"""

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import Backend, BackendResult, RunOptions, _build_diar_kwargs
from .. import audio, whisper_infer
from ..utils import fatal


_MOSS_IMPORT_ERROR: Optional[Exception] = None


def _import_moss() -> Dict[str, Any]:
    """
    Lazily import the MOSS package and cache any failure.

    Returns a dict of the symbols used by this backend. Raises the cached
    import error on subsequent calls if the package is unavailable.
    """
    global _MOSS_IMPORT_ERROR
    if _MOSS_IMPORT_ERROR is not None:
        raise _MOSS_IMPORT_ERROR
    try:
        from moss_transcribe_diarize import parse_transcript
        from moss_transcribe_diarize.inference_utils import (
            build_transcription_messages,
            DEFAULT_PROMPT,
            generate_transcription,
            resolve_device,
        )

        return {
            "parse_transcript": parse_transcript,
            "build_transcription_messages": build_transcription_messages,
            "generate_transcription": generate_transcription,
            "resolve_device": resolve_device,
            "default_prompt": DEFAULT_PROMPT,
        }
    except Exception as exc:  # pragma: no cover - depends on optional pkg
        _MOSS_IMPORT_ERROR = exc
        logging.warning(
            "moss_transcribe_diarize import failed; MOSS backend unavailable (%s).",
            exc,
        )
        raise


def probe_moss_available() -> bool:
    """Return True if the MOSS package can be imported."""
    try:
        _import_moss()
        return True
    except Exception:  # pragma: no cover - depends on optional pkg
        return False


def _moss_max_new_tokens(audio_seconds: float) -> int:
    """
    Size ``max_new_tokens`` from audio length so long interviews do not truncate.

    The local default (2048) is far too small for multi-minute diarized output.
    """
    if audio_seconds <= 0:
        return 2048
    return max(2048, min(65536, int(audio_seconds * 12) + 2048))


# MOSS emits an early EOS when a single transcription pass covers too much audio
# (observed to stop near ~38 min on a 50 min file even though it transcribes the
# remaining audio perfectly when given it in isolation). Split long audio into
# windows safely below that ceiling and merge the results.
DEFAULT_CHUNK_SECONDS = 1200.0
DEFAULT_CHUNK_OVERLAP = 30.0
# Warn if a user-requested chunk size approaches the observed early-stop point.
_CHUNK_WARN_SECONDS = 1800.0


def _chunk_boundaries(total: float, chunk: float, overlap: float) -> List:
    """
    Return ``(start, end)`` absolute-second windows covering ``[0, total]`` with
    ``overlap`` seconds of shared audio between consecutive windows.
    """
    if chunk <= 0 or total <= chunk:
        return [(0.0, total)]
    out: List = []
    start = 0.0
    while True:
        end = min(start + chunk, total)
        out.append((start, end))
        if end >= total:
            break
        start = end - overlap
    return out


def _reconcile_speaker_map(prev_overlap: List[Dict], cur_overlap: List[Dict]) -> Dict[str, str]:
    """
    Map current-chunk speaker labels onto the previous chunk's labels.

    The two overlap segment lists describe the same audio window, so pairing
    them in order yields the correct speaker correspondence. Returns
    ``{cur_label: prev_label}``; labels absent from the map keep their value.
    """
    mapping: Dict[str, str] = {}
    for k in range(min(len(prev_overlap), len(cur_overlap))):
        cur_label = cur_overlap[k]["speaker"]
        prev_label = prev_overlap[k]["speaker"]
        if cur_label != prev_label:
            mapping[cur_label] = prev_label
    return mapping


def _seg_field(seg: Any, key: str, default: Any = None) -> Any:
    """Read a field from a MOSS segment whether it is a dataclass or a dict."""
    if isinstance(seg, dict):
        return seg.get(key, default)
    return getattr(seg, key, default)


def _map_moss_segment(index: int, seg: Any) -> Dict[str, Any]:
    """Map a MOSS ``TranscriptSegment`` (or already-mapped dict) to the schema."""
    speaker = _seg_field(seg, "speaker", None) or f"SPEAKER_{index:02d}"
    return {
        "id": index,
        "start": float(_seg_field(seg, "start", 0.0) or 0.0),
        "end": float(_seg_field(seg, "end", 0.0) or 0.0),
        "text": (_seg_field(seg, "text", "") or "").strip(),
        "speaker": speaker,
    }


def _call_moss(moss: Dict[str, Any], wav_path: Path, opts: RunOptions) -> List[Any]:
    if opts.moss_endpoint:
        return _call_moss_endpoint(opts.moss_endpoint, wav_path, opts)
    return _call_moss_local(moss, wav_path, opts)


def _load_moss_model(moss: Dict[str, Any], opts: RunOptions):
    """Load the MOSS model + processor once (reused across audio chunks)."""
    from moss_transcribe_diarize.inference_utils import dtype_from_name
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = moss["resolve_device"]("auto")
    dtype = dtype_from_name("bf16" if device.type == "cuda" else "fp32")
    model = (
        AutoModelForCausalLM.from_pretrained(
            opts.model, trust_remote_code=True, dtype="auto"
        )
        .to(dtype=dtype)
        .to(device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(
        opts.model, trust_remote_code=True, fix_mistral_regex=True
    )
    return model, processor, device, dtype


def _moss_prompt(opts: RunOptions, default_prompt: str) -> str:
    """
    Effective transcription prompt for MOSS.

    Speaker-count constraints are intentionally NOT injected here. MOSS is
    tightly coupled to its default prompt's ``[start][Sxx]text[end]`` output
    format: any appended "use only N speakers" instruction makes the model
    drift into a different format (observed: ``[S01] clause, [S01] clause``
    with no start/end timestamps), which the strict transcript parser then
    discards entirely (0 segments). When a fixed speaker count is required,
    the backend instead fuses MOSS ASR output with pyannote diarization (see
    :func:`_fuse_with_pyannote`) so the count is enforced acoustically rather
    than via the prompt.
    """
    return default_prompt


def _generate_moss(moss, model, processor, device, dtype, wav_path, opts):
    """Run one MOSS transcription pass on ``wav_path`` (a single audio chunk)."""
    prompt = _moss_prompt(opts, moss["default_prompt"])
    messages = moss["build_transcription_messages"](str(wav_path), prompt=prompt)
    audio_seconds = audio.wav_duration_seconds(wav_path)
    max_new_tokens = _moss_max_new_tokens(audio_seconds)
    out = moss["generate_transcription"](
        model,
        processor,
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        device=device,
        dtype=dtype,
    )
    return moss["parse_transcript"](out["text"])


def _call_moss_local(moss: Dict[str, Any], wav_path: Path, opts: RunOptions) -> List[Any]:
    model, processor, device, dtype = _load_moss_model(moss, opts)
    return _generate_moss(moss, model, processor, device, dtype, wav_path, opts)


def _run_moss_chunked(moss: Dict[str, Any], wav_path: Path, opts: RunOptions) -> List[Dict]:
    """
    Transcribe long audio by splitting it into overlapping windows, running MOSS
    on each, then merging: timestamps are offset to absolute time, the overlap
    is de-duplicated, and speaker labels are reconciled across chunk boundaries
    using the shared overlap window so the same speaker keeps one label.
    """
    chunk = float(opts.moss_chunk_seconds or DEFAULT_CHUNK_SECONDS)
    overlap = float(opts.moss_chunk_overlap or DEFAULT_CHUNK_OVERLAP)
    if opts.moss_chunk_seconds and opts.moss_chunk_seconds > _CHUNK_WARN_SECONDS:
        logging.warning(
            "moss_chunk_seconds=%s exceeds the ~%ss point where MOSS has been "
            "observed to emit an early EOS; consider a smaller window.",
            opts.moss_chunk_seconds, int(_CHUNK_WARN_SECONDS),
        )
    total = audio.wav_duration_seconds(wav_path)
    bounds = _chunk_boundaries(total, chunk, overlap)
    if len(bounds) <= 1:
        return _call_moss(moss, wav_path, opts)

    use_endpoint = bool(opts.moss_endpoint)
    local_model = None if use_endpoint else _load_moss_model(moss, opts)

    merged: List[Dict] = []
    prev_full: Optional[List[Dict]] = None
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for idx, (cstart, cend) in enumerate(bounds):
            seg_wav = tmp / f"chunk_{idx:03d}.wav"
            audio.extract_wav_segment(wav_path, seg_wav, cstart, cend)
            if local_model is not None:
                model, processor, device, dtype = local_model
                raw = _generate_moss(moss, model, processor, device, dtype, seg_wav, opts)
            else:
                raw = _call_moss_endpoint(opts.moss_endpoint, seg_wav, opts)
            chunk_segs: List[Dict] = []
            for j, s in enumerate(raw):
                m = _map_moss_segment(j, s)
                m["start"] += cstart
                m["end"] += cstart
                chunk_segs.append(m)
            is_last = idx == len(bounds) - 1
            if prev_full is not None and chunk_segs:
                prev_ov = [s for s in prev_full if s["start"] >= cstart]
                cur_ov = [s for s in chunk_segs if s["start"] < cstart + overlap]
                mapping = _reconcile_speaker_map(prev_ov, cur_ov)
                for s in chunk_segs:
                    s["speaker"] = mapping.get(s["speaker"], s["speaker"])
            if is_last:
                kept = chunk_segs
            else:
                kept = [s for s in chunk_segs if s["start"] < cend - overlap]
            merged.extend(kept)
            prev_full = chunk_segs
    return merged


def _call_moss_endpoint(endpoint: str, wav_path: Path, opts: RunOptions) -> List[Any]:
    import requests

    url = endpoint.rstrip("/") + "/v1/audio/transcriptions"
    with open(wav_path, "rb") as fh:
        resp = requests.post(
            url,
            data={"model": opts.model, "response_format": "verbose_json"},
            files={"file": (wav_path.name, fh, "audio/wav")},
            timeout=600,
        )
    resp.raise_for_status()
    segments = resp.json().get("segments", [])
    if not any(seg.get("speaker") for seg in segments):
        logging.warning(
            "MOSS endpoint response is missing per-segment 'speaker' labels; "
            "falling back to per-turn ids. Verify the served schema."
        )
    return segments


def _fuse_with_pyannote(
    segments: List[Dict[str, Any]], wav_path: Path, opts: RunOptions
) -> List[Dict[str, Any]]:
    """
    Reassign speaker labels to MOSS ASR segments using pyannote diarization.

    MOSS over-segments on code-switching audio (a language switch re-opens a
    ``[Sxx]`` label), so a 2-person conversation can fragment into 3-4 labels.
    pyannote is language-agnostic and reliably produces the requested speaker
    count, so we keep MOSS's (better) Fr/En transcription and take only the
    speaker assignment from pyannote via timestamp overlap. The original MOSS
    label is preserved in ``moss_speaker`` for comparison.
    """
    from .. import diarization, speakers

    if not opts.hf_token:
        fatal(
            "--moss-speakers requires a Hugging Face token with access to "
            "pyannote/speaker-diarization-3.1 (gated). Set HF_TOKEN in the "
            "environment or pass --hf-token, and accept the model license at "
            "https://hf.co/pyannote/speaker-diarization-3.1 first."
        )

    num_speakers = int(opts.moss_speakers)
    diar_kwargs = _build_diar_kwargs(num_speakers, None, None)
    pipeline = diarization.load_pyannote(opts.hf_token)
    diarization.send_pipeline_to_device(pipeline, diarization.resolve_device(opts.diar_device))
    diar = diarization.run_diarization(pipeline, wav_path, diar_kwargs)

    for seg in segments:
        moss_label = seg.get("speaker")
        seg["speaker"] = speakers.best_speaker(diar, seg["start"], seg["end"])
        seg["moss_speaker"] = moss_label
    return segments


# ---------------------------------------------------------------------------
# Token-free fallback: speaker clustering with a public (non-gated) WavLM
# speaker-verification embedding model. Used when pyannote is unavailable
# (e.g. no Hugging Face token with access to the gated pyannote pipeline), so
# --moss-speakers still produces the requested speaker count everywhere.
# ---------------------------------------------------------------------------

_WAVLM_MODEL = None
_WAVLM_FE = None


def _load_wavlm():
    """Lazily load the public WavLM speaker-verification model (no HF token)."""
    global _WAVLM_MODEL, _WAVLM_FE
    if _WAVLM_MODEL is None:
        from transformers import WavLMForXVector, AutoFeatureExtractor

        name = "microsoft/wavlm-base-plus-sv"
        logging.info("Loading WavLM speaker-embedding model %s ...", name)
        _WAVLM_MODEL = WavLMForXVector.from_pretrained(name).eval()
        _WAVLM_FE = AutoFeatureExtractor.from_pretrained(name)
    return _WAVLM_MODEL, _WAVLM_FE


def _wavlm_embedding(model, fe, waveform_1d, sr: int) -> "Any":
    """Return an L2-normalized 512-d speaker embedding for a 16k mono waveform."""
    import torch

    inp = fe(waveform_1d.numpy(), sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        emb = model(**inp).embeddings
    return torch.nn.functional.normalize(emb, dim=-1).squeeze(0).cpu().numpy()


def _cluster_speakers(
    segments: List[Dict[str, Any]], wav_path: Path, num_speakers: int
) -> List[Dict[str, Any]]:
    """
    Reassign speaker labels to MOSS segments via WavLM embeddings + clustering.

    MOSS over-segments on code-switching audio, so consecutive same-MOSS-label
    segments are merged into turns (longer audio -> more robust embeddings),
    each turn is embedded, and the turns are clustered into ``num_speakers``
    groups. The original MOSS label is preserved in ``moss_speaker``.
    """
    import numpy as np
    import torch
    import torchaudio
    from sklearn.cluster import AgglomerativeClustering

    wav, sr = torchaudio.load(str(wav_path))
    if wav.size(0) > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000

    model, fe = _load_wavlm()

    # Merge consecutive same-MOSS-label segments into turns.
    turns: List[Dict[str, Any]] = []
    for seg in segments:
        lab = seg["speaker"]
        if turns and turns[-1]["moss_label"] == lab:
            turns[-1]["end"] = seg["end"]
            turns[-1]["segs"].append(seg)
        else:
            turns.append(
                {"moss_label": lab, "start": seg["start"], "end": seg["end"], "segs": [seg]}
            )

    min_len = int(0.5 * sr)
    embs = []
    for t in turns:
        s = max(0, int(t["start"] * sr))
        e = min(wav.size(1), max(int(t["end"] * sr), s + min_len))
        clip = wav[:, s:e]
        if clip.size(1) < min_len:
            clip = torch.nn.functional.pad(clip, (0, min_len - clip.size(1)))
        embs.append(_wavlm_embedding(model, fe, clip.squeeze(0), sr))
    embs = np.stack(embs)

    if len(turns) <= num_speakers:
        assigned = list(range(len(turns)))
    else:
        clust = AgglomerativeClustering(
            n_clusters=num_speakers, metric="cosine", linkage="average"
        )
        assigned = clust.fit_predict(embs)

    for t, c in zip(turns, assigned):
        spk = f"SPEAKER_{int(c):02d}"
        for seg in t["segs"]:
            seg["moss_speaker"] = seg.get("speaker")
            seg["speaker"] = spk
    logging.info(
        "WavLM clustering: %d MOSS turns -> %d speakers (requested %d).",
        len(turns), len(set(assigned)),
        num_speakers,
    )
    return segments


def _enforce_speaker_count(
    segments: List[Dict[str, Any]], wav_path: Path, opts: RunOptions
) -> tuple[List[Dict[str, Any]], str]:
    """
    Enforce ``opts.moss_speakers`` speaker labels on MOSS ASR segments.

    Prefers pyannote diarization (best quality, language-agnostic) when an HF
    token with gated access is available; otherwise falls back to the token-free
    WavLM clustering path. Returns the relabeled segments and the provider name.
    """
    num = int(opts.moss_speakers)
    if opts.hf_token:
        try:
            return _fuse_with_pyannote(segments, wav_path, opts), (
                "pyannote/speaker-diarization-3.1"
            )
        except Exception as exc:  # pragma: no cover - depends on env
            logging.warning(
                "pyannote diarization failed (%s); falling back to token-free "
                "WavLM speaker clustering for --moss-speakers.",
                exc,
            )
    return _cluster_speakers(segments, wav_path, num), (
        "microsoft/wavlm-base-plus-sv (clustering)"
    )


class MossBackend:
    """Joint MOSS-Transcribe-Diarize backend."""

    name = "moss"

    def run(self, wav_path: Path, opts: RunOptions) -> BackendResult:
        from .base import maybe_disable_cudnn_blackwell

        maybe_disable_cudnn_blackwell()
        moss = _import_moss()
        total = audio.wav_duration_seconds(wav_path)
        chunk = float(opts.moss_chunk_seconds or DEFAULT_CHUNK_SECONDS)
        overlap = float(opts.moss_chunk_overlap or DEFAULT_CHUNK_OVERLAP)
        use_chunking = (opts.moss_chunk_seconds != 0) and (total > chunk)

        if use_chunking:
            raw_segments = _run_moss_chunked(moss, wav_path, opts)
            bounds = _chunk_boundaries(total, chunk, overlap)
        else:
            raw_segments = _call_moss(moss, wav_path, opts)
            bounds = [(0.0, total)]

        enriched = [_map_moss_segment(i, s) for i, s in enumerate(raw_segments)]

        fused = bool(opts.moss_speakers and opts.moss_speakers >= 1)
        fusion_provider = None
        if fused:
            # MOSS ASR with its native prompt keeps the correct output format;
            # the requested speaker count is enforced acoustically (pyannote
            # when a gated HF token is available, otherwise token-free WavLM
            # clustering) instead of via a prompt constraint that would break
            # MOSS's [start][Sxx]text[end] parser.
            enriched, fusion_provider = _enforce_speaker_count(enriched, wav_path, opts)

        fingerprint = whisper_infer.fingerprint_file(wav_path)

        metadata: Dict[str, Any] = {
            "backend": "moss",
            "moss_model": opts.model,
            "moss_endpoint": opts.moss_endpoint,
            "num_speakers_param": opts.num_speakers,
            "min_speakers_param": opts.min_speakers,
            "max_speakers_param": opts.max_speakers,
            "moss_speakers_param": opts.moss_speakers,
            "interactive_speakers": opts.interactive_speakers,
            "language": opts.language,
            "moss_chunking": {
                "enabled": use_chunking,
                "chunk_seconds": chunk if use_chunking else None,
                "overlap_seconds": overlap if use_chunking else None,
                "audio_seconds": total,
                "num_chunks": len(bounds),
            },
            "moss_speaker_fusion": {
                "enabled": fused,
                "target_speakers": opts.moss_speakers if fused else None,
                "fusion_provider": fusion_provider,
            },
            "note": (
                "MOSS auto-detects language per turn; --language is not forwarded "
                "to the model (required for Fr/En turn-level code-switching). When "
                "--moss-speakers is set, speaker labels are reassigned from pyannote "
                "diarization (preserving MOSS's transcription and timestamps); the "
                "original MOSS label is kept in each segment's 'moss_speaker' field."
            ),
        }
        return BackendResult(
            segments=enriched,
            metadata=metadata,
            diarization=None,
            raw=None,
            audio_fingerprint=fingerprint,
        )


def export_moss_cache(
    segments: List[Dict[str, Any]],
    wav_path: Path,
    out_dir: Path,
    base_name: str,
    model: str,
    fingerprint: str,
    source_path: Optional[Path] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Write a MOSS cache file (JSON + copied WAV) compatible with the ``export``
    subcommand, which reads ``segments`` and ``metadata`` keys.
    """
    model_tag = whisper_infer.safe_tag(model)
    fp_tag = fingerprint[:12]
    json_path = out_dir / f"{base_name}.{model_tag}.{fp_tag}.moss.json"
    audio_path = out_dir / f"{base_name}.{model_tag}.{fp_tag}.audio.wav"

    shutil.copy2(wav_path, audio_path)

    payload: Dict[str, Any] = {
        "metadata": {
            "moss_model": model,
            "audio_fingerprint_sha256": fingerprint,
            "cached_audio": str(audio_path),
        },
        "segments": segments,
    }
    if source_path is not None:
        payload["metadata"]["input_file"] = str(source_path)
    if extra_metadata:
        payload["metadata"].update(extra_metadata)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    logging.info(
        "Cached MOSS output and audio: %s , %s", json_path.name, audio_path.name
    )
    return json_path
