"""
Whisper (transcribe) + pyannote (diarize) backend.

This is the original ``asr-mps`` pipeline, preserved unchanged in behavior but
wrapped behind the :class:`~asr_cli.backends.base.Backend` contract so the CLI
can select it alongside the MOSS backend.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from .base import Backend, BackendResult, RunOptions, _build_diar_kwargs
from .. import audio, diarization, speakers, whisper_infer
from ..utils import format_duration


class WhisperBackend:
    """Whisper transcription paired with pyannote diarization."""

    name = "whisper"

    def run(self, wav_path: Path, opts: RunOptions) -> BackendResult:
        from .base import maybe_disable_cudnn_blackwell

        maybe_disable_cudnn_blackwell()
        diar_kwargs = _build_diar_kwargs(
            opts.num_speakers, opts.min_speakers, opts.max_speakers
        )
        whisper_dev = whisper_infer.resolve_device(opts.whisper_device)
        diar_dev = diarization.resolve_device(opts.diar_device)

        w_model = whisper_infer.load_whisper(opts.model, whisper_dev)
        audio_seconds = audio.wav_duration_seconds(wav_path)
        eta_seconds = whisper_infer.estimate_transcription_seconds(
            opts.model, whisper_dev, audio_seconds
        )
        if eta_seconds is not None:
            logging.info(
                "Estimated Whisper time: ~%s (audio %s, model %s on %s)",
                format_duration(eta_seconds),
                format_duration(audio_seconds),
                opts.model,
                whisper_dev,
            )
        wres = whisper_infer.run_whisper(w_model, wav_path, opts.language)
        w_segments = wres.get("segments", [])

        pipeline = diarization.load_pyannote(opts.hf_token)
        diarization.send_pipeline_to_device(pipeline, diar_dev)
        diar = diarization.run_diarization(pipeline, wav_path, diar_kwargs)

        enriched = speakers.attach_speakers_to_segments(w_segments, diar)
        fingerprint = whisper_infer.fingerprint_file(wav_path)

        metadata: Dict[str, Any] = {
            "whisper_model": opts.model,
            "whisper_device": str(whisper_dev),
            "diarization_model": "pyannote/speaker-diarization-3.1",
            "diar_device": str(diar_dev),
            "num_speakers_param": diar_kwargs.get("num_speakers"),
            "min_speakers_param": diar_kwargs.get("min_speakers"),
            "max_speakers_param": diar_kwargs.get("max_speakers"),
            "interactive_speakers": opts.interactive_speakers,
            "language": opts.language,
        }
        return BackendResult(
            segments=enriched,
            metadata=metadata,
            diarization=diar,
            raw=wres,
            audio_fingerprint=fingerprint,
        )
