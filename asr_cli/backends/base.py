"""
Backend abstraction for the ``full`` pipeline.

A backend collapses the transcribe + diarize stages into a single ``run`` call.
The Whisper+pyannote pipeline and MOSS-Transcribe-Diarize both implement the
same :class:`Backend` contract so the CLI can switch between them with a flag.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from ..utils import fatal


@dataclass
class RunOptions:
    """Inputs a backend needs to run a transcription + diarization pass."""

    model: str
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    language: Optional[str] = None
    hf_token: Optional[str] = None
    interactive_speakers: bool = False
    whisper_device: str = "auto"
    diar_device: str = "auto"
    moss_endpoint: Optional[str] = None
    moss_chunk_seconds: Optional[float] = None
    moss_chunk_overlap: Optional[float] = None
    moss_speakers: Optional[int] = None


@dataclass
class BackendResult:
    """Normalized output of a backend ``run`` call."""

    segments: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    diarization: Optional[Any] = None
    raw: Optional[Dict[str, Any]] = None
    audio_fingerprint: str = ""


class Backend(Protocol):
    """Contract implemented by every ASR backend."""

    name: str

    def run(self, wav_path: Path, opts: RunOptions) -> BackendResult:
        ...


def maybe_disable_cudnn_blackwell() -> None:
    """
    On NVIDIA Blackwell GPUs (compute capability >= 12) cuDNN 9.x can fail to
    finalize its conv backend (CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH), which
    aborts the torch conv1d used by the Whisper/MOSS audio feature extractors.
    Disable cuDNN there so the aten/CUDA conv backend runs instead (correct
    output, marginally slower; the LLM/attention paths use cuBLAS, not cuDNN).
    """
    import logging
    import torch

    if not torch.cuda.is_available():
        return
    if torch.cuda.get_device_capability(0)[0] >= 12:
        torch.backends.cudnn.enabled = False
        logging.info("cuDNN disabled (Blackwell detected); using aten CUDA conv backend.")


def _build_diar_kwargs(
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> Dict:
    """
    Build the pyannote diarization argument dict, validating the speaker count
    constraints exactly as the original CLI did. Exits the process on conflicts.
    """
    if num_speakers is not None:
        if min_speakers is not None or max_speakers is not None:
            fatal("Use either --num-speakers or min/max, not both.")
        if num_speakers < 1:
            fatal("--num-speakers must be >= 1.")
        return {"num_speakers": int(num_speakers)}

    kwargs: Dict = {}
    if min_speakers is not None:
        if min_speakers < 1:
            fatal("--min-speakers must be >= 1.")
        kwargs["min_speakers"] = int(min_speakers)
    if max_speakers is not None:
        if max_speakers < 1:
            fatal("--max-speakers must be >= 1.")
        kwargs["max_speakers"] = int(max_speakers)
    if (
        "min_speakers" in kwargs
        and "max_speakers" in kwargs
        and kwargs["min_speakers"] > kwargs["max_speakers"]
    ):
        fatal("--min-speakers cannot be greater than --max-speakers.")
    return kwargs
