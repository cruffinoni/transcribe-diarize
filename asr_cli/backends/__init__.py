"""
Backend registry for the ``full`` pipeline.

The default Whisper+pyannote backend has no external MOSS dependency; the MOSS
backend imports its package lazily, so selecting ``--backend whisper`` never
triggers a MOSS import.
"""

from .base import Backend, BackendResult, RunOptions
from .moss_backend import MossBackend, export_moss_cache, probe_moss_available
from .whisper_backend import WhisperBackend

_BACKENDS = {
    "whisper": WhisperBackend,
    "moss": MossBackend,
}


def get_backend(name: str) -> Backend:
    """Return a backend instance by name, exiting on an unknown name."""
    try:
        cls = _BACKENDS[name]
    except KeyError:
        from ..utils import fatal

        fatal(
            f"Unknown backend '{name}'. Valid backends: "
            f"{', '.join(sorted(_BACKENDS))}."
        )
    return cls()


__all__ = [
    "Backend",
    "BackendResult",
    "RunOptions",
    "MossBackend",
    "WhisperBackend",
    "get_backend",
    "probe_moss_available",
    "export_moss_cache",
]
