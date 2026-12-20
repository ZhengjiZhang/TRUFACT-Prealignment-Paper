"""Backend failures which permit retrying candidate scoring on the CPU."""


class ScoringBackendError(RuntimeError):
    """Unavailable CUDA runtime/driver/resources; not an alignment or input error."""
