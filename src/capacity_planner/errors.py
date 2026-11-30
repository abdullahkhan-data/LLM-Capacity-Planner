"""Exception types."""


class PlannerError(ValueError):
    """Raised for invalid inputs: unknown names, unsupported configs, bad parallelism."""
