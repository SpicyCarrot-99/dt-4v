"""Common types, normalized coordinates, and fast imaging utilities."""


class FlowLaunchError(RuntimeError):
    """A declared flow launch was not acknowledged; no flow steps may run."""
