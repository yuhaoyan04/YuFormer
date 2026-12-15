"""YuFormer RL data contracts and diagnostics."""

__all__ = ["audit_rollouts"]


def __getattr__(name):
    if name == "audit_rollouts":
        from .diagnostics import audit_rollouts
        globals()[name] = audit_rollouts
        return audit_rollouts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
