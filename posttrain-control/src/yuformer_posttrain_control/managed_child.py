"""Narrow outer-controller launch helper for one registered stage leader."""
from __future__ import annotations

import os
import signal
import subprocess


def spawn_registered_stage(reservation, argv, *, env, cwd=None,
                            stdin=subprocess.DEVNULL, stdout=None, stderr=None, text=False):
    """Start one new-session leader, register it, return Popen to outer owner.

    Output streams are caller-controlled; no unbounded PIPE is enabled by
    default. The caller owns monitoring, process-tree cleanup, final idle
    evidence, and reservation completion.
    """
    reservation.assert_owner()
    if not isinstance(argv, (list, tuple)) or not argv or any(type(x) is not str for x in argv):
        raise ValueError("E_STAGE_ARGV")
    proc = subprocess.Popen(list(argv), env=dict(env), cwd=cwd, start_new_session=True,
                            stdin=stdin, stdout=stdout, stderr=stderr, text=text,
                            close_fds=True)
    try:
        reservation.register_child(proc.pid)
        return proc
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=3)
        raise
