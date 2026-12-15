"""Fail-closed setup tests with disposable helpers and a fixture-only chroot."""
import os
from pathlib import Path
import subprocess

import pytest
from yuformer_rl.python_sandbox import SETUP


def _helper(directory, name, body):
    path = directory / name
    path.write_text('#!/bin/sh\nset -eu\n' + body)
    path.chmod(0o755)


def _fixture(tmp_path, *, missing=(), findmnt_fail=False, tac_fail=False,
             remount_fail=False, report_rw=False, verify_fail=False):
    tools = tmp_path / 'tools'
    tools.mkdir()
    missing = set(missing)
    _helper(tools, 'cat', "case \"$1\" in */proc/sys/kernel/cap_last_cap) printf '40\\n' ;; *) exec /bin/cat \"$@\" ;; esac\n")
    _helper(tools, 'findmnt', 'if [ "$1" != -R ] && [ "${MOCK_VERIFY_FAIL:-0}" = 1 ]; then exit 11; fi\n\nif [ "${MOCK_FINDMNT_FAIL:-0}" = 1 ]; then exit 8; fi\nif [ "$1" = -R ]; then printf \'%s\\n%s/nested\\n\' "$6" "$6"; exit 0; fi\nif [ "${MOCK_REPORT_RW:-0}" = 1 ]; then printf \'rw,relatime\\n\'; else printf \'ro,relatime\\n\'; fi\n')
    _helper(tools, 'tac', 'if [ "${MOCK_TAC_FAIL:-0}" = 1 ]; then exit 9; fi\nvalue=""\nwhile IFS= read -r line; do\n value="${line}\n${value}"\ndone < "$1"\nprintf \'%s\' "$value"\n')
    _helper(tools, 'mount', """
case \" $* \" in
  *remount,bind,ro*) [ \"${MOCK_REMOUNT_FAIL:-0}\" != 1 ] || exit 10 ;;
esac
exit 0
""")
    _helper(tools, 'chroot', "printf 'launched\\n' > \"$MOCK_CHROOT_MARKER\"\n")
    _helper(tools, 'rm', 'exec /bin/rm "$@"\n')
    for name in missing:
        (tools / name).unlink(missing_ok=True)
    root = tmp_path / 'root'
    for name in ('usr', 'lib', 'lib64', 'work', 'tmp'):
        (root / name).mkdir(parents=True, exist_ok=True)
    marker = tmp_path / 'candidate-launched'
    env = {
        'PATH': str(tools), 'MOCK_CHROOT_MARKER': str(marker),
        'MOCK_FINDMNT_FAIL': str(int(findmnt_fail)),
        'MOCK_TAC_FAIL': str(int(tac_fail)),
        'MOCK_REMOUNT_FAIL': str(int(remount_fail)),
        'MOCK_REPORT_RW': str(int(report_rw)),
        'MOCK_VERIFY_FAIL': str(int(verify_fail)),
    }
    return root, marker, env


def _run_setup(root, env):
    return subprocess.run(['/bin/sh', '-c', SETUP, 'fence-test', str(root), '9'],
                          env=env, text=True, capture_output=True, timeout=5)


@pytest.mark.parametrize('kwargs,expected', [
    ({'missing': ('findmnt',)}, 'required setup helper missing: findmnt'),
    ({'missing': ('tac',)}, 'required setup helper missing: tac'),
    ({'findmnt_fail': True}, 'cannot enumerate recursive bind mounts'),
    ({'tac_fail': True}, 'cannot reverse recursive bind mount list'),
    ({'remount_fail': True}, 'read-only remount failed'),
    ({'report_rw': True}, 'remounted target is not read-only'),
    ({'verify_fail': True}, 'cannot verify remounted options'),
])
def test_any_setup_dependency_or_readonly_failure_prevents_chroot(tmp_path, kwargs, expected):
    root, marker, env = _fixture(tmp_path, **kwargs)
    result = _run_setup(root, env)
    assert result.returncode != 0
    assert expected in result.stderr, result.stderr
    assert not marker.exists(), result.stderr


def test_successful_mocked_enumeration_reaches_only_fixture_chroot(tmp_path):
    root, marker, env = _fixture(tmp_path)
    result = _run_setup(root, env)
    assert result.returncode == 0, result.stderr
    assert marker.read_text() == 'launched\n'
