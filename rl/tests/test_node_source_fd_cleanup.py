import errno
import os
from pathlib import Path
import unittest
from unittest import mock
from yuformer_rl_ext import rl_production_launcher as launcher
COMMON=Path(__file__).resolve().parents[2]/'posttrain-control/src'

class RootNodeSourceFDCleanupTests(unittest.TestCase):
    def _failure_is_closed(self, nth):
        real_open,real_fstat=os.open,os.fstat
        opened=[];calls=0;leaked=[]
        def record_open(*args,**kwargs):
            fd=real_open(*args,**kwargs);opened.append(fd);return fd
        def fail_fstat(fd):
            nonlocal calls
            calls+=1
            if calls==nth:
                raise OSError(errno.EIO,'owned synthetic fstat failure')
            return real_fstat(fd)
        try:
            with mock.patch.object(launcher.os,'open',side_effect=record_open), \
                 mock.patch.object(launcher.os,'fstat',side_effect=fail_fstat):
                with self.assertRaises(OSError):
                    launcher._node_control_identity(str(COMMON))
            self.assertGreaterEqual(calls,nth)
            for fd in opened:
                try:real_fstat(fd)
                except OSError as exc:self.assertEqual(exc.errno,errno.EBADF)
                else:leaked.append(fd)
        finally:
            for fd in opened:
                try:real_fstat(fd)
                except OSError:pass
                else:os.close(fd)
        self.assertEqual(leaked,[],'opened directory FDs leaked after fstat failure')
    def test_root_directory_fstat_failure_closes_actual_fd(self):
        self._failure_is_closed(1)
    def test_ancestor_directory_fstat_failure_closes_actual_fd(self):
        self._failure_is_closed(2)
