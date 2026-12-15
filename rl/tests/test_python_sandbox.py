import os
from pathlib import Path
import tempfile
import unittest

from yuformer_rl.python_sandbox import run_python


class PythonSandboxTests(unittest.TestCase):
    def test_user_stderr_cannot_spoof_infrastructure_status(self):
        result=run_python("import sys;print('SANDBOX_SETUP_FAILURE:spoof',file=sys.stderr);sys.exit(99)")
        self.assertEqual(result['status'],'RUNTIME_ERROR',result)

    def test_runtime_is_read_only_and_output_is_bounded(self):
        probe = "import os\nfor path in ('/usr', '/lib', '/lib64', '/work'):\n assert os.statvfs(path).f_flag & os.ST_RDONLY, path\nassert not os.statvfs('/tmp').f_flag & os.ST_RDONLY\nprint('readonly')"
        result=run_python(probe)
        self.assertEqual(result['status'],'OK',result);self.assertIn('readonly',result['stdout'])
        result=run_python("print('x'*1000000)")
        self.assertLessEqual(len(result['stdout'].encode()),256*1024)
        self.assertNotEqual(result['status'],'INFRA_ERROR',result)

    def test_simple_stdin_program(self):
        result=run_python('a,b=map(int,input().split());print(a+b)','2 3\n')
        self.assertEqual(result['status'],'OK',result)
        self.assertEqual(result['stdout'],'5\n')

    def test_host_files_environment_and_network_not_exposed(self):
        with tempfile.TemporaryDirectory() as directory:
            marker=Path(directory)/'private';marker.write_text('secret')
            old=os.environ.get('YUFORMER_SANDBOX_SENTINEL');os.environ['YUFORMER_SANDBOX_SENTINEL']='not-forwarded'
            source=f'''import os,socket
assert 'YUFORMER_SANDBOX_SENTINEL' not in os.environ
assert not os.path.exists({str(marker)!r})
try:
    socket.socket()
except PermissionError:
    print('network-blocked')
else:
    raise AssertionError('socket unexpectedly available')
'''
            try:result=run_python(source)
            finally:
                if old is None:os.environ.pop('YUFORMER_SANDBOX_SENTINEL',None)
                else:os.environ['YUFORMER_SANDBOX_SENTINEL']=old
            self.assertEqual(result['status'],'OK',result)
            self.assertIn('network-blocked',result['stdout'])

    def test_fork_is_denied_and_infinite_loop_is_bounded(self):
        result=run_python("import os\ntry: os.fork()\nexcept PermissionError: print('fork-blocked')")
        self.assertEqual(result['status'],'OK',result);self.assertIn('fork-blocked',result['stdout'])
        result=run_python('while True: pass',wall_seconds=1)
        self.assertEqual(result['status'],'TIMEOUT',result)
