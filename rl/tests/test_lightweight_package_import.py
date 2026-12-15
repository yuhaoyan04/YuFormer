"""Standalone data graders must remain usable within the stdlib memory budget."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_integer_verifier_runs_without_torch_under_128_mib():
    source=Path(__file__).resolve().parents[1]/'src'
    script='''import sys,resource
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20))
sys.path.insert(0,sys.argv[1])
import yuformer_rl
from yuformer_rl.verifiers import grade_integer
assert 'torch' not in sys.modules
assert grade_integer('42','42')['reward']==1.0
assert 'torch' not in sys.modules
'''
    result=subprocess.run([sys.executable,'-I','-c',script,str(source)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
        capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stderr


def test_lazy_public_auditor_preserves_function_identity_and_attribute_errors():
    import yuformer_rl
    from yuformer_rl import audit_rollouts
    from yuformer_rl.diagnostics import audit_rollouts as actual
    assert audit_rollouts is actual
    assert yuformer_rl.audit_rollouts is actual
    try:yuformer_rl.unrecognized_attribute
    except AttributeError:pass
    else:raise AssertionError('unknown package attribute was accepted')
