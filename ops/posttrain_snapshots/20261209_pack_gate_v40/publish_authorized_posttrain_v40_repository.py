"""Publish the qualified posttrain change without replaying a PT review event."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    root=args.root.resolve(strict=True);os.chdir(root)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','GIT_TERMINAL_PROMPT':'0',
         'MPLCONFIGDIR':'/tmp/yuformer-report-matplotlib'}
    def run(command):
        p=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=180)
        if p.returncode:raise RuntimeError(f'{command[0]} exit{p.returncode}: {p.stderr[-2000:]} {p.stdout[-1200:]}')
        return p.stdout.strip(),p.stderr.strip()
    def changed_paths():
        return {path for command in [['git','diff','HEAD','--name-only','-z'],['git','ls-files','--others','--exclude-standard','-z']]
                for path in run(command)[0].split('\0') if path}
    sys.path.insert(0,str(root/'tools'))
    from maintain_pretrain_repository import validate_paths
    canonical_path=root/'data/health/repository-publication-20261123.json'
    state=json.loads(canonical_path.read_text());expected=state['remote_verified_commit']
    assert run(['git','symbolic-ref','--short','HEAD'])[0]=='main'
    assert run(['git','rev-parse','HEAD'])[0]==expected
    gh=os.environ['YUFORMER_GH_CLI']
    assert run([gh,'api','user','--jq','.login'])[0]=='yuhaoyan04'
    url=run(['git','remote','get-url','--push','origin'])[0]
    assert url=='https://github.com/yuhaoyan04/YuFormer.git'
    assert run(['git','ls-remote',url,'refs/heads/main'])[0].split()[0]==expected
    extra=changed_paths();assert extra
    protected=json.loads((root/'data/repository_maintenance/20261123-protected-before-cleanup.json').read_text())
    validate_paths(extra,extra,root,protected)
    run([sys.executable,'tools/export_pretrain_report.py'])
    run(['/usr/bin/python','tools/plot_pretrain_metrics.py'])
    paths=changed_paths();validate_paths(paths,extra,root,protected)
    for path in paths:
        if path.endswith('.json'):json.loads((root/path).read_text())
    run(['git','add','--',*sorted(paths)])
    audit=json.loads(run([sys.executable,'tools/audit_repository.py'])[0]);assert not audit['failures']
    print(json.dumps({'audit':audit['status'],'changed_files':len(paths),'event':'qualified_posttrain_v40_no_new_PT_review'}),flush=True)
    assert not run(['git','diff','--name-only'])[0]
    assert run(['git','rev-parse','HEAD'])[0]==expected
    assert run(['git','ls-remote',url,'refs/heads/main'])[0].split()[0]==expected
    print(run(['git','-c','user.name=yuhaoyan04','-c','user.email=yuhaoyan04@users.noreply.github.com',
        'commit','-m','Harden SFT review gates and qualify RL sampling diagnostics'])[0],flush=True)
    head=run(['git','rev-parse','HEAD'])[0]
    assert not run(['git','status','--porcelain'])[0]
    stdout,stderr=run(['git','-c','pack.threads=2','push','origin','main'])
    assert run(['git','ls-remote',url,'refs/heads/main'])[0].split()[0]==head
    state['published_commits'].append(head)
    state.update(status='REMOTE_MAIN_VERIFIED_WITH_POSTTRAIN_UPDATE',latest_posttrain_commit=head,
        remote_verified_commit=head,updated_at=datetime.now(timezone.utc).isoformat(),push_returncode=0,
        push_stdout=stdout,push_stderr=stderr)
    # Keep published_reviews unchanged: this event adds no PT observation.
    canonical_path.write_text(json.dumps(state,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':state['status'],'remote_verified_commit':head,'worktree':'CLEAN'}))
if __name__=='__main__':main()
