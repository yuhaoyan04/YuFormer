import hashlib
import io
import importlib.util
import json
from pathlib import Path
import urllib.request

import pytest

spec=importlib.util.spec_from_file_location('posttrain_download',Path(__file__).resolve().parents[1]/'scripts/download_posttrain_sources.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_auth_is_sent_only_to_hf_and_removed_on_cross_origin_redirect(monkeypatch):
    seen=[]
    class Opener:
        def open(self,request,timeout):seen.append(request);return object()
    monkeypatch.setattr(module,'access_token',lambda:'local-auth-test-sentinel')
    monkeypatch.setattr(module.urllib.request,'build_opener',lambda *a:Opener())
    module.request('https://huggingface.co/datasets/a/resolve/pin/file')
    assert seen[-1].get_header('Authorization')=='Bearer local-auth-test-sentinel'
    module.request('https://huggingface.co.other.example/file')
    assert not seen[-1].has_header('Authorization')
    req=urllib.request.Request('https://huggingface.co/file',headers={'Authorization':'Bearer local-auth-test-sentinel','Range':'bytes=2-'})
    handler=module.SafeRedirectHandler()
    redirected=handler.redirect_request(req,None,302,'',{},'https://cdn.example/file')
    assert not redirected.has_header('Authorization') and redirected.get_header('Range')=='bytes=2-'
    with pytest.raises(ValueError,match='HTTPS'):handler.redirect_request(req,None,302,'',{},'http://cdn.example/file')


def test_same_size_non_lfs_cached_corruption_cannot_reuse_verified_receipt(tmp_path):
    entry={'source_id':'fixture','revision':'a'*40,'file':'data.json','bytes':4,'sha256':None}
    path=tmp_path/'raw/fixture'/entry['revision']/entry['file'];path.parent.mkdir(parents=True);path.write_bytes(b'good')
    receipt=path.with_name(path.name+'.receipt.json')
    receipt.write_text(json.dumps({'status':'VERIFIED_DOWNLOAD','source_id':'fixture','revision':'a'*40,'actual_sha256':hashlib.sha256(b'good').hexdigest()}))
    assert module.acquire(tmp_path,entry)['status']=='VERIFIED_DOWNLOAD'
    path.write_bytes(b'evil')
    with pytest.raises(ValueError,match='identity mismatch'):module.acquire(tmp_path,entry)


def test_corrupt_complete_partial_is_quarantined_then_redownloaded(tmp_path,monkeypatch):
    entry={'source_id':'fixture','repo':'test/dataset','revision':'a'*40,'file':'data.bin','bytes':4,
        'sha256':hashlib.sha256(b'good').hexdigest()}
    path=tmp_path/'raw/fixture'/entry['revision']/entry['file'];path.parent.mkdir(parents=True)
    partial=path.with_name(path.name+'.partial');partial.write_bytes(b'evil')
    class Response(io.BytesIO):status=200;headers={}
    calls=[]
    def request(*args,**kwargs):calls.append(1);return Response(b'good')
    monkeypatch.setattr(module,'request',request);monkeypatch.setattr(module.time,'sleep',lambda _:None)
    result=module.acquire(tmp_path,entry)
    assert result['status']=='VERIFIED_DOWNLOAD' and path.read_bytes()==b'good' and len(calls)==1
    rejected=list(path.parent.glob('*.rejected-*.receipt.json'))
    assert len(rejected)==1 and json.loads(rejected[0].read_text())['status']=='REJECTED_PARTIAL_NEVER_PROMOTED'
