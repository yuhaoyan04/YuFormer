#!/usr/bin/env python3
"""Bounded, restartable acquisition of explicitly pinned public data assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    os.replace(temp, path)


def request(url, **kwargs):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        'User-Agent':'YuFormer-posttrain-reproducible-download', **kwargs}), timeout=90)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while data := handle.read(1 << 20): h.update(data)
    return h.hexdigest()


def acquire(root, entry):
    target = root/'raw'/entry['source_id']/entry['revision']/entry['file']
    if target.is_symlink(): raise ValueError('unexpected source symlink')
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_name(target.name+'.receipt.json')
    if target.exists():
        sha = digest(target)
        if target.stat().st_size == entry['bytes'] and (not entry['sha256'] or sha == entry['sha256']):
            if receipt.exists(): return json.loads(receipt.read_text())
        else: raise ValueError('existing final asset does not match pinned source: '+str(target))
    partial = target.with_name(target.name+'.partial')
    for attempt in range(6):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            if start > entry['bytes']: raise ValueError('partial asset exceeds source size')
            if start < entry['bytes']:
                url = f"https://huggingface.co/datasets/{entry['repo']}/resolve/{entry['revision']}/{entry['file']}?download=true"
                with request(url, **({'Range':f'bytes={start}-'} if start else {})) as response:
                    if start and response.status != 206: start = 0
                    if start and not response.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                        raise ValueError('server returned incorrect resume range')
                    with partial.open('ab' if start else 'wb') as handle:
                        began, transferred = time.monotonic(), 0
                        while block := response.read(1 << 20):
                            handle.write(block); transferred += len(block)
                            if handle.tell() > entry['bytes']: raise ValueError('response exceeds declared source bytes')
                            delay = transferred/(8 << 20)-(time.monotonic()-began)
                            if delay > 0: time.sleep(delay)
            if partial.stat().st_size != entry['bytes']: raise ValueError('incomplete source asset')
            sha = digest(partial)
            if entry['sha256'] and sha != entry['sha256']: raise ValueError('LFS SHA256 mismatch')
            if not entry['sha256']:
                h = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
                with partial.open('rb') as handle:
                    while block := handle.read(1 << 20): h.update(block)
                if h.hexdigest() != entry['blob_id']: raise ValueError('Git source blob SHA1 mismatch')
            os.replace(partial, target)
            result = {**entry, 'status':'VERIFIED_DOWNLOAD', 'actual_sha256':sha,
                'path':str(target), 'checked_at':datetime.now(timezone.utc).isoformat()}
            atomic(receipt, result)
            return result
        except (OSError, ValueError) as exc:
            if attempt == 5: raise RuntimeError(f"{entry['source_id']}/{entry['file']}: {exc}") from exc
            time.sleep(min(30, 2**attempt))


def main(args):
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out/'source_assets.lock.json'
    if lock.exists():
        manifest = json.loads(lock.read_text())
        if manifest['config_sha256'] != digest(args.config): raise ValueError('source config changed since acquisition')
    else:
        files, snapshots = [], {}
        for source in config['sources']:
            with request(f"https://huggingface.co/api/datasets/{source['repo']}/revision/{source['revision']}?blobs=true") as response:
                metadata = json.load(response)
            if metadata['sha'] != source['revision']: raise ValueError('upstream revision mismatch')
            snapshots[source['id']] = metadata
            matches = [row for row in metadata['siblings'] if any(fnmatch.fnmatch(row['rfilename'], p) for p in source['patterns'])]
            if not matches: raise ValueError('source patterns selected no assets: '+source['id'])
            docs = [row for row in metadata['siblings'] if row['rfilename'] in ['README.md','LICENSE','LICENSE.md','LICENSE.txt']]
            for row in matches+docs:
                name = row['rfilename']
                if Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError('unsafe remote path')
                files.append({'source_id':source['id'],'repo':source['repo'],'revision':source['revision'],
                    'file':name,'bytes':row['size'],'sha256':(row.get('lfs') or {}).get('sha256'),
                    'blob_id':row['blobId'],'license':source['license'],'use':source['use'],
                    'kind':'data' if row in matches else 'provenance'})
        if sum(row['bytes'] for row in files) > config['max_total_bytes']: raise ValueError('download size exceeds explicit budget')
        manifest = {'schema_version':1,'status':'PINNED_CANDIDATE_ASSETS_NOT_TRAINING_RELEASE',
            'config_sha256':digest(args.config),'sources':config['sources'],'assets':files,
            'total_bytes':sum(row['bytes'] for row in files)}
        atomic(args.out/'upstream_metadata.json',snapshots)
        atomic(lock,manifest)
    status = {'status':'DOWNLOADING','completed':0,'total':len(manifest['assets']),
              'total_bytes':manifest['total_bytes'],'errors':[],'started_at':datetime.now(timezone.utc).isoformat()}
    def publish():
        status['updated_at'] = datetime.now(timezone.utc).isoformat(); atomic(args.out/'download_status.json',status)
    publish()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(acquire,args.out,row): row for row in manifest['assets']}
        for future in as_completed(pending):
            row = pending[future]
            try:
                future.result();status['completed'] += 1
            except Exception as exc:
                status['errors'].append({'source':row['source_id'],'file':row['file'],'error':str(exc)})
            publish()
    status['status'] = 'VERIFIED_ALL_DOWNLOADS' if status['completed'] == status['total'] and not status['errors'] else 'DOWNLOAD_INCOMPLETE'
    publish();print(json.dumps(status),flush=True)
    if status['errors']: raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
