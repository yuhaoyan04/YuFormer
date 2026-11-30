#!/usr/bin/env python3
"""CPU-only descriptive quality analysis from admitted validation and log prefix."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'report/metrics'


def main():
    val_path = DEST/'pretrain_validation.csv'
    raw = val_path.read_bytes()
    rows = list(csv.DictReader(raw.decode().splitlines()))
    domains = ['academic', 'books', 'chinese', 'code', 'encyclopedia', 'math', 'multilingual', 'qa', 'web']
    for row in rows:
        for key in domains+['aggregate']: row[key] = float(row[key])
        row['step'], row['training_labels'] = int(row['step']), int(row['training_labels'])
        if abs(statistics.mean(row[d] for d in domains)-row['aggregate']) > 1e-6:
            raise ValueError('macro mismatch')
    log = ROOT/'report/logs/authorized-pretrain/full_pretrain.log'
    with log.open('rb') as handle:
        # Read one bounded immutable prefix; the log may continue to grow.
        size = log.stat().st_size
        if size > 128*1024**2: raise ValueError('unexpected log size')
        prefix = handle.read(size)
    text = re.sub(r'\x1b\[[0-9;]*m', '', prefix.decode(errors='strict'))
    number = r'([0-9.eE+\-]+|nan|inf)'
    pattern = re.compile(r'step:\s*(\d+)\s+loss:\s*'+number+r'\s+grad_norm:\s*'+number+
                         r'\s+memory:\s*'+number+r'GiB.*?tps:\s*([0-9,]+).*?mfu:\s*'+number+r'%')
    points = {}
    for match in pattern.finditer(text):
        step, loss, grad, memory, tps, mfu = match.groups()
        item = dict(step=int(step), labels=int(step)*4194304, loss=float(loss), grad_norm=float(grad),
                    memory_gib=float(memory), tps=int(tps.replace(',', '')), mfu=float(mfu))
        if not all(math.isfinite(item[k]) for k in ('loss', 'grad_norm', 'memory_gib', 'mfu')):
            raise ValueError('nonfinite logged metric')
        if int(step) in points:
            if any(points[int(step)][k] != item[k] for k in ('loss', 'grad_norm')):
                raise ValueError('rank disagreement in displayed loss/grad')
        else: points[int(step)] = item
    points = sorted(points.values(), key=lambda x:x['step'])
    stable = [p for p in points if p['step'] > 11921]
    recent = stable[-1000:]
    spike = {}
    for key in ['loss', 'grad_norm']:
        values = [p[key] for p in stable]
        flagged = []
        for i in range(1000, len(values)):
            prior = values[i-1000:i]
            sd = statistics.pstdev(prior)
            if sd and abs(values[i]-statistics.mean(prior)) >= 7*sd:
                flagged.append(stable[i]['step'])
        spike[key] = {'flagged_steps': flagged, 'flagged_count': len(flagged),
                      'evaluated_logged_points': max(0, len(values)-1000),
                      'scope': 'Descriptive OLMo-style7sigma proxy on every20-update displayed points, previous1000points; not official OLMo per-update spike score. All-rank duplicate lines collapsed; unlogged updates unobserved.'}
    summary = []
    indexed = {r['step']: r for r in rows}
    last = rows[-1]
    for step in [12000, 40000, 80000, 100000, last['step']]:
        r = indexed[step]
        summary.append({'step': step, 'labels':r['training_labels'], 'loss':r['aggregate'],
                        'ppl':math.exp(r['aggregate'])})
    domain_rows = [{'domain':d, 'loss':last[d], 'ppl':math.exp(last[d]),
                   'delta_loss_vs100000':last[d]-indexed[100000][d],
                   'relative_ppl_change_vs100000_percent':100*math.expm1(last[d]-indexed[100000][d])}
                  for d in domains]
    out = {'status':'DESCRIPTIVE_OPTIMIZATION_IMPROVES_DOWNSTREAM_UNMEASURED',
        'analyzed_at':datetime.now(timezone.utc).isoformat(), 'validation_step':last['step'],
        'validation_csv_sha256':hashlib.sha256(raw).hexdigest(),
        'training_log_prefix':{'path':str(log.relative_to(ROOT)), 'bytes':len(prefix),
            'sha256':hashlib.sha256(prefix).hexdigest(), 'unique_displayed_points':len(points),
            'latest_step':points[-1]['step'], 'nonfinite_displayed_metrics':0},
        'ppl_formula':'exp(token-average natural-log cross entropy); exp(equal-domain macro CE) is geometric mean of domain PPL, not arithmetic mean; equal target-token counts are required for pooled equivalence.',
        'validation_samples_per_domain':64, 'targets_per_domain':262144,
        'validation_point_count':len(rows), 'aggregate_milestones':summary, 'latest_domains':domain_rows,
        'recent1000_displayed_points':{k:{'mean':statistics.mean(p[k] for p in recent),
            'min':min(p[k] for p in recent),'max':max(p[k] for p in recent)} for k in ['loss','grad_norm','tps','mfu']},
        'spike_proxy':spike,
        'aggregate_increases':[(a['step'],b['step'],b['aggregate']-a['aggregate']) for a,b in zip(rows,rows[1:]) if b['aggregate']>a['aggregate']],
        'last20k_labels_gain':{'labels':last['training_labels']-indexed[100000]['training_labels'],
            'loss_delta':last['aggregate']-indexed[100000]['aggregate'],
            'ppl_change_percent':100*math.expm1(last['aggregate']-indexed[100000]['aggregate'])},
        'limitations':['No per-example/document validation NLL or confidence intervals in periodic receipts.',
            'No completed current-production public downstream benchmark suite found; quality relative to peers unestablished.',
            'Training loss uses the actual web-heavy mixture; validation uses equal-domain weights; their gap cannot establish overfitting.',
            'Tokenizer/context/data differ across external models; no comparable absolute PPL target or validated final-loss forecast.',
            'Logged sampled gradient norm is not a full per-update or parameter-update norm audit.']}
    target = DEST/'industry_quality_comparison_20261130.json'
    target.write_text(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    with (DEST/'pretrain_validation_perplexity_20261130.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=['step','training_labels','aggregate_ce','aggregate_ppl',*domains])
        writer.writeheader()
        for r in rows:
            writer.writerow({'step':r['step'],'training_labels':r['training_labels'],
                'aggregate_ce':r['aggregate'],'aggregate_ppl':math.exp(r['aggregate']),**{d:math.exp(r[d]) for d in domains}})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'YuFormer-quality'})
    fig,axs=plt.subplots(1,3,figsize=(16,4.3),constrained_layout=True)
    axs[0].plot([p['labels']/1e9 for p in stable],[p['loss'] for p in stable],alpha=.15,lw=.5)
    smoothed=[(statistics.mean(p['labels'] for p in stable[i:i+100])/1e9,statistics.mean(p['loss'] for p in stable[i:i+100])) for i in range(0,len(stable)-99,100)]
    axs[0].plot(*zip(*smoothed),color='navy',label='100 logged points / 2000 updates')
    axs[0].set_title('Stable train CE: sampled + block mean');axs[0].legend(fontsize=7)
    for ax in axs[1:]:
        selected=[r for r in rows if r['step']>= (12000 if ax is axs[1] else 100000)]
        for d in (['aggregate'] if ax is axs[1] else domains):
            ax.plot([r['training_labels']/1e9 for r in selected],
                    [math.exp(r[d]) if ax is axs[1] else 100*math.expm1(r[d]-selected[0][d]) for r in selected],label=d)
    axs[1].set_title('Fixed heldout PPL from 50B labels');axs[1].set_ylabel('exp(equal-domain CE)')
    axs[2].set_title('Per-domain PPL change vs step100000');axs[2].set_ylabel('Change (%)');axs[2].legend(fontsize=7,ncol=2)
    for ax in axs:ax.set_xlabel('Consumed training labels (B)');ax.grid(alpha=.2)
    fig.suptitle('Same tokenizer/context/heldout; 64 samples per domain; descriptive, no confidence intervals')
    fig.savefig(ROOT/'report/figures/industry_quality_comparison_20261130.svg',metadata={'Date':None})
    fig.savefig('/tmp/yuformer-industry-quality-20261130.png',dpi=110)
    print(json.dumps({'summary':summary,'domain_ppl':domain_rows,'spikes':spike,'recent':out['recent1000_displayed_points']},ensure_ascii=False))


if __name__ == '__main__': main()
