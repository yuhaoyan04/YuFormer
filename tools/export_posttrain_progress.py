#!/usr/bin/env python3
"""Export actual CPU preparation receipts without touching pretrain or GPUs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    base=ROOT/'data/posttrain';acquisitions=[];sources=[]
    for name in ['preparation-20261204-v1','chinese-addon-20261204-v1','benchmark-references-20261204-v1',
        'code-reward-addon-20261204-v1','code-benchmark-addon-20261204-v1','taco-addon-20261204-v1','taco-benchmark-20261204-v1']:
        p=base/name/'download_status.json'
        if not p.exists():continue
        state=json.loads(p.read_text());lock=json.loads((p.parent/'source_assets.lock.json').read_text())
        verified_bytes=0
        for asset in lock['assets']:
            f=p.parent/'raw'/asset['source_id']/asset['revision']/asset['file']
            if f.with_name(f.name+'.receipt.json').is_file():verified_bytes+=asset['bytes']
        acquisitions.append({'attempt':name,'status':state['status'],'completed':state['completed'],
            'total':state['total'],'declared_total_bytes':state['total_bytes'],'verified_bytes':verified_bytes,
            'errors':state.get('errors',[]),'lock_sha256':sha(p.parent/'source_assets.lock.json')})
    for directory in sorted((base/'prepared-20261204-v1').iterdir()):
        if directory.name=='openthoughts':continue  # aborted marker-boundary attempt
        p=directory/'preparation_status.json'
        if p.exists():
            s=json.loads(p.read_text());sources.append({'attempt':directory.name,'status':s['status'],
                'source_rows':s.get('counts',{}).get('source_rows',0),'counts':s.get('counts',{}),
                'outputs':s.get('outputs',{}),'status_sha256':sha(p)})
    p=base/'code-reward-prepared-20261204-v1/preparation_status.json'
    code=json.loads(p.read_text()) if p.exists() else None
    p=base/'global-20261204-v1/merge_status.json';global_state=json.loads(p.read_text()) if p.exists() else None
    q=json.loads(args.cpu_qualification.read_text())
    if q['status']!='PASS_CPU_TESTS':raise ValueError('CPU test receipt not PASS')
    if any(sha(ROOT/path)!=digest for path,digest in q['source_pins'].items()):raise ValueError('CPU tests have stale source identity')
    public={'sampled_at':datetime.now(timezone.utc).isoformat(),'acquisition':acquisitions,'source_workers':sources,
        'code_gold_calibration':code,'global_merge':global_state,
        'cpu_tests':{'passed':q['passed'],'duration_seconds':q['duration_seconds'],'qualification_sha256':sha(args.cpu_qualification),
            'command':q['command'],'warnings':q['warnings']},
        'production_sft_started':False,'production_rl_started':False,'final_data_release_issued':False,
        'remaining_gates':['known-wrapper canonicalization and cross-source RL question reservation beyond whole first-user hashes',
            'final global dedup/benchmark quarantine and semantic/content review',
            'curated source/task/language/length mixture and offline packed release',
            'GPU packed Flex backward/eightGPU throughput/native resume',
            'real online rollout weight synchronization, durable recovery and GPU load qualification']}
    target=ROOT/'report/metrics/posttrain_preparation_20261204.json';target.write_text(json.dumps(public,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    passed=sum(a['completed'] for a in acquisitions);total=sum(a['total'] for a in acquisitions)
    lines=['# 后训练并行准备进度（2026-12-04）','',f"采样时间：{public['sampled_at']}。正式pretrain继续运行；未启动正式SFT/RL，所有准备worker隐藏CUDA。",'',
        f"已校验下载 **{passed}/{total}** 个文件，约 **{sum(a['verified_bytes'] for a in acquisitions)/1e9:.3f} GB**。Infinity7个401文件仍使原attempt保持INCOMPLETE；替代中文源独立完成，不伪造原源成功。",'',
        f"**{q['passed']}项CPU测试通过**（{q['duration_seconds']}秒）。真实tiny SFT20更新/精确恢复、tiny GRPO80更新的早期结果继续有效；新增全局切分/污染扫描、真实下载代码gold和三类负对照、二进制打包游标与TorchTitan SFT候选adapter对拍。",'',
        '## 数据处理快照','', '| 来源尝试 | 状态 | 实际源行数 |','|---|---|---:|']
    lines += [f"| {s['attempt']} | {s['status']} | {s['source_rows']} |" for s in sources]
    if code:lines += ['',f"代码奖励补充源实际处理{code['counts']['source_rows']}行，局部gold/负对照通过候选{code['counts'].get('decision_candidate',0)}条，其余review。这是代码执行校准，尚未完成全局污染与题族切分；不是模型代码能力成绩。"]
    if global_state:lines += ['',f"全局归并：{global_state['status']}；已输入{global_state.get('counts',{}).get('input_unique_records',0)}条源内唯一记录。",f"基准参考题数：{json.dumps(global_state.get('benchmark_counts',{}),sort_keys=True)}。参考数据从不进入训练集。"]
    lines += ['','## 已实现与实际边界','',
        '- SFT使用独立TorchTitan候选adapter，保持原生参数名/权重绑定，支持segment block-causal、位置重置、assistant token归一化、分块CE和有身份的pack游标。CPU前向/SDPA梯度/分块loss对拍通过；Flex CPU只测前向，GPU反向、编译和性能未测。',
        '- 原生KVcache、GRPO目标、严格版本队列及代码执行隔离已做CPU机制测试；完整GPU异步采样/权重传输/断点闭环尚未合格。旧verl/SGLang环境锁保持BLOCKED，未修改活跃环境。',
        '- 首个全局池仍是结构候选。已发现DAPO包装提示与SFT裸问题的题族哈希可能不同；最终curation必须增加已知包装剥离和RL问题全文保留索引，完成前不能签发训练release。',
        '- Codeforces不完整official tests、只有样例的APPS题、未知许可、疑似污染与隐私信息均需review。TACO补充下载/验证继续推进。',
        '- 全部GPU训练入口须等待4K WSD→16K→64K完整链路与能力门禁结束；短暂空闲不等于释放资源。','',
        '[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。原始数据、权重与重型运行证据留在外部data/posttrain，不入Git。']
    (ROOT/'report/POSTTRAIN_PREPARATION_STATUS_20261204.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'sampled_at':public['sampled_at'],'verified_files':passed,'total_files':total,'CPU_tests':q['passed']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-qualification',required=True,type=Path);main(p.parse_args())
