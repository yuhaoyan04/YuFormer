#!/usr/bin/env python3
"""Train a tiny YuFormer on two real candidate records; test exact next update.

This is a CPU implementation smoke and memorization diagnostic, not production
SFT or a held-out capability result. No live pretrain weights are loaded.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'model/src'),str(ROOT/'sft/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from tokenizers import Tokenizer
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_sft.packing import encode_chat,pack_conversations
from yuformer_sft.training import batch_from_pack,token_normalized_update,save_reference_checkpoint,restore_reference_checkpoint


def main(args):
    torch.set_num_threads(2);torch.manual_seed(20261204)
    if args.out.exists():raise ValueError('immutable smoke result already exists')
    database=sqlite3.connect('file:'+str(args.source_db.resolve())+'?mode=ro',uri=True)
    selected=[json.loads(row[0]) for row in database.execute("SELECT record FROM records WHERE decision='candidate' AND token_count BETWEEN20 AND256 ORDER BY id LIMIT2".replace('BETWEEN20','BETWEEN 20').replace('AND256','AND 256').replace('LIMIT2','LIMIT 2'))]
    database.close()
    if len(selected)!=2:raise ValueError('two actual short source records required')
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    packs=pack_conversations([encode_chat(r['messages'],tokenizer) for r in selected],max_tokens=512)
    config=ModelConfig(vocab_size=65536,hidden_size=32,intermediate_size=64,num_layers=2,
        num_heads=4,num_kv_heads=2,max_seq_len=512,window_size=128,attention_every=2,
        rope_percent=.5,qk_norm=True,attention_output_gate=True,tie_word_embeddings=True)
    model=YuFormerModel(config);optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    def loss(m):
        total=0.;count=0
        with torch.no_grad():
            for p in packs:
                x,y,mask,pos=batch_from_pack(p);logits=m(x,attention_mask=mask,position_ids=pos)
                total+=float(torch.nn.functional.cross_entropy(logits.reshape(-1,65536),y.reshape(-1),ignore_index=-100,reduction='sum'))
                count+=int((y!=-100).sum())
        return total/count,count
    initial,count=loss(model);trace=[]
    for step in range(args.updates):
        metrics=token_normalized_update(model,optimizer,packs);trace.append(metrics)
    trained,_=loss(model)
    if not trained<initial:raise ValueError('real-candidate SFT loss did not improve')
    identity={'model_config':config.to_dict(),'record_ids':[r['sample_id'] for r in selected],
        'selected_records_sha256':hashlib.sha256(json.dumps(selected,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
        'tokenizer_sha256':hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    checkpoint=args.out.with_suffix('.pt')
    checkpoint_sha=save_reference_checkpoint(checkpoint,model,optimizer,step=args.updates,cursor=2*args.updates,identity=identity)
    token_normalized_update(model,optimizer,packs)
    restored=YuFormerModel(config);restored_optimizer=torch.optim.AdamW(restored.parameters(),lr=.002)
    step,cursor=restore_reference_checkpoint(checkpoint,restored,restored_optimizer,identity=identity)
    token_normalized_update(restored,restored_optimizer,packs)
    max_delta=max(float((a-b).abs().max()) for a,b in zip(model.parameters(),restored.parameters()))
    if max_delta!=0:raise ValueError('resumed next optimizer update differs')
    result={'status':'PASS_REAL_CANDIDATES_TINY_YUFORMER_CPU_SFT_AND_EXACT_RESUME','checked_at':datetime.now(timezone.utc).isoformat(),
        'parameters':model.num_parameters(),'optimizer_updates':args.updates,'assistant_targets_per_update':count,
        'initial_training_sample_loss':initial,'final_training_sample_loss':trained,'checkpoint_sha256':checkpoint_sha,
        'restored_step':step,'restored_cursor':cursor,'next_update_max_parameter_delta':max_delta,
        'identity':identity,'trace':trace,
        'scope':'Two actual downloaded structural candidate records, final tokenizer, tiny random model, CPU-only; loss is on the SAME training samples, not held-out quality. No production checkpoint loaded or GPU/distributed training qualified.'}
    with args.out.open('x') as handle:handle.write(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('trace','identity')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-db',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--updates',type=int,default=20);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
