"""Evaluate manually labelled retrieval data without feeding gold labels into queries."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from app.config import Settings
from app.retrieval import Knowledge,Retriever


def evidence_metrics(retrieved,gold,k=3):
    gold=set(gold)
    ranks=[i+1 for i,item in enumerate(retrieved) if item in gold]
    return {'recall_at_k':len(set(retrieved[:k])&gold)/len(gold) if gold else None,
            'hit_at_k':bool(set(retrieved[:k])&gold),'mrr':1/min(ranks) if ranks else 0.0}


def validate(rows,kb,split):
    selected=[];query_splits={}
    for row in rows:
        query=row['question'].strip().casefold()
        if query in query_splits and query_splits[query]!=row['split']:
            raise ValueError('The same query appears across development and test splits')
        query_splits[query]=row['split']
        if row['split']!=split:continue
        if row['human_verified'].strip().lower()!='yes' or not row['annotator'].strip():
            raise ValueError('Every evaluated row requires human_verified=yes and an annotator')
        if row['in_scope'] not in ('yes','no'):raise ValueError('in_scope must be yes/no')
        gold={x for x in row['gold_evidence_ids'].split(';') if x}
        if row['in_scope']=='yes' and not gold:raise ValueError('In-scope query missing gold labels')
        if row['in_scope']=='no' and gold:raise ValueError('Out-of-scope query must have no gold IDs')
        if not gold<=kb.conditions.keys():raise ValueError('Unknown evidence ID')
        selected.append(row)
    if not selected:raise ValueError('No eligible labelled queries')
    return selected


def run(retriever,rows,variant,threshold,retries):
    output=[]
    for row in rows:
        t=time.perf_counter()
        # Gold_evidence_ids are read only AFTER retrieval; never given to the pipeline.
        vision=json.loads(row.get('vision_json') or 'null')
        result=retriever.retrieve(row['question'],row.get('crop') or 'auto',vision,
            max_retries=retries,threshold=threshold,variant=variant)
        latency=time.perf_counter()-t
        ids=[r['condition_id'] for r in result['candidates']]
        gold={x for x in row['gold_evidence_ids'].split(';') if x}
        met=evidence_metrics(ids,gold)
        initial=result['attempts'][0]['top_ids']
        retried=len(result['attempts'])>1
        output.append({'query_id':row['query_id'],'variant':variant,'in_scope':row['in_scope']=='yes',
            **met,'accepted':result['accepted'],'retried':retried,
            'retry_recovered_evidence':retried and not bool(set(initial)&gold) and met['hit_at_k'],
            'latency_seconds':latency,'retrieved':ids,'attempts':result['attempts'],
            'dense_state':result['dense_state']})
    ins=[r for r in output if r['in_scope']];outs=[r for r in output if not r['in_scope']]
    avg=lambda rs,key:float(np.mean([r[key] for r in rs])) if rs else None
    in_acc = avg(ins,'accepted')
    summary={'n':len(output),'n_in_scope':len(ins),'n_out_of_scope':len(outs),
        'recall_at_3':avg(ins,'recall_at_k'),'hit_at_3':avg(ins,'hit_at_k'),
        'mrr':avg(ins,'mrr'),'acceptance_rate':in_acc,
        'abstention_rate':(1.0 - in_acc) if in_acc is not None else None,
        'retry_trigger_rate':avg(ins,'retried'),'fallback_rate':avg(ins,'retried'),
        'out_of_scope_false_accept_rate':avg(outs,'accepted'),
        'retry_evidence_recovery_rate':avg([r for r in ins if r['retried']],'retry_recovered_evidence'),
        'median_seconds':float(np.median([r['latency_seconds'] for r in output])),
        'p95_seconds':float(np.percentile([r['latency_seconds'] for r in output],95)),
        'variant':variant,'threshold':threshold,'retries':retries,
        'dense_states':sorted(set(r['dense_state'] for r in output)),
        'note':'Retrieval metrics, not plant diagnostic accuracy. Report fallback/degraded state and split.'}
    return output,summary


def main():
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--variant',choices=['full','single_pass','no_retry','bm25','no_vision'],default='full')
    p.add_argument('--threshold',type=float,default=.42);p.add_argument('--retries',type=int,default=2)
    p.add_argument('--grid',action='store_true');p.add_argument('--output',type=Path,default=Path('evaluation/results'))
    args=p.parse_args()
    if args.grid and args.split!='dev':p.error('Threshold/retry selection is permitted on dev only')
    s=Settings();s.prepare();kb=Knowledge(s.knowledge_file);ret=Retriever(kb,s)
    rows=validate(list(csv.DictReader(args.csv.open(encoding='utf-8-sig'))),kb,args.split)
    settings=[(t,n) for t in [.30,.40,.50,.60,.70] for n in [0,1,2,3]] if args.grid else [(args.threshold,args.retries)]
    args.output.mkdir(parents=True,exist_ok=True)
    for threshold,retries in settings:
        raw,summary=run(ret,rows,args.variant,threshold,retries)
        prefix=f'{args.split}_{args.variant}_t{threshold:.2f}_r{retries}'
        (args.output/(prefix+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
        (args.output/(prefix+'_summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
