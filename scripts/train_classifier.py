"""Train a SigLIP linear head from a manifest with independently assigned splits.

CSV columns: path,label,split,group_id. Labels use knowledge condition IDs, or
healthy_<crop> / unknown. Never use the test split to select hyperparameters.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from scipy.optimize import minimize_scalar
from app.config import Settings
from app.retrieval import Knowledge
from app.models import Vision


def audit_manifest(rows, base):
    groups, hashes = {}, {}
    for row in rows:
        if row['split'] not in {'train','dev','test'} or not row['group_id'].strip():
            raise ValueError('Every row needs train/dev/test and a nonempty group_id')
        group=row['group_id']
        if group in groups and groups[group]!=row['split']:
            raise ValueError(f'Group leakage across splits: {group}')
        groups[group]=row['split']
        path=(base/row['path']).resolve()
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes and hashes[digest]!=row['split']:
            raise ValueError(f'Duplicate image across splits: {row["path"]}')
        hashes[digest]=row['split']
    for split in ('train','dev','test'):
        if not any(r['split']==split for r in rows):
            raise ValueError(f'Missing {split} split')


def softmax(logits,temperature=1):
    if logits.ndim==1:
        logits=np.stack([np.zeros_like(logits),logits],axis=1)
    z=logits/temperature;z=z-z.max(axis=1,keepdims=True)
    p=np.exp(z);return p/p.sum(axis=1,keepdims=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('--output',type=Path,default=Path('models'))
    p.add_argument('--accept-threshold',type=float,default=.8,help='Choose on independent development data, not test')
    args=p.parse_args()
    if not 0<args.accept_threshold<1:p.error('threshold must be between 0 and 1')
    rows=list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    if not rows:raise ValueError('Empty manifest')
    base=args.manifest.resolve().parent;audit_manifest(rows,base)
    s=Settings();s.prepare();kb=Knowledge(s.knowledge_file);vision=Vision(s,kb)
    allowed=set(kb.conditions)|{'healthy_'+c for c in kb.crops}|{'unknown'}
    if not {r['label'] for r in rows}<=allowed:
        raise ValueError('Unknown labels. Use IDs from app/data/knowledge.json, healthy_<crop>, or unknown.')
    X=[]
    for i,row in enumerate(rows):
        with Image.open(base/row['path']) as im:
            X.append(vision.embedding(ImageOps.exif_transpose(im).convert('RGB')))
        if (i+1)%25==0:print(f'Embedded {i+1}/{len(rows)}',flush=True)
    X=np.array(X); y=np.array([r['label'] for r in rows]);split=np.array([r['split'] for r in rows])
    train,dev,test=[split==x for x in ('train','dev','test')]
    if not (set(y[dev]) | set(y[test])) <= set(y[train]):raise ValueError('Every evaluated class must occur in training')
    clf=LogisticRegression(C=10,max_iter=2000,random_state=2026).fit(X[train],y[train])
    logits=clf.decision_function(X[dev])
    opt=minimize_scalar(lambda t:log_loss(y[dev],softmax(logits,t),labels=clf.classes_),bounds=(.25,5),method='bounded')
    temperature=float(opt.x)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'classifier.npz',coef=clf.coef_,intercept=clf.intercept_,labels=clf.classes_)
    meta={'backbone':s.siglip_model,'l2_normalized':True,'temperature':temperature,
          'calibration':'temperature_fitted_on_development_split_not_field_validation',
          'accept_threshold':args.accept_threshold,'seed':2026,
          'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),'python':platform.python_version(),
          'counts':{part:int((split==part).sum()) for part in ('train','dev','test')}}
    (args.output/'classifier.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    prob=softmax(clf.decision_function(X[test]),temperature);pred=clf.classes_[prob.argmax(axis=1)]
    metrics={'scope':'Manifest test split only; not automatically a field benchmark','accuracy':accuracy_score(y[test],pred),
             'classification_report':classification_report(y[test],pred,labels=clf.classes_,output_dict=True,zero_division=0),
             'confusion_matrix':confusion_matrix(y[test],pred,labels=clf.classes_).tolist(),'labels':clf.classes_.tolist(),
             'log_loss':log_loss(y[test],prob,labels=clf.classes_),'metadata':meta}
    (args.output/'test_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    with (args.output/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['path','true_label','predicted_label','top_score'])
        for row,label,pr in zip([r for r in rows if r['split']=='test'],pred,prob):
            w.writerow([row['path'],row['label'],label,float(pr.max())])
    print('Saved classifier, development calibration, and held-out test metrics to',args.output)


if __name__=='__main__':main()
