import argparse
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.service import Assistant
from app.schemas import AnalyzeInput


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path)
    p.add_argument('--audio',type=Path)
    p.add_argument('--language',choices=['auto','en','ta'],default='auto')
    p.add_argument('--text',default='My tomato older leaves have brown spots with concentric rings and yellow margins')
    p.add_argument('--crop',default='tomato')
    args=p.parse_args();s=Settings();a=Assistant(s)
    request=AnalyzeInput(text=args.text,crop=args.crop,language=args.language)
    r=a.analyze(request,args.image,args.audio)
    print(json.dumps({'status':r['advice']['status'],'title':r['advice']['title'],
        'generation_mode':r['generation_mode'],'dense_state':r['retrieval']['dense_state'],
        'vision':r['vision'],'audio':r['audio'],'timings':r['timing_seconds'],
        'report':str(s.data_dir/'cases'/r['case_id']/'report.json')},ensure_ascii=False,indent=2))
    if r['generation_mode'].startswith('source_template') or r['retrieval']['dense_state']!='ready':
        print('DEGRADED MODE: inspect configuration before reporting a full-model experiment.')


if __name__=='__main__':main()
