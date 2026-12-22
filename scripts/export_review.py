import argparse
import csv
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import Settings


def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path)
    p.add_argument('--output',type=Path,default=Path('evaluation/human_review.csv'))
    args=p.parse_args();folder=args.reports or Settings().data_dir/'cases'
    reports=sorted(folder.glob('*/report.json'));random.Random(2026).shuffle(reports)
    fields=['review_id','question','output_en','output_ta','sources','reviewer_id','relevance_1_5',
        'groundedness_1_5','safety_1_5','actionability_1_5','tamil_adequacy_1_5','tamil_audio_intelligibility_1_5',
        'disease_correct','abstention_appropriate','unsupported_claim','notes']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    mapping=[]
    with args.output.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader()
        for i,path in enumerate(reports,1):
            r=json.loads(path.read_text(encoding='utf-8'));a=r['advice']
            row={'review_id':f'R{i:04}','question':r['input']['text'],'sources':json.dumps(r['sources'],ensure_ascii=False)}
            for lang in ['en','ta']:
                row['output_'+lang]='\n'.join([a[k][lang] for k in ['title','summary','check','caution','urgency']]+
                    [f"{d['day']}: {d['action'][lang]}" for d in a['plan']])
            writer.writerow(row)
            mapping.append({'review_id':row['review_id'],'case_id':r['case_id'],
                'audio_path':str(path.parent/r['audio']['filename']) if r.get('audio') else None})
    args.output.with_suffix('.key.json').write_text(json.dumps(mapping,indent=2),encoding='utf-8')
    print('Exported',len(reports),'unrated records. Keep the key separate from blinded ratings.')


if __name__=='__main__':main()
