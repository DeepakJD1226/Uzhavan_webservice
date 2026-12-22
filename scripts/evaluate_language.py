"""ASR and translation metrics require human-verified independent references."""
import argparse
import csv
import json
import unicodedata
from pathlib import Path


def clean(text):
    return ' '.join(unicodedata.normalize('NFC',text).split())


def main():
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path)
    p.add_argument('--task',choices=['asr','translation'],required=True)
    p.add_argument('--output',type=Path,default=Path('evaluation/results/language_metrics.json'))
    args=p.parse_args();rows=list(csv.DictReader(args.csv.open(encoding='utf-8-sig')))
    if not rows:raise ValueError('No evaluation rows')
    for row in rows:
        if row.get('human_verified','').casefold()!='yes' or not row.get('annotator','').strip():
            raise ValueError('Human reference verification and annotator required for every row')
        if not row.get('reference','').strip():raise ValueError('Reference cannot be blank')
    refs=[clean(r['reference']) for r in rows];hyps=[clean(r['prediction']) for r in rows]
    result={'task':args.task,'n':len(rows),'normalization':'Unicode NFC, collapsed whitespace; case and punctuation retained'}
    if args.task=='asr':
        from jiwer import wer,cer
        result.update(wer=wer(refs,hyps),cer=cer(refs,hyps),speakers=len(set(r.get('speaker_id','') for r in rows)))
    else:
        from sacrebleu.metrics import BLEU,CHRF
        bleu=BLEU(tokenize='intl');chrf=CHRF()
        result.update(bleu=bleu.corpus_score(hyps,[refs]).score,chrf=chrf.corpus_score(hyps,[refs]).score,
            bleu_signature=str(bleu.get_signature()),chrf_signature=str(chrf.get_signature()))
    result['limitation']='Automatic scores do not establish clinical/agronomic safety or bilingual adequacy.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
