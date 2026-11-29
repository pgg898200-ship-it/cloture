"""Recreate the ten-model, five-shot MMLU-Pro panel from the authors' archived predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

HERE = Path(__file__).resolve().parent
REV = "f418b116db00b065c2aea046518d8fcf74d39872"
# Fixed roster specified before inspecting panel coverage.
FILES = {
    "Claude Haiku": "claude-3-5-haiku-20241022_5shots.json",
    "Claude Sonnet": "claude-3-5-sonnet-20241022_5shots.json",
    "DeepSeek V2.5": "deepseek-chat-v2_5_5shots",
    "Gemini Flash": "gemini-1.5-flash-002_5shots",
    "Gemini Pro": "gemini-1.5-pro-002_5shots",
    "Llama 3.1 8B": "Meta-Llama-3_1-8B-Instruct_5shots",
    "Llama 3.1 70B": "Meta-Llama-3_1-70B-Instruct_5shots",
    "GPT-4o": "gpt-4o-2024-08-06_5shots",
    "GPT-4o mini": "gpt-4o-mini_5shots",
    "Qwen 72B": "Qwen1.5-72B-Chat_5shots",
}

def collect(model, cache):
    filename = 'model_outputs_' + FILES[model] + '.zip'
    dest = cache / filename
    if not dest.exists():
        url = 'https://raw.githubusercontent.com/TIGER-AI-Lab/MMLU-Pro/' + REV + '/eval_results/' + quote(filename)
        dest.write_bytes(urlopen(url, timeout=120).read())
    data = dest.read_bytes()
    result = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        paths = [p for p in z.namelist() if p.endswith('.json') and not p.startswith('__MACOSX/')]
        for path in paths:
            for row in json.loads(z.read(path)):
                identity = json.dumps([row['question'],row['options']],ensure_ascii=False,separators=(',',':'))
                key = int(row['question_id'])
                if key in result:
                    raise ValueError(f'duplicate question {key} in {model}')
                vote = row['pred']
                if not isinstance(vote,str) or vote not in tuple('ABCDEFGHIJ')[:len(row['options'])]:
                    vote = '?'
                result[key] = (hashlib.sha256(identity.encode()).hexdigest(), row['category'], row['answer'], vote)
    return model, result, filename, hashlib.sha256(data).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    models=list(FILES)
    with ThreadPoolExecutor(5) as ex:
        inputs=list(ex.map(lambda m: collect(m,args.cache),models))
    anchor=next(result for name,result,_,_ in inputs if name=="GPT-4o mini")
    assert len(anchor)==12032 and all(set(rows)<=set(anchor) for _,rows,_,_ in inputs)
    issues={m:{"absent":0,"different_item_or_key":0,"unresolved_prediction":0} for m in models}
    rows=[]
    for i,(h,subject,gold,_) in sorted(anchor.items()):
        votes=[]
        for name,records,_,_ in inputs:
            entry=records.get(i)
            if entry is None:
                issues[name]["absent"]+=1
            elif entry[:3]!=(h,subject,gold):
                issues[name]["different_item_or_key"]+=1
            else:
                votes.append(entry[3])
                issues[name]["unresolved_prediction"]+=entry[3]=='?'
                continue
            votes.append('?')
        rows.append([i,h,subject,gold,''.join(votes)])
    manifest={fn:digest for _,_,fn,digest in inputs}
    out={'revision':REV,'models':models,'join_issues':issues,'archive_sha256':manifest,'columns':['id','item_sha256','subject','key','votes'],'rows':rows}
    encoded=json.dumps(out,separators=(',',':')).encode()+b'\n'
    (HERE/'votes.json.gz').write_bytes(gzip.compress(encoded,mtime=0))
    print('Aligned',len(rows),'panels;',sum(r[-1].count('?') for r in rows),'unresolved;',hashlib.sha256(encoded).hexdigest())

if __name__=='__main__': main()
