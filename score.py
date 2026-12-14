"""Transparent proxy scores. Re-examine citations and semantic support before submission."""
from qa import R,read,grade,questions,json,norm,re,csv
from corpus import dump
from collections import Counter
def match(y,ref):
    def key(s):return re.sub(r'[\s,.៛]+','',norm(s))
    return key(y)==key(ref)
def score():
    summary={}
    allrows=[]
    for config in ['none','short1','short2','long1','long2']:
        docs={} if config=='none' else {d['id']:d for d in read(config[:-1])}
        rows=[json.loads(x) for x in (R/(config+'.jsonl')).read_text().splitlines()]
        assert len(rows)==30
        tests=questions()
        counts=Counter()
        for i,(q,r) in enumerate(zip(tests,rows),1):
            assert r['qid']==i
            support=[grade(q,docs[x])==2 for x in r['citations']]
            hit=any(support)
            correct=match(r['output'],q['answer'])
            abstain=norm(r['output']).strip('.')=='unknown'
            label='correct' if correct else ('baseline miss' if not docs else 'generation' if hit else 'retrieval')
            counts[label]+=1
            counts['abstentions']+=abstain
            counts['evidence_hits']+=hit
            counts['supported_correct']+=correct and hit
            counts['precision_sum']+=sum(support)/max(1,len(support))
            counts['seconds']+=r['seconds']
            allrows.append([config,i,q['question'],q['answer'],r['output'],' '.join(r['citations']),int(hit),label])
        summary[config]=dict(counts,precision=counts['precision_sum']/30,recall=counts['evidence_hits']/30,
          correctness=counts['correct']/30,faithfulness_proxy=counts['supported_correct']/max(1,30-counts['abstentions']))
    dump(R/'rag_metrics.json',summary)
    with (R/'audit.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['setting','qid','question','reference','output','passage_ids','evidence_hit','classification']);w.writerows(allrows)
    print(summary)
if __name__=='__main__':score()
