"""Produce ranked runs, top-10 pools and reproducible provisional results."""
from engine import Sparse,Neural,Dense,fusion,Path,np
from qa import questions,grade,R,read,csv,json
from corpus import dump
from time import perf_counter
from math import log2
systems=['Boolean','TF-IDF','BM25','Dense','Hybrid','Rerank']
grid=[(.6,.25),(.6,.75),(1.2,.25),(1.2,.75),(1.8,.25),(1.8,.75)]
def run(net,name):
    docs=read(name)
    s=Sparse(docs)
    de=Dense(net,docs,name)
    rows=[]
    for ix,case in enumerate(questions(),1):
        q=case['query']
        r={'ms':{},'ann':{}}
        def timed(key,fn):
            start=perf_counter()
            val=fn()
            r['ms'][key]=(perf_counter()-start)*1000
            return val
        for key in systems[:3]:
            r[key]=timed(key,lambda:s.search(q,key))
        v=timed('encode',lambda:de.query(q))
        exact=timed('exact10',lambda:de.search(v,10,True))
        for ef in [10,32,64]:
            de.h.hnsw.efSearch=ef
            ixlist=timed('ef'+str(ef),lambda:de.search(v,10))
            r['ann'][ef]=len(set(exact)&set(ixlist))/10
        r['Dense']=timed('Dense',lambda:de.search(v))
        r['ms']['Dense']+=r['ms']['encode']
        r['Hybrid']=timed('Hybrid',lambda:fusion(r['BM25'],r['Dense']))
        r['ms']['Hybrid']+=r['ms']['BM25']+r['ms']['Dense']
        r['Rerank']=timed('Rerank',lambda:net.rerank(q,docs,r['Hybrid']))
        r['ms']['Rerank']+=r['ms']['Hybrid']
        for k,b in grid:r[f'{k}/{b}']=s.search(q,k1=k,b=b,k=10)
        rows.append(r)
        print(name,ix,flush=True)
    dump(R/(name+'_ranks.json'),rows)
def score(ls,total):
    found=0
    ap=rr=dcg=0.
    for j,v in enumerate(ls,1):
        if v:
            found+=1
            ap+=found/j
            if not rr:rr=1/j
        if j<=10:dcg+=(2**v-1)/log2(j+1)
    ideal=sum((2**v-1)/log2(j+1) for j,v in enumerate(sorted(total,reverse=True)[:10],1))
    return [sum(x>0 for x in ls[:10])/10,ap/max(1,sum(x>0 for x in total)),dcg/ideal if ideal else 0,rr]
def evaluate(name,manual=False):
    docs=read(name)
    runs=json.loads((R/(name+'_ranks.json')).read_text())
    keys=systems+[f'{k}/{b}' for k,b in grid]
    pool=[]
    by=[]
    review=Path('review')
    review.mkdir(exist_ok=True)
    path=review/(name+'.csv')
    labels={}
    if manual:
        for x in csv.DictReader(path.open(encoding='utf-8-sig')):
            labels[int(x['qid']),x['id']]=int(x['final'])
    for i,(q,r) in enumerate(zip(questions(),runs),1):
        ids=sorted({j for key in keys for j in r[key][:10]})
        rel={}
        for j in ids:
            d=docs[j]
            val=labels[i,d['id']] if manual else grade(q,d)
            assert val in (0,1,2)
            rel[j]=val
            pool.append([i,q['query'],q['question'],d['id'],d['text'],d['url'],val,'','',''])
        by.append({key:score([rel.get(j,0) for j in r[key][:10]],list(rel.values())) for key in keys})
    if not manual:
        with path.open('w',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow(['qid','query','question','id','passage','url','rule_grade','reviewer1','reviewer2','final'])
            w.writerows(pool)
    summary=dict(n=len(pool),grades=[sum(x[6]==g for x in pool) for g in range(3)],
        metrics={key:np.mean([x[key] for x in by],axis=0).tolist() for key in keys},
        latency={key:np.mean([x['ms'][key] for x in runs]) for key in runs[0]['ms']},
        ann={key:np.mean([x['ann'][key] for x in runs]) for key in runs[0]['ann']},per_query=by)
    dump(R/(name+('_human' if manual else '_metrics')+'.json'),summary)
    print(name,summary['n'],summary['metrics'],flush=True)
if __name__=='__main__':
    import sys
    if '--human' in sys.argv:evaluate('short',True)
    else:
        net=Neural()
        for name in ('short','long'):
            run(net,name)
            evaluate(name)
