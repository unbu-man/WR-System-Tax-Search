"""Extract only the 13 tax summaries and the selected FAQ groups."""
from more import pages,groups
from fetch import raw,base,start
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from pathlib import Path
import json, regex as re, unicodedata as ud, hashlib
from collections import Counter
import numpy as np
D=Path('data')
R=Path('results')
topics=json.loads((D/'topics.json').read_text())
def clean(s):
    return ' '.join(ud.normalize('NFC',s).replace('\u200b','').replace('\ufeff','').split())
def norm(s):
    return clean(s).casefold().translate(str.maketrans('០១២៣៤៥៦៧៨៩','0123456789'))
def tokens(s):
    # Khmer writing has no mandatory word separators. Use overlapping trigrams.
    for x in re.findall(r'[ក-ឳា-៓]+|\d+(?:[.,]\d+)?%?|[a-z]+',norm(s)):
        if x[0]>='ក' and len(x)>3:
            yield from (x[j:j+3] for j in range(len(x)-2))
        else:yield x
def dump(path,x):
    path.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def source():
    for t in topics:
        i=t['id']
        doc=BeautifulSoup((raw/f'brief{i}').read_text(),'lxml')
        text=clean(doc.select_one('.content_detail_article').get_text(' ',strip=True))
        yield dict(parent=f'B{i:02}',topic=i,title=t['km'],url=t['url'],text=text)
    for ix,cat,ul,count in pages():
        rows=ul.select('.li_rows')
        for off in range(len(rows),count,10):
            rows.extend(BeautifulSoup((raw/f'{cat}_{off}').read_text(),'lxml').select('.li_rows'))
        assert len(rows)==count,(cat,count,len(rows))
        for n,row in enumerate(rows,1):
            a=clean(row.select_one('.faq_answer').get_text(' ',strip=True))
            q=re.sub(r'^\d+\s*[.)]\s*','',clean(row.select_one('.faq_quest').get_text(' ',strip=True)))
            url=urljoin(base,row.select_one('.faq-share-link')['data-url'])
            if a and q and url.startswith(base+'kh/faq'):
                yield dict(parent=f'F{cat}-{n:02}',topic=groups[cat],title=q,text=a,url=url)
def split(text,size,overlap):
    if not 0<=overlap<size//2:raise ValueError('overlap')
    boundaries={m.end() for m in re.finditer(r'\X',text)}
    start=0
    while start<len(text):
        end=start+size
        if end+20>=len(text):end=len(text)
        else:
            while end not in boundaries:end-=1
            cuts=[i for i in range(end-15,end+1) if i in boundaries and text[i-1] in ' ។?!។៖']
            if cuts:end=max(cuts)
        yield start,end,text[start:end].strip()
        if end>=len(text):break
        start=end-overlap
        while start not in boundaries:start+=1
def make(sources,size,overlap):
    seen=set()
    for d in sources:
        for a,b,s in split(d['text'],size,overlap):
            k=norm(s)
            if k in seen or len(k)<15:continue
            seen.add(k)
            yield {**d,'text':s,'id':d['parent']+'@'+str(a),'start':a,'end':b}
def write(name,arr):
    with (D/(name+'.jsonl')).open('w',encoding='utf-8') as f:
        for d in arr:print(json.dumps(d,ensure_ascii=False),file=f)
def read(name):
    return [json.loads(x) for x in (D/(name+'.jsonl')).read_text().splitlines()]
def build():
    start()
    docs=list(source())
    write('sources',docs)
    files=[f for f in raw.iterdir() if f.name!='robots' and not f.name.endswith('.partial')]
    chars=lambda f: len(clean(BeautifulSoup(f.read_text(),'lxml').get_text(' ',strip=True)))
    total=sum(map(chars,files))
    kept=sum(len(d['text']) for d in docs)
    stats=dict(responses=len(files),content_responses=len(files)-2,parents=len(docs),visible_chars=total,
               body_chars=kept,mean_source_chars=kept/len(docs),kept_fraction=kept/total)
    for name,size,overlap in [('short',120,24),('long',145,35)]:
        arr=list(make(docs,size,overlap))
        write(name,arr)
        lengths=[len(list(tokens(d['text']))) for d in arr]
        vocab=set(w for d in arr for w in tokens(d['text']))
        stats[name]=dict(size=size,overlap=overlap,n=len(arr),tokens=sum(lengths),vocab=len(vocab),
          mean_tokens=np.mean(lengths),percentiles=np.percentile(lengths,[0,25,50,75,100]).tolist(),
          histogram=np.histogram(lengths,bins=[0,30,60,90,120,150,180,210,300])[0].tolist(),
          topics=dict(sorted(Counter(x['topic'] for x in arr).items())),
          sha256=hashlib.sha256((D/(name+'.jsonl')).read_bytes()).hexdigest())
    dump(R/'collection.json',stats)
    print(stats)
if __name__=='__main__':build()
