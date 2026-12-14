"""Search the GDT corpus. No network calls during ranking."""
from corpus import read,tokens,topics,norm,D,Counter,Path
from collections import defaultdict
from math import log,sqrt
import numpy as np, os,hashlib
MODEL='intfloat/multilingual-e5-small'
CROSS='cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
def checkpoint(name):
    root=Path(os.environ.get('TAX_MODELS','models'))/name
    return str(root) if root.exists() else name
def top(scores,k=10):
    return sorted(scores,key=lambda i:(-scores[i],i))[:k]
def fusion(a,b):
    scores=defaultdict(float)
    for items in (a,b):
        for rank,i in enumerate(items,1):scores[i]+=1/(60+rank)
    return top(scores,50)
def content(d):
    t=topics[d['topic']-1]
    return t['en']+' '+t['km']+' '+(d['title']+' ' if d['parent'].startswith('F') else '')+d['text']
class Sparse:
    def __init__(self,docs):
        self.docs=docs
        self.post=defaultdict(list)
        self.N=len(docs)
        self.length=np.zeros(self.N)
        self.mag=np.zeros(self.N)
        for i,d in enumerate(docs):
            counts=Counter(tokens(content(d)))
            self.length[i]=sum(counts.values())
            for w,f in counts.items():self.post[w].append((i,f))
        self.avg=self.length.mean()
        self.idf={w:log((1+self.N)/(1+len(li)))+1 for w,li in self.post.items()}
        for w,li in self.post.items():
            for i,f in li:self.mag[i]+=(self.idf[w]*(1+log(f)))**2
        self.mag=np.sqrt(self.mag)
    def search(self,q,method='BM25',k1=1.2,b=.75,k=50,topic=0):
        weights=Counter(tokens(q))
        scores=defaultdict(float)
        qnorm=0
        for w,count in weights.items():
            li=self.post.get(w,[])
            if not li:continue
            idf=log(1+(self.N-len(li)+.5)/(len(li)+.5))
            qw=(1+log(count))*self.idf[w]
            qnorm+=qw**2
            for i,f in li:
                if topic and self.docs[i]['topic']!=topic:continue
                if method=='TF-IDF':scores[i]+=qw*self.idf[w]*(1+log(f))
                elif method=='Boolean':scores[i]+=1
                else:scores[i]+=idf*f*(k1+1)/(f+k1*(1-b+b*self.length[i]/self.avg))
        if method=='TF-IDF':
            for i in scores:scores[i]/=self.mag[i]*sqrt(qnorm)
        if method=='Boolean':
            scores={i:v for i,v in scores.items() if v==len(weights)}
        return top(scores,k)
class Neural:
    def __init__(self):
        import torch,faiss
        from sentence_transformers import SentenceTransformer,CrossEncoder
        torch.set_num_threads(int(os.getenv('TAX_THREADS','4')))
        faiss.omp_set_num_threads(1)
        self.model=SentenceTransformer(checkpoint(MODEL),device='cpu')
        self.cross=CrossEncoder(checkpoint(CROSS),device='cpu',max_length=256)
    def encode(self,s):
        return self.model.encode(s,normalize_embeddings=True,show_progress_bar=False,batch_size=24)
    def rerank(self,q,docs,ids):
        scores=self.cross.predict([(q,content(docs[i])) for i in ids[:20]],batch_size=20,show_progress_bar=False)
        return top(dict(zip(ids[:20],scores)),20)
class Dense:
    def __init__(self,net,docs,name):
        import faiss
        self.net=net
        inputs=['passage: '+content(d) for d in docs]
        key=hashlib.sha256((MODEL+'\n'+'\n'.join(inputs)).encode()).hexdigest()[:16]
        path=D/(name+key+'.npy')
        if not path.exists():np.save(path,net.encode(inputs))
        self.v=np.load(path)
        self.exact=faiss.IndexFlatIP(self.v.shape[1])
        self.h=faiss.IndexHNSWFlat(self.v.shape[1],24,faiss.METRIC_INNER_PRODUCT)
        self.h.hnsw.efConstruction=80
        self.h.hnsw.efSearch=64
        for idx in (self.exact,self.h):idx.add(self.v)
    def query(self,q):return self.net.encode(['query: '+q])
    def search(self,v,k=50,exact=False):
        return (self.exact if exact else self.h).search(v,min(k,len(self.v)))[1][0].tolist()
if __name__=='__main__':
    net=Neural()
    for name in ['short','long']:
        print(name,flush=True)
        Dense(net,read(name),name)
