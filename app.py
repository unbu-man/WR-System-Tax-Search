"""Local browser demo. Run with --neural for the additional model-based methods."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlsplit,parse_qs
from engine import Sparse,Neural,Dense,topics,read,fusion
from qa import model,answer
from pathlib import Path
import argparse,json,time
class App:
    def __init__(self,neural=False,generate=False):
        self.docs=read('short')
        self.parents={d['parent']:d for d in read('sources')}
        self.sparse=Sparse(self.docs)
        self.methods=['BM25','TF-IDF','Boolean']
        if neural:
            self.net=Neural()
            self.dense=Dense(self.net,self.docs,'short')
            self.methods+=['Dense','Hybrid','Rerank']
        self.llm=model() if generate else None
    def search(self,q,method='BM25',topic=0,ask=False):
        t=time.perf_counter()
        if method not in self.methods or topic not in range(14):raise ValueError('Invalid search setting')
        if not q:
            ids=[i for i,d in enumerate(self.docs) if d['start']==0 and (not topic or d['topic']==topic)]
        elif method in self.methods[:3]:
            ids=self.sparse.search(q,method,topic=topic)
        else:
            v=self.dense.query(q)
            dense=self.dense.search(v,len(self.docs) if topic else 50)
            if topic:dense=[i for i in dense if self.docs[i]['topic']==topic][:50]
            ids=dense if method=='Dense' else fusion(self.sparse.search(q,topic=topic),dense)
            if method=='Rerank' and ids:ids=self.net.rerank(q,self.docs,ids)
        ms=round((time.perf_counter()-t)*1000,1)
        rows=[self.docs[i] for i in ids[:(10 if q else 13)]]
        draft=''
        if ask and self.llm and q and rows:
            draft=answer(self.llm,q,rows[:2],32)+'  '+ ' '.join('['+d['id']+']' for d in rows[:2])
        return dict(ms=ms,answer=draft,rows=[{**d,'body':self.parents[d['parent']]['text']} for d in rows])
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        u=urlsplit(self.path)
        if u.path=='/':
            payload=Path('index.html').read_bytes()
            mime='text/html'
        elif u.path=='/search':
            a={k:v[0] for k,v in parse_qs(u.query).items()}
            try:
                res=app.search(a.get('q','')[:180].strip(),a.get('method','BM25'),int(a.get('topic','0')),a.get('ask')=='1')
            except ValueError:
                self.send_error(400);return
            payload=json.dumps(dict(res,topics=topics,methods=app.methods,canAsk=bool(app.llm),count=len(app.docs))).encode()
            mime='application/json'
        else:self.send_error(404);return
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ['neural','rag']:p.add_argument('--'+flag,action='store_true')
    p.add_argument('--port',type=int,default=8765)
    args=p.parse_args()
    app=App(args.neural,args.rag)
    print(f'Open http://127.0.0.1:{args.port}',flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
