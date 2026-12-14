"""Create a private CSV with retrieved evidence for human review."""
from qa import R,Path,csv,read
def export():
    out=Path('review')
    out.mkdir(exist_ok=True)
    docs={n:{d['id']:d for d in read(n)} for n in ('short','long')}
    with (R/'audit.csv').open(encoding='utf-8-sig') as src,(out/'answer_review.csv').open('x',encoding='utf-8-sig') as dst:
        rows=csv.reader(src)
        w=csv.writer(dst)
        w.writerow(next(rows)+['passage1','passage2','correct','supported','failure_type','notes'])
        for row in rows:
            cites=row[5].split()
            ev=[docs[row[0][:-1]][key]['text'] for key in cites]
            w.writerow(row+ev+['']*(6-len(ev)))
if __name__=='__main__':export()
