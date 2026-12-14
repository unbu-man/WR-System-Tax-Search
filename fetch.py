"""Fetch public GDT content, sequentially. Raw responses stay local."""
from pathlib import Path
from urllib.robotparser import RobotFileParser
from urllib.parse import urljoin,urlsplit
import subprocess,time,json
from bs4 import BeautifulSoup
base='https://www.tax.gov.kh/'
agent='TaxSearchStudy'
raw=Path('data/raw')
raw.mkdir(parents=True,exist_ok=True)
def fetch(link,label):
    path=raw/label
    url=urljoin(base,link)
    if urlsplit(url).netloc!='www.tax.gov.kh' or not url.startswith(base):
        raise ValueError(url)
    if not path.exists():
        if label!='robots':
            if not rules.can_fetch(agent,url):raise PermissionError(url)
            time.sleep(max(1.1,rules.crawl_delay(agent) or 0))
        tmp=path.with_suffix('.partial')
        subprocess.run(['curl','--fail','--silent','--show-error','--max-time','60',
                        '--retry','2','--retry-delay','3','-A',agent+'/1.0 (academic study)',url,'-o',str(tmp)],check=True)
        if tmp.stat().st_size<30:raise ValueError('Empty response '+url)
        tmp.replace(path)
    return path.read_text(encoding='utf-8')
def soup(link,label):return BeautifulSoup(fetch(link,label),'lxml')
rules=RobotFileParser()
def start():
    rules.parse(fetch('/robots.txt','robots').splitlines())
def crawl():
    start()
    pages=[soup('/'+lang+'/tax-types-briefly',lang+'_tax-types-briefly') for lang in ['kh','en']]
    rows=[[tr for tr in p.select('tr') if tr.select_one('td a[href*="article"]')] for p in pages]
    assert len(rows[0])==len(rows[1])==13,'GDT directory changed'
    topics=[]
    for i,(km,en) in enumerate(zip(*rows),1):
        link=km.select_one('a')['href']
        topics.append(dict(id=i,km=km.select('td')[2].get_text(strip=True),en=en.select('td')[2].get_text(strip=True),
            date=en.select('td')[1].get_text(strip=True),url=urljoin(base,link)))
    Path('data/topics.json').write_text(json.dumps(topics,ensure_ascii=False,indent=2))
    for t in topics:
        a=soup(t['url'],f"brief{t['id']}")
        print(t['id'],t['en'],len(a.select_one('.content_detail_article').get_text(strip=True)),flush=True)
    soup('/kh/faq','kh_faq')
if __name__=='__main__':crawl()
