"""Use the same pagination fields as the public GDT FAQ 'show more' button."""
from fetch import soup,start,raw,base,rules,agent
import time,subprocess,json
groups={78:3,79:12,86:10,89:7,90:2,91:5,92:11,96:12,115:12,251:3,252:8,253:8,256:1,257:9,258:6,262:2,263:10,264:13,267:8,281:2}
def pages():
    main=soup('/kh/faq','kh_faq')
    for ix,h in enumerate(main.select('.faq-title')):
        ul=h.parent.select_one('ul')
        cat=int(ul['id'].split('_')[-1])
        if cat in groups:
            yield ix,cat,ul,int(ul['data-total-rows'])
def collect():
    start()
    url=base+'ajax/faqs/show-more?lang=kh'
    if not rules.can_fetch(agent,url):raise PermissionError(url)
    for ix,cat,ul,count in pages():
        for off in range(len(ul.select('.li_rows')),count,10):
            name=raw/f'{cat}_{off}'
            if name.exists():continue
            time.sleep(max(1.1,rules.crawl_delay(agent) or 0))
            payload=dict(faq_cat_id=cat,page_no=off//10+1,page_size=10,search='',group_index=ix,limit=off)
            result=subprocess.check_output(['curl','-fsS','--max-time','60','--retry','2','--retry-delay','3','-A',agent+'/1.0 (academic study)',url,'-H','Content-Type: application/json','--data',json.dumps(payload)])
            if b'faq_answer' not in result:raise ValueError((cat,off))
            name.write_bytes(result)
            print(cat,off,len(result),flush=True)
if __name__=='__main__':collect()
