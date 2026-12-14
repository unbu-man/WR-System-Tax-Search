import unittest
from engine import *
from qa import questions,grade
from benchmark import score
from corpus import split
from app import App
class Test(unittest.TestCase):
    def test_digits(self):self.assertEqual(list(tokens('VAT ១០%')),['vat','10%'])
    def test_union(self):self.assertEqual(fusion([1,2],[2,3])[0],2)
    def test_sparse(self):
        docs=[dict(topic=12,title='',parent='B12',text=x) for x in ['hotel tax','boat registration']]
        s=Sparse(docs)
        for key in ['Boolean','TF-IDF','BM25']:self.assertEqual(s.search('boat',key),[1])
        self.assertEqual(s.search('uncommon'),[])
    def test_metrics(self):
        self.assertEqual(score([2,1],[2,1]),[.2,1.,1.,1.])
        self.assertEqual(score([],[]),[0,0,0,0])
    def test_split(self):
        s='អាករលើតម្លៃបន្ថែម '*33
        parts=list(split(s,120,24))
        self.assertTrue(all(a[1]>=b[0] for a,b in zip(parts,parts[1:])))
        self.assertEqual(parts[-1][1],len(s))
    def test_questions(self):
        self.assertEqual(len(questions()),30)
        self.assertEqual({int(q['topic']) for q in questions()},set(range(1,14)))
    @unittest.skipUnless((D/'short.jsonl').exists(),'run corpus.py first')
    def test_collection(self):
        a=App()
        self.assertEqual(len(a.search('')['rows']),13)
        self.assertTrue(2000<=len(a.docs)<=50000)
        self.assertEqual(len({d['id'] for d in a.docs}),len(a.docs))
        self.assertEqual(len({norm(d['text']) for d in a.docs}),len(a.docs))
        self.assertTrue(all(d['url'].startswith('https://www.tax.gov.kh/') for d in a.docs))
        self.assertEqual(a.search('អាករលើតម្លៃបន្ថែម')['rows'][0]['topic'],12)
        self.assertTrue(all(d['topic']==10 for d in a.search('tax',topic=10)['rows']))
if __name__=='__main__':unittest.main()
