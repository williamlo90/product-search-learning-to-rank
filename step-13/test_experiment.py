"""Small independent controls for ties, incomplete judgments and stale caches."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import torch
from dense import encode_all,top_cpu,top_cuda
from evaluation import evaluate

ROOT=Path(__file__).resolve().parents[1]
class FakeEncoder:
    device='cpu'
    def encode(self,texts,length):return torch.nn.functional.normalize(torch.ones((len(texts),384)),dim=1)
class Controls(unittest.TestCase):
    def test_complete_tie_group(self):
        scores=np.array([1.,1.,1.,.9],dtype=np.float32)
        self.assertEqual(top_cpu(scores,2).tolist(),[0,1])
        self.assertEqual(top_cuda(torch.tensor(scores),2).tolist(),[0,1])
    def test_exact_topk_reference(self):
        rng=np.random.default_rng(4);scores=rng.normal(size=200).astype(np.float32);scores[:5]=3
        expected=np.lexsort((np.arange(len(scores)),-scores))[:10]
        self.assertEqual(top_cpu(scores,10).tolist(),expected.tolist())
    def test_cache_contract_rejects_changed_input_or_length(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'vectors.npy';identity={'plan':'a','text':'b','model':'c'}
            first=encode_all(FakeEncoder(),['a','b'],64,p,'PRODUCT',cache_identity=identity)
            self.assertEqual(first,encode_all(FakeEncoder(),['a','b'],64,p,'PRODUCT',cache_identity=identity))
            for key in identity:
                changed=dict(identity);changed[key]='different'
                with self.assertRaises(AssertionError):encode_all(FakeEncoder(),['a','b'],64,p,'PRODUCT',cache_identity=changed)
            with self.assertRaises(AssertionError):encode_all(FakeEncoder(),['a','b'],128,p,'PRODUCT',cache_identity=identity)
    def test_known_positive_outside_catalog_stays_in_denominator(self):
        queries=pd.DataFrame({'query_id':[1,2]});qrels=pd.DataFrame({'query_id':[1,1,2],'product_id':['a','missing','s'],'esci_label':['E','E','S']})
        per,cover,summary=evaluate(queries,{1:['unknown','a'],2:['s']},qrels,['a','s'],'test','fixture')
        row=next(r for r in summary if r['k']==10 and r['relevance']=='exact')
        self.assertEqual(row['macro_recall'],.5);self.assertEqual(row['known_positive_catalog_coverage'],.5);self.assertEqual(row['no_positive_queries'],1)
        self.assertEqual(int(cover.unjudged_returned.sum()),1)
    def test_coverage_is_per_k(self):
        queries=pd.DataFrame({'query_id':[1]});qrels=pd.DataFrame({'query_id':[1,1],'product_id':['a','b'],'esci_label':['E','E']})
        head=['a']+[f'u{i}' for i in range(9)]+['b']
        _,_,summary=evaluate(queries,{1:head},qrels,head,'test','fixture');byk={r['k']:r for r in summary if r['relevance']=='exact'}
        self.assertEqual(byk[10]['judged_returned'],1);self.assertEqual(byk[20]['judged_returned'],2)
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    (ROOT/'data/step-13/controls.json').write_text(json.dumps({'tests':result.testsRun,'failures':len(result.failures)+len(result.errors),'scope':'Independent small fixture controls; no model download or training.'},indent=2)+'\n',encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
