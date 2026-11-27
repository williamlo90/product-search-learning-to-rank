"""Offline alert controls. Synthetic inputs never enter observed probe metrics."""
import copy
import json
from pathlib import Path
import unittest
import hashlib
from metrics import summarize,percentile

ROOT=Path(__file__).resolve().parents[1];PLAN=json.loads((ROOT/'step-12/monitoring-plan.json').read_bytes())
def row(status=200,phase='operational',batch=50):
    return {'phase':phase,'status':status,'client_ms':10,'response':{'candidate_count':batch,'runtime':{'request_model_batch':batch},'timing_ms':{'retrieval':1,'rerank':5,'queue':0,'server_total':7}} if status==200 else None}
class Controls(unittest.TestCase):
    def test_nearest_rank(self):self.assertEqual(percentile(list(range(1,65)),20),61)
    def test_unevaluable(self):
        result=summarize([row()]*19,PLAN)
        self.assertTrue(all(v['state']=='unevaluable' for v in result['alert_decisions'].values()))
    def test_denominators_and_control_exclusion(self):
        rows=[row() for _ in range(20)]+[row(422,'control'),row(None,'control')]
        result=summarize(rows,PLAN);self.assertEqual(result['attempts'],20);self.assertEqual(result['rates']['service_error_rate']['numerator'],0)
    def test_http_and_transport_errors_alert(self):
        rows=[row() for _ in range(18)]+[row(503),row(None)];result=summarize(rows,PLAN)
        self.assertEqual(result['rates']['service_error_rate']['value'],.1);self.assertEqual(result['alert_decisions']['service_error_rate']['state'],'breach')
    def test_client_error_classification(self):
        result=summarize([row() for _ in range(19)]+[row(422)],PLAN)
        self.assertEqual(result['rates']['service_error_rate']['numerator'],0);self.assertEqual(result['alert_decisions']['client_error_rate']['state'],'breach')
    def test_rerank_eligibility(self):
        result=summarize([row(batch=0) for _ in range(20)]+[row() for _ in range(19)],PLAN)
        self.assertEqual(result['latency']['rerank']['n'],19);self.assertIsNone(result['latency']['rerank']['p95_ms'])
    def test_latency_breach(self):
        rows=[row() for _ in range(20)]
        for r in rows:r['response']['timing_ms']['retrieval']=251
        self.assertEqual(summarize(rows,PLAN)['alert_decisions']['retrieval_p95_ms']['state'],'breach')

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    out=ROOT/'data/step-12/controls.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'tests':result.testsRun,'failures':len(result.failures)+len(result.errors),'scope':'Offline synthetic alert/denominator controls only; excluded from operational probe data.','source_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'step-12/metrics.py']}},indent=2)+'\n',encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
