"""Source/controlled gate: saved fixtures and source functions, no Docker or model load."""
import ast
import copy
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unicodedata
import unittest

import contracts
import pipeline

ROOT=pipeline.ROOT
CONFIG=pipeline.read(pipeline.STEP/'accepted.json')
REFERENCE=pipeline.read(pipeline.STEP/'reference.json')['responses']


class ControlledChecks(unittest.TestCase):
    def test_source_and_reference_integrity(self):
        pipeline.verify_files(ROOT,CONFIG['source_sha256'])
        self.assertEqual(pipeline.sha(pipeline.STEP/'reference.json'),CONFIG['reference_sha256'])

    def test_saved_contract_fixtures(self):
        for ref in REFERENCE:
            self.assertTrue(contracts.verify_response(ref,ref,'compare',CONFIG['tolerance']))

    def test_reject_wrong_candidate(self):
        value=copy.deepcopy(REFERENCE[0]);value['results']['reranker'][0]['product_id']='wrong'
        with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_wrong_rank_order(self):
        value=copy.deepcopy(REFERENCE[0]);value['results']['reranker'].reverse()
        with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_accept_numerical_neighbor_tie(self):
        ref=copy.deepcopy(REFERENCE[0]);ref['candidate_count']=2;ref['runtime']['request_model_batch']=2
        rows=ref['results']['bm25'][:2]
        for index,row in enumerate(rows):
            row.update(bm25_rank=index+1,reranker_rank=2-index,rank_change=2*index-1,reranker_score=.5-(1-index)*5.960464477539063e-8)
        ref['results']={'bm25':rows,'reranker':list(reversed(rows))}
        actual=copy.deepcopy(ref)
        for index,row in enumerate(actual['results']['bm25']):
            row.update(reranker_score=.5,reranker_rank=index+1,rank_change=0)
        actual['results']['reranker']=list(actual['results']['bm25'])
        self.assertTrue(contracts.verify_response(actual,ref,'compare',CONFIG['tolerance']))

    def test_reject_meaningful_inversion(self):
        value=copy.deepcopy(REFERENCE[0]);left,right=value['results']['reranker'][:2]
        left['reranker_score'],right['reranker_score']=right['reranker_score'],left['reranker_score']
        value['results']['reranker'].sort(key=lambda r:(-r['reranker_score'],r['bm25_rank']))
        by_id={}
        for rank,row in enumerate(value['results']['reranker'],1):
            row.update(reranker_rank=rank,rank_change=row['bm25_rank']-rank);by_id[row['product_id']]=row
        value['results']['bm25']=[by_id[r['product_id']] for r in value['results']['bm25']]
        with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_incorrect_actual_rank_fields(self):
        value=copy.deepcopy(REFERENCE[0]);value['results']['reranker'][0]['reranker_rank']=2
        with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_score_drift(self):
        for score in [float('nan'),float('inf'),-.5]:
            value=copy.deepcopy(REFERENCE[0]);value['results']['reranker'][0]['reranker_score']=score
            with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_wrong_model_or_index(self):
        for field in ['model_sha256','index_id']:
            value=copy.deepcopy(REFERENCE[0]);value['identities'][field]='wrong'
            with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_invented_judgment(self):
        value=copy.deepcopy(REFERENCE[0]);value['results']['bm25'][0]['judgment']='E'
        with self.assertRaises(ValueError):contracts.verify_response(value,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_bad_time(self):
        for value in [-1.,float('nan')]:
            changed=copy.deepcopy(REFERENCE[0]);changed['timing_ms']['queue']=value
            with self.assertRaises(ValueError):contracts.verify_response(changed,REFERENCE[0],'compare',CONFIG['tolerance'])

    def test_reject_corrupt_provisioned_file(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'sample').write_bytes(b'original')
            expected={'sample':pipeline.sha(root/'sample')};(root/'sample').write_bytes(b'changed')
            with self.assertRaises(ValueError):pipeline.verify_files(root,expected)

    def test_reject_path_escape(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):pipeline.checked_path(Path(directory),'../outside')

    def test_actual_source_query_bounds(self):
        # Execute only the accepted input validator's AST; this is deliberately not model/API staging.
        tree=ast.parse((ROOT/'search_api.py').read_text(encoding='utf-8'))
        selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in {'InputError','validate_query'}]
        helper=ast.parse((ROOT/'esci_bm25.py').read_text(encoding='utf-8'))
        tokenizer=next(n for n in helper.body if isinstance(n,ast.FunctionDef) and n.name=='tokens')
        token_namespace={'TOKEN_PATTERN':re.compile(r'[^\W_]+')}
        exec(compile(ast.Module(body=[tokenizer],type_ignores=[]),'frozen-tokenizer','exec'),token_namespace)
        namespace={'unicodedata':unicodedata,'bm25':SimpleNamespace(tokens=token_namespace['tokens'])}
        exec(compile(ast.Module(body=selected,type_ignores=[]),'frozen-validator','exec'),namespace)
        validate=namespace['validate_query'];error=namespace['InputError']
        self.assertEqual(validate('  café 日本語  '),'café 日本語')
        self.assertEqual(validate('x'*256),'x'*256)
        self.assertEqual(validate(' '.join(['x']*32)),' '.join(['x']*32))
        for query in ['', ' ', 'x'*257, 'line\nfeed', ' '.join(['x']*33), None]:
            with self.assertRaises(error):validate(query)

    def test_build_recipe_is_offline_and_pinned(self):
        docker=(pipeline.STEP/'Dockerfile').read_text(encoding='utf-8')
        self.assertEqual(docker.count('@sha256:2b09112b54420d2e3e814f2cbe34e8e54d32b8c5abd4e72e89cda4758fc6400a'),2)
        self.assertIn('--require-hashes',docker)
        self.assertIn('--no-index',docker)
        self.assertIn('USER 65532:65532',docker)
        self.assertNotIn('curl ',docker)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ControlledChecks))
    pipeline.write(pipeline.WORK/'controlled.json',{'tests_run':result.testsRun,'failures':len(result.failures)+len(result.errors),'scope':'Source integrity and controlled fixture/input-validator checks only. No model, catalog or real HTTP server loaded.','test_ids':unittest.defaultTestLoader.getTestCaseNames(ControlledChecks),'source_sha256':{n:pipeline.sha(pipeline.STEP/n) for n in ['test_controlled.py','pipeline.py','contracts.py','accepted.json','reference.json']}})
    sys.exit(not result.wasSuccessful())
