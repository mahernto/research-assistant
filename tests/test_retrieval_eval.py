"""Pruebas del límite por artículo, el índice de resúmenes y el juez por afirmaciones, sin modelos ni servidor."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import evaluation as E
import rag
import retrieval_extras as X
import tune_retrieval as T


def hit(doc, n):
    return {'doc_id': doc, 'chunk_id': f'{doc}_c{n:02d}', 'title': f'Title {doc}', 'text': f'text {n}', 'score': 1.0}


class LimitPerDocTests(unittest.TestCase):
    def test_caps_and_keeps_order(self):
        hits = [hit('a', 0), hit('a', 1), hit('a', 2), hit('b', 0), hit('c', 0)]
        ids = [h['chunk_id'] for h in X.limit_per_doc(hits, 3, 1)]
        self.assertEqual(ids, ['a_c00', 'b_c00', 'c_c00'])
        self.assertEqual(len(X.limit_per_doc(hits, 3, None)), 3)

    def test_fills_when_there_are_not_enough_documents(self):
        hits = [hit('a', 0), hit('a', 1), hit('b', 0)]
        ids = [h['chunk_id'] for h in X.limit_per_doc(hits, 3, 1)]
        self.assertEqual(ids, ['a_c00', 'a_c01', 'b_c00'])

    def test_rerank_retriever_applies_cap_and_title(self):
        hybrid, reranker = Mock(), Mock()
        hybrid.search.return_value = [hit('a', 0), hit('a', 1), hit('b', 0)]
        reranker.score.return_value = np.array([0.9, 0.8, 0.1])
        out = X.RerankRetriever(hybrid, reranker, max_per_doc=1, title=True).search('q', k=2)
        self.assertEqual([h['chunk_id'] for h in out], ['a_c00', 'b_c00'])
        self.assertTrue(reranker.score.call_args.args[1][0].startswith('Title a\n'))


class AbstractIndexTests(unittest.TestCase):
    def test_boost_goes_to_every_chunk_of_the_closest_documents(self):
        docs = pd.DataFrame({'doc_id': ['a', 'b']})
        chunks = pd.DataFrame({'doc_id': ['a', 'a', 'b']})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'abstracts.npy'
            np.save(path, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
            boost = X.AbstractIndex(docs, chunks, path=str(path), depth=1).boost(np.array([0.0, 1.0]))
        np.testing.assert_allclose(boost, [0.0, 0.0, 1 / 61])


class ClaimsTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(E.parse_claims('<think>x</think>{"claims": [" a ", ""]}'), ['a'])
        self.assertIsNone(E.parse_claims('no json'))
        self.assertIs(E.parse_support('{"reasoning": "", "supported": false}'), False)
        self.assertIsNone(E.parse_support('{"supported": "yes"}'))

    def test_judgement(self):
        self.assertEqual(E.claims_judgement(['a', 'b'], [True, True])['verdict'], 'FAITHFUL')
        j = E.claims_judgement(['a', 'b'], [True, False])
        self.assertEqual((j['verdict'], j['score'], j['unsupported_claims']), ('PARTIAL', 0.5, ['b']))

    @patch('rag.chat')
    def test_judge_claims_one_call_per_claim(self, chat):
        chat.side_effect = ['{"claims": ["a", "b"]}', '{"reasoning": "", "supported": true}',
                            '{"reasoning": "", "supported": false}']
        judgement, _ = rag.judge_claims({'query': 'q', 'context': 'c', 'answer': 'x'}, 'judge')
        self.assertEqual(judgement['score'], 0.5)
        self.assertEqual(chat.call_count, 3)


class ConfigAndMetricsTests(unittest.TestCase):
    def test_config_changes_the_result_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rag, 'RETRIEVAL_FILE', str(Path(tmp) / 'c.json')):
            before = rag.run_tag(retriever=rag.DEMO_RETRIEVER, temperature=0)
            Path(rag.RETRIEVAL_FILE).write_text('{"abstracts": true, "title_rerank": false, "max_per_doc": 2}')
            self.assertNotEqual(before, rag.run_tag(retriever=rag.DEMO_RETRIEVER, temperature=0))
        self.assertTrue(rag.run_tag(retriever='hybrid', temperature=0.2).endswith('_hybrid_k5_t0.2'))
        self.assertTrue(rag.run_tag(retriever='hybrid', temperature=0).endswith('_hybrid_k5'))

    def test_metrics_with_several_relevant_documents(self):
        recall5, recall10, mrr, ndcg = T.doc_metrics(['x', 'a', 'b'], {'a', 'b'})
        self.assertEqual((recall5, recall10, mrr), (1.0, 1.0, 0.5))
        self.assertLess(ndcg, 1.0)
        self.assertEqual(T.context_metrics(['a', 'a', 'x'], {'a', 'b'}), [1.0, 0.5, 2.0])


if __name__ == '__main__':
    unittest.main()
