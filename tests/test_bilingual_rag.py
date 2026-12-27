"""Pruebas del flujo bilingüe sin servidor, modelos ni índice vectorial."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rag


class BilingualRAGTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Mock()
        self.retriever.search.return_value = [{
            'chunk_id': 'doc_2504.03160_c00', 'doc_id': 'doc_2504.03160',
            'title': 'Test', 'chunk_idx': 0, 'text': 'A passage about web search.',
        }]
        self.retriever.dense.search.return_value = [{'score': 0.8}]
        self.system = rag.RAG(retriever=self.retriever, retriever_name=rag.DEMO_RETRIEVER,
                              threshold=0.6)
        self.spanish = '¿Qué artículos estudian la búsqueda en la web?'
        self.english = 'Which papers study web search?'

    def check_search(self, text):
        self.retriever.search.assert_called_once_with(text, k=rag.K)
        self.retriever.dense.search.assert_called_once_with(text, k=1)

    @patch('rag.chat')
    def test_spanish_translates_only_for_retrieval(self, chat):
        chat.side_effect = ['  ' + self.english + '\n', 'Respuesta en español']
        result = self.system.answer(self.spanish)
        self.check_search(self.english)
        self.assertEqual(result['lang'], 'es')
        self.assertEqual(result['query'], self.spanish)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args_list[0].args[1], 'qwen3:8b')
        self.assertIn(self.spanish, chat.call_args.args[0][-1]['content'])
        self.assertIn('Spanish', chat.call_args.args[0][-1]['content'])

    @patch('rag.chat')
    def test_english_skips_translation(self, chat):
        chat.return_value = 'Answer in English'
        result = self.system.answer(self.english)
        self.check_search(self.english)
        self.assertEqual(result['lang'], 'en')
        chat.assert_called_once()
        self.assertIn(self.english, chat.call_args.args[0][-1]['content'])

    @patch('rag.chat')
    def test_abstention_in_both_languages(self, chat):
        self.retriever.dense.search.return_value = [{'score': 0.4}]
        chat.return_value = self.english
        for lang, question in [('es', self.spanish), ('en', self.english)]:
            with self.subTest(lang=lang):
                chat.reset_mock()
                self.retriever.reset_mock()
                result = self.system.answer(question)
                self.check_search(self.english)
                self.assertTrue(result['skipped_llm'])
                self.assertEqual(result['answer'], rag.E.ABSTAIN[lang])
                self.assertEqual(chat.call_count, int(lang == 'es'))

    @patch('rag.chat')
    def test_translation_failure_uses_original_and_logs_warning(self, chat):
        for failure in (RuntimeError('timeout'), '', '  \n', None):
            with self.subTest(failure=failure):
                self.retriever.reset_mock()
                chat.reset_mock()
                chat.side_effect = [failure, 'Respuesta']
                with self.assertLogs('rag', level='WARNING') as logs:
                    result = self.system.answer(self.spanish)
                self.check_search(self.spanish)
                self.assertEqual(result['answer'], 'Respuesta')
                self.assertIn('pregunta original', logs.output[0])
                self.assertNotIn(self.spanish, logs.output[0])

    @patch('rag.chat', side_effect=RuntimeError('generation failed'))
    def test_generation_failure_is_not_a_translation_failure(self, chat):
        with self.assertRaisesRegex(RuntimeError, 'generation failed'):
            self.system.answer(self.english)
        chat.assert_called_once()

    @patch('rag.chat')
    def test_calibration_only_reads_calibration_sets_and_translates_spanish(self, chat):
        english = [{'qid': 'a', 'query': 'Known', 'answerable': True},
                   {'qid': 'b', 'query': 'Unknown', 'answerable': False}]
        spanish = [{'qid': 'es_a', 'query': 'Conocido', 'answerable': True},
                   {'qid': 'es_b', 'query': 'Desconocido', 'answerable': False}]
        chat.side_effect = ['Known translated', 'Unknown translated']
        self.retriever.dense.search.side_effect = [[{'score': v}] for v in (0.9, 0.4, 0.8, 0.2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'threshold.json'
            with patch.object(rag, 'BILINGUAL_THRESHOLD_FILE', path), \
                    patch.object(rag.utils, 'read_jsonl', side_effect=[english, spanish]) as read:
                rag.calibrate_bilingual(self.system)
                self.assertAlmostEqual(rag.load_threshold(path), 0.6)
            self.assertEqual([Path(c.args[0]).name for c in read.call_args_list],
                             ['abstention_calibration.jsonl', 'abstention_calibration_es.jsonl'])
        self.assertEqual([c.args[0] for c in self.retriever.dense.search.call_args_list],
                         ['Known', 'Unknown', 'Known translated', 'Unknown translated'])
        self.retriever.search.assert_not_called()


if __name__ == '__main__':
    unittest.main()
