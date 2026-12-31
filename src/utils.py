"""Funciones compartidas entre hitos: carga de datos, recuperación dispersa, LLM y evaluación.

Se extraen de `milestone_1.ipynb` sin cambiar su comportamiento, para que el Hito 2 compare
la recuperación densa con exactamente el mismo baseline y el mismo procedimiento de evaluación.

Uso típico desde un notebook en la raíz del repositorio:

    import sys; sys.path.insert(0, 'src')
    import utils
    docs_df, chunks_df = utils.load_corpus()
    queries = utils.load_queries()
    sparse = utils.SparseIndex(chunks_df)            # TF-IDF y BM25 del Hito 1
    ev = utils.Evaluator(docs_df, chunks_df, queries)
    res, doc_rank, chunk_rank = ev.evaluate(sparse.score_queries(queries, 'bm25'))
"""
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

import corpus_builder
from corpus_builder import TOPICS, URL_RE, EMAIL_RE, read_jsonl, write_jsonl

# --------------------------------------------------------------------------------------------------
# Configuración (mismos valores que el Hito 1)
# --------------------------------------------------------------------------------------------------
SEED = 42

PROJECT_DIR = corpus_builder.PROJECT_ROOT
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MANIFEST_FILE = os.path.join(DATA_DIR, 'corpus.jsonl')
CHUNKS_DIR = os.path.join(DATA_DIR, 'chunks')
QUESTIONS_DIR = os.path.join(DATA_DIR, 'queries')                 # todas las preguntas, por tipo
QUERIES_DIR = os.path.join(QUESTIONS_DIR, 'queries')              # consultas de búsqueda: test, desarrollo y test final
LINES_DIR = os.path.join(QUESTIONS_DIR, 'research_lines')         # líneas de investigación
ABSTENTION_DIR = os.path.join(QUESTIONS_DIR, 'abstention')        # sin respuesta (test) y calibración del umbral
DSPY_DIR = os.path.join(QUESTIONS_DIR, 'dspy')                    # entrenamiento de DSPy
RESULTS_DIR = os.path.join(DATA_DIR, 'results')                   # resultados guardados, por tipo
ANSWERS_DIR = os.path.join(RESULTS_DIR, 'answers')                # respuestas del LLM, por conjunto de preguntas
JUDGE_DIR = os.path.join(RESULTS_DIR, 'judge')                    # veredictos del juez
REVIEW_DIR = os.path.join(RESULTS_DIR, 'human_review')            # valoraciones a mano
RETRIEVAL_DIR = os.path.join(RESULTS_DIR, 'retrieval')            # rankings y métricas de la recuperación
TUNING_DIR = os.path.join(RETRIEVAL_DIR, 'tuning')                # ajustes de la configuración elegida
CONFIG_DIR = os.path.join(RESULTS_DIR, 'config')                  # umbrales y configuración elegida
CACHE_DIR = os.path.join(RESULTS_DIR, 'cache')                    # HyDE, traducciones y re-ranking
QUERIES_FILE = os.path.join(QUERIES_DIR, 'queries.jsonl')
LEMMAS_FILE = os.path.join(CHUNKS_DIR, 'chunk_lemmas.jsonl')

# Preprocesado
VALID_POS = {'NOUN', 'VERB', 'ADJ', 'PROPN'}
SPECIFIC_STW = {'paper', 'propose', 'present', 'show', 'use', 'method', 'approach', 'result', 'et', 'al',
                'fig', 'figure', 'table', 'section', 'arxiv', 'preprint', 'work', 'study', 'eq', 'equation',
                'appendix', 'github', 'http', 'https', 'www', 'com', 'org'}
PHRASES_MIN_COUNT, PHRASES_THRESHOLD = 5, 20
NO_BELOW, NO_ABOVE = 5, 0.5  # Frecuencia documental calculada sobre fragmentos.

# Recuperación y evaluación
BM25_K1, BM25_B = 1.5, 0.75
KS = (5, 10)
MAX_DEPTH = 100

# LLM
UC3M_URL = 'https://yiyuan.tsc.uc3m.es/api/generate'
OLLAMA_URL = 'http://localhost:11434/api/generate'
VERIFY_SSL = False  # Activar cuando el servidor disponga de un certificado válido.
API_KEY_ENV = 'UC3M_LLM_KEY'  # Nombre exigido en el Hito 2 (en el Hito 1 era UC3M_API_KEY).


# --------------------------------------------------------------------------------------------------
# Carga de datos
# --------------------------------------------------------------------------------------------------
def chunks_path(topic, chunks_dir=CHUNKS_DIR):
    return corpus_builder.chunks_path(chunks_dir, topic)


def load_corpus(project_dir=PROJECT_DIR):
    """Devuelve (docs_df, chunks_df) y comprueba que el índice corresponde a data/corpus.jsonl.

    Si faltan los fragmentos, los genera con corpus_builder a partir de data/txt/.
    El orden de chunks_df (tema a tema, como en el Hito 1) es el que usan todas las matrices de puntuaciones.
    """
    manifest = os.path.join(project_dir, 'data', 'corpus.jsonl')
    chunks_dir = os.path.join(project_dir, 'data', 'chunks')
    if not (os.path.exists(manifest) and all(os.path.exists(chunks_path(t, chunks_dir)) for t in TOPICS)):
        corpus_builder.build(project_dir)

    docs_df = pd.DataFrame(read_jsonl(manifest))
    chunks_df = pd.DataFrame([r for t in TOPICS for r in read_jsonl(chunks_path(t, chunks_dir))])

    assert docs_df['doc_id'].is_unique, 'doc_id duplicados en el manifiesto'
    assert chunks_df['chunk_id'].is_unique, 'chunk_id duplicados'
    assert set(chunks_df['doc_id']) == set(docs_df['doc_id']), \
        'el índice no corresponde a data/corpus.jsonl: borrad data/chunks y ejecutad python src/corpus_builder.py'
    per_doc = chunks_df.groupby('doc_id')
    assert per_doc.size().eq(per_doc['n_chunks_doc'].first()).all(), \
        'índice incompleto: ejecutad python src/corpus_builder.py'
    return docs_df, chunks_df


def load_queries(path=QUERIES_FILE):
    queries = read_jsonl(path)
    assert queries, f'{path} está vacío'
    return queries


# --------------------------------------------------------------------------------------------------
# Preprocesado léxico (spaCy + n-gramas de Gensim), idéntico al Hito 1
# --------------------------------------------------------------------------------------------------
CITE_PAREN = re.compile(r'\([^()]{0,120}?\b(?:19|20)\d{2}[a-z]?\)')  # Ejemplo: (Smith et al., 2020)
CITE_BRACKET = re.compile(r'\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]')  # Ejemplos: [12], [3, 5]

_nlp = [None]


def get_nlp():
    """Pipeline de spaCy (se carga una sola vez)."""
    if _nlp[0] is None:
        import spacy
        _nlp[0] = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    return _nlp[0]


def wrangle_text(text):
    """Normaliza Unicode, elimina enlaces y citas y compacta espacios."""
    text = unicodedata.normalize('NFKC', text)
    for pattern in (URL_RE, EMAIL_RE, CITE_PAREN, CITE_BRACKET):
        text = pattern.sub(' ', text)
    return ' '.join(text.split())


def keep_token(tk):
    """True si el token es alfabético, de categoría válida, no es stopword y su lema tiene más de una letra."""
    lemma = tk.lemma_.lower()
    return (tk.is_alpha and tk.pos_ in VALID_POS and not tk.is_stop
            and len(lemma) > 1 and lemma not in SPECIFIC_STW)


def prepare_data(texts, batch_size=64, progress=True):
    """Lista de textos -> lista de listas de lemas filtrados."""
    nlp = get_nlp()
    wrangled = [wrangle_text(t) for t in texts]
    docs = nlp.pipe(wrangled, batch_size=batch_size)
    if progress:
        docs = tqdm(docs, total=len(wrangled), desc='spaCy')
    return [[tk.lemma_.lower() for tk in doc if keep_token(tk)] for doc in docs]


def lemma_signature(chunks_df, chunks_dir=CHUNKS_DIR):
    """Configuración con la que se generó la caché de lemas; si cambia algo, la caché se invalida."""
    import spacy
    return {'spacy': spacy.__version__, 'model': str(get_nlp().meta.get('version')), 'pos': sorted(VALID_POS),
            'stopwords': sorted(SPECIFIC_STW), 'chunks': len(chunks_df), 'first': chunks_df['chunk_id'].iloc[0],
            'index_sha256': corpus_builder.chunk_index_fingerprint(chunks_dir), 'smoke': None}


def load_chunk_lemmas(chunks_df, lemmas_file=LEMMAS_FILE, chunks_dir=CHUNKS_DIR):
    """Lemas de cada fragmento: los lee de la caché del Hito 1 si es válida; si no, los recalcula y la guarda."""
    signature = lemma_signature(chunks_df, chunks_dir)
    if os.path.exists(lemmas_file):
        rows = read_jsonl(lemmas_file)
        if rows and rows[0] == signature and len(rows) == len(chunks_df) + 1:
            return rows[1:]
        print('La caché de lemas no corresponde al índice actual: se recalcula')
    lemmas = prepare_data(chunks_df['text'].tolist())
    write_jsonl(lemmas_file, [signature] + lemmas)
    return lemmas


# --------------------------------------------------------------------------------------------------
# Recuperación dispersa: TF-IDF + coseno y BM25 (baselines del Hito 1)
# --------------------------------------------------------------------------------------------------
class SparseIndex:
    """Vocabulario, TF-IDF y BM25 sobre los fragmentos, con la misma configuración que el Hito 1.

    Las puntuaciones se devuelven como arrays de n_chunks en el orden de chunks_df.
    """

    def __init__(self, chunks_df, chunk_lemmas=None, k1=BM25_K1, b=BM25_B):
        from gensim.models.phrases import Phrases
        from gensim.corpora import Dictionary
        from gensim.models import TfidfModel
        from gensim.matutils import corpus2csc

        if chunk_lemmas is None:
            chunk_lemmas = load_chunk_lemmas(chunks_df)
        self.phrase_model = Phrases(chunk_lemmas, min_count=PHRASES_MIN_COUNT, threshold=PHRASES_THRESHOLD)
        self.corpus = [self.phrase_model[doc] for doc in chunk_lemmas]
        self.D = Dictionary(self.corpus)
        self.D.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)

        chunk_bow = [self.D.doc2bow(doc) for doc in self.corpus]
        self.n_chunks, self.n_terms = len(chunk_bow), len(self.D)
        self.tfidf = TfidfModel(chunk_bow)
        self.X_tfidf = corpus2csc(self.tfidf[chunk_bow], num_terms=self.n_terms, num_docs=self.n_chunks).T.tocsr()

        self.corpus_bm25 = [[t for t in doc if t in self.D.token2id] for doc in self.corpus]
        self.bm25 = self.build_bm25(k1, b)
        self.bm25_label = f'BM25 (k1={k1}, b={b})'

    def build_bm25(self, k1=BM25_K1, b=BM25_B):
        """Índice BM25 (variante de Lucene) sobre los fragmentos."""
        import bm25s
        model = bm25s.BM25(k1=k1, b=b, method='lucene')
        model.index(self.corpus_bm25, show_progress=False)
        return model

    def preprocess(self, texts, progress=False):
        """Textos nuevos (consultas) -> listas de términos con el mismo pipeline que los fragmentos."""
        return [self.phrase_model[tokens] for tokens in prepare_data(texts, progress=progress)]

    def tfidf_scores(self, tokens):
        """Similitud coseno TF-IDF entre una consulta (lista de términos) y todos los fragmentos."""
        vec = np.zeros(self.n_terms)
        for term_id, weight in self.tfidf[self.D.doc2bow(tokens)]:
            vec[term_id] = weight
        return self.X_tfidf @ vec

    def bm25_scores(self, tokens, model=None):
        """Puntuación BM25 de todos los fragmentos (cada término distinto cuenta una vez)."""
        terms = list(dict.fromkeys(t for t in tokens if t in self.D.token2id))
        if not terms:
            return np.zeros(self.n_chunks)
        return (model or self.bm25).get_scores(terms)

    def score_queries(self, queries, method='bm25'):
        """Matriz (n_consultas x n_chunks) para una lista de consultas (dicts con 'query' o strings)."""
        texts = [q['query'] if isinstance(q, dict) else q for q in queries]
        fn = self.bm25_scores if method == 'bm25' else self.tfidf_scores
        return np.vstack([fn(t) for t in self.preprocess(texts)])


# --------------------------------------------------------------------------------------------------
# Evaluación a nivel de documento (Recall@K, MRR) y a nivel de fragmento
# --------------------------------------------------------------------------------------------------
def recalls_at_k(rankings, relevants, k):
    """Recall@K de cada consulta."""
    return np.array([len(set(r[:k]) & rel) / len(rel) for r, rel in zip(rankings, relevants)])


def reciprocal_ranks(rankings, relevants, k=None):
    """1/posición del primer relevante de cada consulta (0 si no aparece; k=None: sin corte)."""
    return np.array([next((1 / pos for pos, d in enumerate(r[:k], 1) if d in rel), 0.0)
                     for r, rel in zip(rankings, relevants)])


def recall_at_k(rankings, relevants, k):
    return float(recalls_at_k(rankings, relevants, k).mean())


def mrr(rankings, relevants, k=None):
    return float(reciprocal_ranks(rankings, relevants, k).mean())


def chunk_hit_at_k(chunk_rankings, source_chunks, k):
    return float(np.mean([s in r[:k] for r, s in zip(chunk_rankings, source_chunks)]))


def rank_in(ranking, doc_id):
    """Posición (1 = primero) del documento en el ranking; inf si no se recupera."""
    return ranking.index(doc_id) + 1 if doc_id in ranking else np.inf


def bootstrap(values, n_boot=5000, seed=SEED):
    """Media e intervalo de confianza al 95 % por bootstrap sobre las consultas."""
    values = np.asarray(values, float)
    idx = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return values.mean(), lo, hi


class Evaluator:
    """Convierte puntuaciones de fragmentos en rankings de artículos y calcula las métricas del Hito 1.

    Cada artículo recibe la puntuación máxima de sus fragmentos. Solo entran en el ranking los artículos
    con puntuación > 0, así que un método que solo puntúe un top-n de fragmentos (p. ej. una base vectorial)
    debe dejar el resto a 0 y tener similitudes positivas.
    """

    def __init__(self, docs_df, chunks_df, queries):
        self.doc_ids = docs_df['doc_id'].tolist()
        self.chunk_ids = chunks_df['chunk_id'].to_numpy()
        self.chunk_doc_idx = chunks_df['doc_id'].map({d: i for i, d in enumerate(self.doc_ids)}).to_numpy()
        self.queries = queries
        self.relevants = [set(q['relevant_ids']) for q in queries]
        self.source_chunks = [q.get('source_chunk') for q in queries]

    def top_docs(self, chunk_scores, k=None):
        """Artículos con puntuación positiva, ordenados por la máxima de sus fragmentos (k=None: ranking completo)."""
        scores = np.full(len(self.doc_ids), -np.inf)
        np.maximum.at(scores, self.chunk_doc_idx, chunk_scores)
        order = np.argsort(-scores, kind='stable')[:k]
        return [self.doc_ids[i] for i in order if scores[i] > 0]

    def top_chunks(self, chunk_scores, k=MAX_DEPTH):
        order = np.argsort(-chunk_scores, kind='stable')[:k]
        return [self.chunk_ids[i] for i in order if chunk_scores[i] > 0]

    def evaluate(self, scores):
        """scores: matriz (n_consultas x n_chunks). Devuelve (métricas, rankings de artículos, rankings de fragmentos)."""
        doc_rank = [self.top_docs(s) for s in scores]
        chunk_rank = [self.top_chunks(s) for s in scores]
        res = {f'Recall@{k}': recall_at_k(doc_rank, self.relevants, k) for k in KS}
        res['MRR'] = mrr(doc_rank, self.relevants)  # sobre el ranking completo, sin corte
        res.update({f'Fragmento origen @{k}': chunk_hit_at_k(chunk_rank, self.source_chunks, k) for k in KS})
        return res, doc_rank, chunk_rank


# --------------------------------------------------------------------------------------------------
# LLM (servidor de la UC3M u Ollama local)
# --------------------------------------------------------------------------------------------------
_api_key = [None]


def api_key():
    """Clave del servidor UC3M: variable de entorno, secretos de Colab o teclado. Nunca se guarda en disco."""
    if _api_key[0] is None:
        key = os.environ.get(API_KEY_ENV) or os.environ.get('UC3M_API_KEY')
        if not key:
            try:
                from google.colab import userdata
                key = userdata.get(API_KEY_ENV)
            except Exception:
                key = None
        if not key:
            import getpass
            key = getpass.getpass(f'API key del servidor UC3M ({API_KEY_ENV}): ')
        _api_key[0] = key
    return _api_key[0]


if not VERIFY_SSL:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def call_llm(prompt, model, backend='uc3m', temperature=0.2, retries=3):
    """Envía un prompt a /api/generate (UC3M u Ollama) y devuelve el texto de la respuesta."""
    url = UC3M_URL if backend == 'uc3m' else OLLAMA_URL
    headers = {'X-API-KEY': api_key()} if backend == 'uc3m' else {}
    payload = {'model': model, 'prompt': prompt, 'stream': False,
               'options': {'temperature': temperature, 'seed': SEED}}
    error = None
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=180, verify=VERIFY_SSL)
            r.raise_for_status()
            return r.json()['response']
        except (requests.RequestException, KeyError, ValueError) as e:
            error = type(e).__name__
            time.sleep(2 ** attempt)
    raise RuntimeError(f'El LLM no responde ({error})')


def strip_thinking(text):
    """Quita los bloques <think>...</think> de modelos con razonamiento (p. ej. qwen3)."""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
