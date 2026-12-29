"""Mejoras de la recuperación del Hito 2 (secciones 2.5-2.7 de milestone_2.ipynb).

- Re-ranking: un cross-encoder (BAAI/bge-reranker-v2-m3, multilingüe) puntúa juntos consulta y fragmento para los
  RERANK_DEPTH primeros fragmentos de la búsqueda híbrida y los reordena. Solo cambia el orden de lo que la primera
  etapa ya encontró: no puede recuperar lo que se quedó fuera.
- HyDE (Gao et al., 2023): el LLM escribe un pasaje hipotético que responde a la consulta (rag.run_hyde) y se busca
  ese pasaje en lugar de la consulta. Acerca el vocabulario de la consulta al de los artículos y, con consultas en
  español, la lleva al inglés de la colección.
- Límite por artículo: como mucho max_per_doc fragmentos del mismo artículo entre los K del contexto.
- Índice de resúmenes: título + resumen de cada artículo como tercer ranking en el RRF (AbstractIndex).
- Recall del contexto: si el artículo relevante está entre los K fragmentos que de verdad recibe el LLM.

Todas las funciones de evaluación devuelven matrices (n_consultas, n_chunks) en el orden de chunks_df, como las de la
sección 2, para evaluarlas con el mismo utils.Evaluator.
"""
import hashlib
import json
import os

import numpy as np
from tqdm.auto import tqdm

import dense
import utils

RERANK_MODEL = 'BAAI/bge-reranker-v2-m3'
RERANK_DEPTH = 50          # fragmentos de la primera etapa que se re-puntúan (valor de las transparencias)
RERANK_MAX_LENGTH = 1024   # consulta + fragmento (~520 tokens de mediana; el p95 de los fragmentos es ~660)
RERANK_BATCH = 16
CACHE_DIR = os.path.join(utils.DATA_DIR, 'results')
ABSTRACTS_FILE = os.path.join(dense.EMB_DIR, f'{dense.DEFAULT_MODEL}_abstracts.npy')
ABSTRACT_DEPTH = 100       # artículos (por su resumen) que suman en la fusión


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Reranker:
    """Cross-encoder: puntuación de relevancia en [0, 1] de cada par (consulta, fragmento)."""

    def __init__(self, name=RERANK_MODEL, max_length=RERANK_MAX_LENGTH):
        from sentence_transformers import CrossEncoder
        self.name = name
        self.model = CrossEncoder(name, max_length=max_length, device=dense.device())
        if self.model.model.device.type != 'cpu':
            self.model.model.half()

    def score(self, query, texts):
        """list[str] (n) -> np.ndarray (n,) en [0, 1]."""
        s = np.asarray(self.model.predict([(query, t) for t in texts], batch_size=RERANK_BATCH,
                                          show_progress_bar=False), dtype=np.float64).ravel()
        return s if (s.min() >= 0 and s.max() <= 1) else _sigmoid(s)   # algunas versiones devuelven logits


def limit_per_doc(items, k, max_per_doc=None, key=lambda h: h['doc_id']):
    """Los k primeros de items (ya ordenados) con como mucho max_per_doc por artículo, sin cambiar el orden.

    Si con el límite no se llega a k, se completa con los descartados mejor situados."""
    if max_per_doc is None:
        return list(items[:k])
    chosen, skipped, count = [], [], {}
    for i, item in enumerate(items):
        doc = key(item)
        if count.get(doc, 0) < max_per_doc:
            chosen.append(i)
            count[doc] = count.get(doc, 0) + 1
            if len(chosen) == k:
                break
        else:
            skipped.append(i)
    chosen += skipped[:k - len(chosen)]
    return [items[i] for i in sorted(chosen)]


def rerank_text(title, text, with_title):
    """Texto que puntúa el cross-encoder: el fragmento, opcionalmente precedido del título de su artículo."""
    return f'{title}\n{text}' if with_title else text


class AbstractIndex:
    """Índice de artículos: embedding de «título. resumen». Los fragmentos de los ABSTRACT_DEPTH artículos más
    parecidos a la consulta suman 1 / (RRF_K + posición del artículo), como un tercer método en el RRF."""

    def __init__(self, docs_df, chunks_df, dense_retriever=None, path=ABSTRACTS_FILE, depth=ABSTRACT_DEPTH):
        self.depth = depth
        if os.path.exists(path):
            emb = np.load(path)
        else:
            texts = [dense_retriever.cfg['passage_prefix'] + f'{t}. {a}'
                     for t, a in zip(docs_df['title'], docs_df['abstract'])]
            emb = dense_retriever.model.encode(texts, batch_size=dense_retriever.cfg['batch_size'],
                                               normalize_embeddings=True, convert_to_numpy=True,
                                               show_progress_bar=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, emb.astype(np.float32))
        assert len(emb) == len(docs_df), f'{path} no corresponde al corpus: borradlo y volved a lanzarlo'
        self.emb = emb.astype(np.float32)
        row = {d: i for i, d in enumerate(docs_df['doc_id'])}
        self.doc_of_chunk = np.array([row[d] for d in chunks_df['doc_id']])

    def boost(self, q_emb):
        """q_emb: (dim,) normalizado -> (n_chunks,) con la aportación RRF del resumen de cada fragmento."""
        order = np.argsort(-(self.emb @ q_emb), kind='stable')[:self.depth]
        by_doc = np.zeros(len(self.emb))
        by_doc[order] = 1.0 / (dense.RRF_K + np.arange(1, len(order) + 1))
        return by_doc[self.doc_of_chunk]


class RerankRetriever:
    """Búsqueda híbrida (primera etapa) + re-ranking con cross-encoder. Misma interfaz que dense.HybridRetriever."""

    def __init__(self, hybrid, reranker=None, depth=RERANK_DEPTH, max_per_doc=None, title=False):
        self.hybrid, self.depth = hybrid, depth
        self.max_per_doc, self.title = max_per_doc, title
        self.reranker = reranker or Reranker()
        self.dense = hybrid.dense           # para el umbral de abstención (rag.top_cosine)

    def search(self, query, k=5):
        hits = self.hybrid.search(query, k=self.depth)
        scores = self.reranker.score(query, [rerank_text(h.get('title', ''), h['text'], self.title) for h in hits])
        order = np.argsort(-scores, kind='stable')
        ranked = [{**hits[i], 'score_hybrid': hits[i]['score'], 'score': float(scores[i]), 'pos_hybrid': int(i) + 1}
                  for i in order]
        return limit_per_doc(ranked, k, self.max_per_doc)


# --------------------------------------------------------------------------------------------------
# Evaluación con utils.Evaluator
# --------------------------------------------------------------------------------------------------
def rerank_scores(base_scores, query_texts, chunk_texts, chunk_ids, reranker, depth=RERANK_DEPTH, cache_name=None):
    """Matriz de puntuaciones con los depth primeros fragmentos de cada consulta re-puntuados por el cross-encoder.

    base_scores: (n_consultas, n_chunks) de la primera etapa (p. ej. la híbrida). Los fragmentos re-puntuados reciben
    2 + puntuación del cross-encoder, de modo que quedan por delante del resto, que conserva su puntuación original
    (RRF < 0,04) y su orden. Las puntuaciones del cross-encoder se guardan en data/results/<cache_name>.jsonl.
    """
    cache_path = os.path.join(CACHE_DIR, f'{cache_name}.jsonl') if cache_name else None
    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = {r['key']: r for r in utils.read_jsonl(cache_path)}
    out = np.array(base_scores, dtype=np.float64, copy=True)
    for i, q in enumerate(tqdm(query_texts, desc='re-ranking')):
        top = np.argsort(-base_scores[i], kind='stable')[:depth]
        ids = [chunk_ids[j] for j in top]
        key = hashlib.sha1((reranker.name + q + '|'.join(ids)).encode()).hexdigest()[:16]
        if key in cache:
            s = np.array(cache[key]['scores'])
        else:
            s = reranker.score(q, [chunk_texts[j] for j in top])
            if cache_path:
                os.makedirs(CACHE_DIR, exist_ok=True)
                with open(cache_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'key': key, 'query': q, 'chunk_ids': ids, 'scores': s.round(6).tolist()}) + '\n')
        out[i, top] = 2.0 + s
    return out


def hyde_scores(passages, dense_retriever, emb):
    """Coseno de cada pasaje HyDE con todos los fragmentos (+1, como dense.exact_scores).

    passages: list[str] (n_consultas), en el orden de las consultas. bge-m3 no usa prefijos; con e5 el pasaje
    hipotético se codifica como consulta, igual que haría el sistema en producción.
    """
    q_emb = dense_retriever.embed_queries(passages)
    return dense.exact_scores(q_emb, emb)


def context_recall(scores, ev, chunk_doc_ids, k=5):
    """% de consultas cuyo artículo relevante está entre los k primeros FRAGMENTOS (lo que recibe el LLM).

    chunk_doc_ids: np.ndarray (n_chunks,) con el doc_id de cada fragmento.
    """
    hits = []
    for s, rel in zip(scores, ev.relevants):
        top = np.argsort(-s, kind='stable')[:k]
        hits.append(bool(set(chunk_doc_ids[top]) & rel))
    return 100 * float(np.mean(hits))
