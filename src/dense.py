"""Recuperación densa del Hito 2: embeddings de los fragmentos del Hito 1 y base vectorial Chroma.

Se usan exactamente los mismos fragmentos que los baselines TF-IDF y BM25 (mismos chunk_id y mismo orden
que chunks_df), para que la evaluación a nivel de documento sea comparable.

Construcción del índice, desde la raíz del repositorio (unas 2 h en un Mac M5 con bge-m3 en fp16, con el equipo sin suspender):

    python src/dense.py build

Uso desde un notebook o desde el generador del RAG:

    import sys; sys.path.insert(0, 'src')
    import dense
    retriever = dense.DenseRetriever()          # solo densa, o bien
    retriever = dense.HybridRetriever()         # BM25 + densa con RRF (sección 2.4)
    hits = retriever.search('How do agents learn from sparse rewards?', k=5)
"""
import argparse
import json
import os
import time

import numpy as np
from tqdm.auto import tqdm

import utils

# --------------------------------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------------------------------
EMB_DIR = os.path.join(utils.DATA_DIR, 'embeddings')   # caché de embeddings: <modelo>.npy y <modelo>.json
CHROMA_DIR = os.path.join(utils.DATA_DIR, 'chroma')    # base vectorial persistente (SQLite + índices HNSW)

# Modelos considerados en la sección 2.1 de milestone_2.ipynb.
#   max_seq_length: tokens con los que se codifica. e5-base no admite más de 512; bge-m3 admite 8 192 y
#   4 096 basta para el fragmento más largo (3 592 tokens), así que ninguno se trunca.
#   batch_size: fragmentos por lote en la GPU. Con fragmentos de hasta ~3 600 tokens, bge-m3 necesita lotes pequeños.
MODELS = {
    'e5-base': dict(name='intfloat/multilingual-e5-base', query_prefix='query: ', passage_prefix='passage: ',
                    max_seq_length=512, batch_size=128),
    'bge-m3': dict(name='BAAI/bge-m3', query_prefix='', passage_prefix='',
                   max_seq_length=4096, batch_size=16),
}
DEFAULT_MODEL = 'bge-m3'   # elegido en la sección 2.1: no trunca ningún fragmento

SHARD_SIZE = 4096          # fragmentos por fichero parcial: si la codificación se corta, se reanuda donde iba

# Índice HNSW de Chroma. space='cosine': la distancia que devuelve Chroma es 1 - coseno.
# ef_construction y max_neighbors fijan la calidad del grafo al construirlo; ef_search, cuántos candidatos
# explora en cada búsqueda (más = más exacto y más lento). Valores holgados frente a los de defecto (100, 100, 16).
HNSW = dict(space='cosine', ef_construction=200, ef_search=200, max_neighbors=32)

# Recuperación híbrida (sección 2.4): constante k de Reciprocal Rank Fusion. 60 es el valor del artículo original
# (Cormack, Clarke y Büttcher, 2009); se fija de antemano, sin mirar las métricas de las consultas de test.
RRF_K = 60


def device():
    """'cuda' (GPU NVIDIA, p. ej. Colab), 'mps' (GPU de los Mac con Apple Silicon) o 'cpu'."""
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_model(key=DEFAULT_MODEL):
    """Modelo de sentence-transformers en la GPU y en fp16 (en CPU se queda en fp32, que es donde fp16 no ayuda)."""
    from sentence_transformers import SentenceTransformer
    cfg = MODELS[key]
    model = SentenceTransformer(cfg['name'], device=device())
    model.max_seq_length = cfg['max_seq_length']
    if model.device.type != 'cpu':
        model.half()
    return model


def emb_path(key):
    return os.path.join(EMB_DIR, f'{key}.npy')


def info_path(key):
    return os.path.join(EMB_DIR, f'{key}.json')


# --------------------------------------------------------------------------------------------------
# Longitud de los fragmentos en tokens y truncamiento (sección 2.1)
# --------------------------------------------------------------------------------------------------
def token_lengths(texts, key, batch=2048):
    """Número de tokens de cada fragmento (con prefijo y tokens especiales) según el tokenizador del modelo.

    texts: list[str] (n_chunks)  ->  np.ndarray (n_chunks,) int
    """
    from transformers import AutoTokenizer
    cfg = MODELS[key]
    tok = AutoTokenizer.from_pretrained(cfg['name'])
    out = []
    for i in tqdm(range(0, len(texts), batch), desc='tokens', leave=False):
        enc = tok([cfg['passage_prefix'] + t for t in texts[i:i + batch]], add_special_tokens=True, verbose=False)
        out.extend(len(ids) for ids in enc['input_ids'])
    return np.array(out)


def truncation_stats(n_tokens, max_len, model_limit):
    """Resumen del truncamiento con un límite de max_len tokens. n_tokens: np.ndarray (n_chunks,) -> dict."""
    trunc = n_tokens > max_len
    lost = np.clip(n_tokens - max_len, 0, None)
    return {'max_seq_length': int(max_len), 'model_max_positions': int(model_limit),
            'tokens_median': float(np.median(n_tokens)), 'tokens_p95': float(np.percentile(n_tokens, 95)),
            'tokens_max': int(n_tokens.max()), 'pct_truncated': float(100 * trunc.mean()),
            'pct_tokens_lost': float(100 * lost.sum() / n_tokens.sum()),
            'median_tokens_lost_if_truncated': float(np.median(lost[trunc])) if trunc.any() else 0.0}


def overlap_coverage(chunks_df, key, max_len):
    """Cuánto de lo que se trunca sigue vectorizado gracias al solape entre fragmentos.

    Los fragmentos consecutivos de un paper comparten CHUNK_WORDS * CHUNK_OVERLAP palabras (45 de 300). Si lo
    truncado al final de un fragmento cabe en ese solape y el fragmento siguiente existe en el índice, ese texto
    está en el vector del siguiente. Los tokens sin vectorizar son una cota superior: en los fragmentos no
    cubiertos se cuentan todos sus tokens truncados, aunque las primeras 45 palabras sí estén en el siguiente.
    """
    from transformers import AutoTokenizer
    from corpus_builder import CHUNK_WORDS, CHUNK_OVERLAP
    overlap = int(round(CHUNK_WORDS * CHUNK_OVERLAP))
    prefix = MODELS[key]['passage_prefix']
    tok = AutoTokenizer.from_pretrained(MODELS[key]['name'])
    existing = set(zip(chunks_df['doc_id'], chunks_df['chunk_idx']))   # {(doc_id, chunk_idx)}
    n_trunc = covered = no_next = 0
    total_tokens = lost_tokens = uncovered_tokens = 0
    for doc, idx, text in tqdm(zip(chunks_df['doc_id'], chunks_df['chunk_idx'], chunks_df['text']),
                               total=len(chunks_df), desc='solape', leave=False):
        enc = tok(prefix + text, return_offsets_mapping=True, verbose=False)
        n = len(enc['input_ids'])
        total_tokens += n
        if n <= max_len:
            continue
        n_trunc += 1
        cut = enc['offset_mapping'][max_len - 2][1] - len(prefix)   # carácter donde acaba el último token que cabe
        lost_words = len(text.split()) - len(text[:max(cut, 0)].split())
        has_next = (doc, idx + 1) in existing
        no_next += not has_next
        lost_tokens += n - max_len
        if has_next and lost_words <= overlap:
            covered += 1
        else:
            uncovered_tokens += n - max_len
    return {'solape (palabras)': overlap, 'fragmentos truncados': n_trunc,
            '% truncados cubiertos por el solape': 100 * covered / n_trunc,
            'truncados sin fragmento siguiente': no_next,
            '% del índice con texto final sin vectorizar': 100 * (n_trunc - covered) / len(chunks_df),
            '% tokens truncados': 100 * lost_tokens / total_tokens,
            '% tokens sin vectorizar en ningún fragmento (cota sup.)': 100 * uncovered_tokens / total_tokens}


# --------------------------------------------------------------------------------------------------
# Embeddings de los fragmentos (sección 2.2)
# --------------------------------------------------------------------------------------------------
def encode_chunks(chunks_df, key=DEFAULT_MODEL):
    """Embeddings de todos los fragmentos, en el orden de chunks_df. Si ya están en caché, solo los lee.

    Devuelve emb: np.ndarray (n_chunks, dim) float32, con cada fila normalizada (norma 1), de modo que el
    producto escalar entre dos filas es su coseno. La fila i corresponde a chunks_df.iloc[i].

    La codificación va por bloques de SHARD_SIZE fragmentos guardados en data/embeddings/<modelo>_shards/, así que
    si se interrumpe, al relanzarla continúa por el primer bloque que falte. Al terminar se unen en <modelo>.npy.
    """
    path = emb_path(key)
    if os.path.exists(path):
        emb = np.load(path)
        assert len(emb) == len(chunks_df), f'{path} no corresponde al índice actual: borradlo y volved a construirlo'
        return emb

    cfg = MODELS[key]
    model = load_model(key)
    shard_dir = os.path.join(EMB_DIR, f'{key}_shards')
    os.makedirs(shard_dir, exist_ok=True)
    texts = [cfg['passage_prefix'] + t for t in chunks_df['text']]          # list[str] (n_chunks)
    shards = [os.path.join(shard_dir, f'{s:04d}.npy') for s in range(0, (len(texts) + SHARD_SIZE - 1) // SHARD_SIZE)]

    t0 = time.time()
    for s, f in enumerate(tqdm(shards, desc=f'embeddings {key}')):
        if os.path.exists(f):
            continue
        # sentence-transformers ordena cada bloque por longitud antes de formar los lotes: menos relleno, más rápido
        e = model.encode(texts[s * SHARD_SIZE:(s + 1) * SHARD_SIZE], batch_size=cfg['batch_size'],
                         normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        np.save(f, e.astype(np.float32))
    seconds = time.time() - t0

    emb = np.concatenate([np.load(f) for f in shards])
    assert len(emb) == len(chunks_df)
    np.save(path, emb)
    for f in shards:
        os.remove(f)
    os.rmdir(shard_dir)
    with open(info_path(key), 'w') as fh:
        json.dump({'model': cfg['name'], 'n_chunks': len(emb), 'dim': int(emb.shape[1]),
                   'max_seq_length': cfg['max_seq_length'], 'device': device(), 'dtype': 'float16',
                   'encode_seconds_last_run': round(seconds)}, fh, indent=2)
    return emb


# --------------------------------------------------------------------------------------------------
# Base vectorial Chroma (sección 2.2)
# --------------------------------------------------------------------------------------------------
def chroma_client(path=CHROMA_DIR):
    import chromadb
    return chromadb.PersistentClient(path=path)


def collection_name(key=DEFAULT_MODEL):
    return f'chunks_{key}'


def chunk_metadata(chunks_df, docs_df):
    """Metadatos de cada fragmento para Chroma: los del fragmento y los de su artículo.

    Devuelve list[dict] (n_chunks), p. ej.:
        {'doc_id': 'doc_2604.04630', 'chunk_idx': 3, 'n_chunks_doc': 28, 'n_words': 300,
         'topic': 'autonomous_vehicles', 'arxiv_id': '2604.04630', 'version': 1,
         'title': 'Multimodal Backdoor Attack on ...', 'published': '2026-04-06',
         'primary_category': 'cs.CV', 'categories': ['cs.CV']}
    El resumen (abstract) no se repite en cada fragmento: está en data/corpus.jsonl, una vez por artículo.
    """
    doc_cols = ['doc_id', 'arxiv_id', 'version', 'title', 'published', 'primary_category', 'categories']
    meta = chunks_df[['doc_id', 'chunk_idx', 'n_chunks_doc', 'n_words', 'topic']].merge(
        docs_df[doc_cols], on='doc_id', how='left', validate='many_to_one')
    assert len(meta) == len(chunks_df) and meta['title'].notna().all()
    return meta.to_dict('records')


def build_collection(chunks_df, docs_df, emb, key=DEFAULT_MODEL, client=None):
    """(Re)crea la colección del modelo con todos los fragmentos.

    Cada elemento de la colección tiene: id = chunk_id, embedding = fila de emb, document = texto del fragmento
    y metadata = chunk_metadata(). embedding_function=None: los vectores los calculamos nosotros, Chroma no codifica.
    """
    client = client or chroma_client()
    name = collection_name(key)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, configuration={'hnsw': HNSW}, embedding_function=None,
                                   metadata={'model': MODELS[key]['name'], 'n_chunks': len(chunks_df)})
    ids = chunks_df['chunk_id'].tolist()
    texts = chunks_df['text'].tolist()
    metas = chunk_metadata(chunks_df, docs_df)
    step = min(client.get_max_batch_size(), 5000)   # Chroma limita los elementos por llamada a add()
    for i in tqdm(range(0, len(ids), step), desc=f'Chroma {name}'):
        col.add(ids=ids[i:i + step], embeddings=emb[i:i + step], documents=texts[i:i + step],
                metadatas=metas[i:i + step])
    assert col.count() == len(chunks_df)
    return col


def get_collection(key=DEFAULT_MODEL, client=None):
    return (client or chroma_client()).get_collection(collection_name(key), embedding_function=None)


def build(key=DEFAULT_MODEL):
    """Embeddings (o su caché) y colección de Chroma para un modelo."""
    docs_df, chunks_df = utils.load_corpus()
    os.makedirs(EMB_DIR, exist_ok=True)
    emb = encode_chunks(chunks_df, key)
    build_collection(chunks_df, docs_df, emb, key)
    print(f'{collection_name(key)}: {len(emb)} fragmentos, dimensión {emb.shape[1]}, en {CHROMA_DIR}')


# --------------------------------------------------------------------------------------------------
# Búsqueda
# --------------------------------------------------------------------------------------------------
class DenseRetriever:
    """Busca en la colección de Chroma de un modelo. Las consultas llevan el prefijo del modelo ('query: ' en e5)."""

    def __init__(self, key=DEFAULT_MODEL, client=None):
        self.key, self.cfg = key, MODELS[key]
        self.model = load_model(key)
        self.col = get_collection(key, client)

    def embed_queries(self, texts):
        """list[str] (n) -> np.ndarray (n, dim) float32 normalizado."""
        texts = [self.cfg['query_prefix'] + t for t in texts]
        emb = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return emb.astype(np.float32)   # el modelo en fp16 devuelve float16; los fragmentos están en float32

    def search(self, query, k=5, where=None):
        """Los k fragmentos más cercanos a la consulta, de más a menos parecido.

        where: filtro opcional sobre metadatos, p. ej. {'topic': 'nlp'}.
        Devuelve list[dict] (k): {'chunk_id', 'score' (coseno), 'text', y todos los metadatos de chunk_metadata()}.
        """
        res = self.col.query(query_embeddings=self.embed_queries([query]), n_results=k, where=where,
                             include=['documents', 'metadatas', 'distances'])
        return [{'chunk_id': cid, 'score': 1 - dist, 'text': doc, **meta}
                for cid, dist, doc, meta in zip(res['ids'][0], res['distances'][0], res['documents'][0],
                                                res['metadatas'][0])]


def exact_scores(q_emb, emb):
    """Búsqueda exacta para la evaluación: coseno de cada consulta con todos los fragmentos, como BM25 en el Hito 1.

    q_emb: np.ndarray (n_consultas, dim) y emb: np.ndarray (n_chunks, dim), ambos normalizados
    -> np.ndarray (n_consultas, n_chunks) con 1 + coseno, en [0, 2].
    Se suma 1 porque utils.Evaluator solo ordena los artículos con puntuación positiva y el coseno puede ser
    negativo; al ser un desplazamiento constante, el orden no cambia.
    """
    return 1.0 + q_emb @ emb.T


def rrf_scores(*score_matrices, k=RRF_K):
    """Recuperación híbrida: fusión de varios métodos con Reciprocal Rank Fusion (RRF).

    Cada método ordena todos los fragmentos de cada consulta por su puntuación (posición 1 = mejor), y cada
    fragmento suma 1 / (k + posición) por cada método:  rrf(c) = sum_m 1 / (k + pos_m(c)).
    Solo cuentan las posiciones, no las puntuaciones, así que no hace falta normalizar escalas distintas
    (BM25 de 0 a ~30, coseno de -1 a 1). k suaviza la ventaja de los primeros puestos: con k = 60, la posición 1
    aporta 1/61 y la 10, 1/70, de modo que un fragmento bien situado en los dos métodos supera a uno que solo
    es primero en uno.

    Un fragmento con puntuación <= 0 en un método no aporta nada por ese método: en BM25 significa que no
    contiene ningún término de la consulta, así que no se considera recuperado por él.

    score_matrices: np.ndarray (n_consultas, n_chunks) cada una, p. ej. BM25 y exact_scores()
    -> np.ndarray (n_consultas, n_chunks) float64 con la puntuación RRF, > 0 en todo fragmento recuperado
    por algún método (utils.Evaluator ordena los positivos).
    """
    fused = np.zeros(score_matrices[0].shape)
    positions = np.arange(1, fused.shape[1] + 1)                   # 1, 2, ..., n_chunks
    for s in score_matrices:
        order = np.argsort(-s, axis=1, kind='stable')              # índices de fragmento de mejor a peor
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.broadcast_to(positions, order.shape), axis=1)   # pos[i, c] = posición de c
        fused += np.where(s > 0, 1.0 / (k + pos), 0.0)
    return fused


class HybridRetriever:
    """Búsqueda híbrida para la generación: RRF de BM25 (Hito 1) y de la búsqueda densa en Chroma.

    Es el mismo cálculo que rrf_scores() en la evaluación, con una diferencia: la parte densa no puntúa todos
    los fragmentos, sino los dense_depth más cercanos que devuelve Chroma (HNSW). Los que quedan fuera aportarían
    menos de 1 / (RRF_K + dense_depth) por la parte densa, así que apenas cambian los primeros puestos.
    El texto y los metadatos de los fragmentos elegidos se leen de Chroma.

    Necesita en memoria el índice BM25 (utils.SparseIndex) y spaCy para preprocesar la consulta. Si ya hay un
    SparseIndex creado (p. ej. en el notebook), se puede pasar como sparse para no construirlo otra vez.
    """

    def __init__(self, key=DEFAULT_MODEL, client=None, chunks_df=None, sparse=None, dense_depth=1000):
        if chunks_df is None:
            _, chunks_df = utils.load_corpus()
        self.chunk_ids = chunks_df['chunk_id'].tolist()                  # posición i = fila i de chunks_df
        self.row_of = {cid: i for i, cid in enumerate(self.chunk_ids)}   # chunk_id -> fila
        self.sparse = sparse or utils.SparseIndex(chunks_df)
        self.dense = DenseRetriever(key, client)
        self.dense_depth = dense_depth
        self.abstracts = None      # retrieval_extras.AbstractIndex: tercer ranking, por el resumen del artículo

    def search(self, query, k=5):
        """Los k fragmentos con mayor puntuación RRF, de más a menos.

        Devuelve list[dict] (k): {'chunk_id', 'score' (RRF), 'pos_bm25', 'pos_dense' (posición en cada método,
        None si queda fuera de sus 1 000 primeros), 'text' y todos los metadatos de chunk_metadata()}.
        """
        bm25 = self.sparse.bm25_scores(self.sparse.preprocess([query])[0])        # (n_chunks,)

        q_emb = self.dense.embed_queries([query])
        res = self.dense.col.query(query_embeddings=q_emb, n_results=self.dense_depth, include=['distances'])
        dense = np.zeros(len(self.chunk_ids))                                    # 0 = no recuperado
        rows = [self.row_of[cid] for cid in res['ids'][0]]
        dense[rows] = 2.0 - np.array(res['distances'][0])                         # 1 + coseno, como exact_scores

        fused = rrf_scores(bm25[None, :], dense[None, :])[0]
        if self.abstracts is not None:
            fused = fused + self.abstracts.boost(q_emb[0])
        top = np.argsort(-fused, kind='stable')[:k]
        top_ids = [self.chunk_ids[i] for i in top]

        got = self.dense.col.get(ids=top_ids, include=['documents', 'metadatas'])   # Chroma no garantiza el orden
        by_id = {cid: (doc, meta) for cid, doc, meta in zip(got['ids'], got['documents'], got['metadatas'])}
        bm25_order = np.argsort(-bm25, kind='stable')
        pos_bm25 = {self.chunk_ids[i]: p for p, i in enumerate(bm25_order[:max(1000, k)], 1) if bm25[i] > 0}
        pos_dense = {cid: p for p, cid in enumerate(res['ids'][0], 1)}
        return [{'chunk_id': cid, 'score': float(fused[i]), 'pos_bm25': pos_bm25.get(cid),
                 'pos_dense': pos_dense.get(cid), 'text': by_id[cid][0], **by_id[cid][1]}
                for cid, i in zip(top_ids, top)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['build'])
    ap.add_argument('--model', choices=list(MODELS), default=DEFAULT_MODEL)
    args = ap.parse_args()
    build(args.model)
