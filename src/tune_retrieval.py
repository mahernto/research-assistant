"""Elige las mejoras de la recuperación bilingüe (R3 y R4) sobre las consultas de desarrollo.

    python src/tune_retrieval.py check   # los índices locales son los de la configuración congelada (sin modelos)
    python src/tune_retrieval.py dev     # compara las variantes y escribe data/results/config/retrieval_config_v2.json
    python src/tune_retrieval.py test    # una sola vez: la configuración elegida sobre las 100 y las 54

Variantes, sobre traducción (en español) + híbrida + reranking:
  R4  índice de título + resumen como tercer ranking del RRF, y/o título delante del fragmento en el reranking
  R3  como mucho 1 o 2 fragmentos por artículo entre los K del contexto

Reglas, fijadas antes de ejecutar:
  R4  se adopta una variante solo si el IC 95 % de su mejora de nDCG@10 (media ES/EN por consulta) queda sobre 0;
      si hay varias, la de mayor mejora media.
  R3  se admite un límite si no baja la presencia de un relevante en el contexto y aumentan los artículos distintos;
      entre los admitidos, el de mayor recall en el contexto y, a igualdad, el menos restrictivo.

Como en la evaluación congelada, el coseno es exacto sobre todos los fragmentos (la aplicación usa Chroma, HNSW).
Las traducciones (qwen3:8b) se guardan en data/results/cache/translations.jsonl y no se repiten.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
from tqdm.auto import tqdm

import rag
import utils

FROZEN_FILE = os.path.join(utils.CONFIG_DIR, 'retrieval_frozen_20261227.json')
TRANSLATIONS_FILE = os.path.join(utils.CACHE_DIR, 'translations.jsonl')
METRICS = ('Recall@5', 'Recall@10', 'MRR@10', 'nDCG@10')
CONTEXT_METRICS = ('relevante en contexto', 'recall en contexto', 'artículos distintos')
# R4: nombre -> (índice de resúmenes, título en el reranking)
VARIANTS = {'base': (False, False), 'resúmenes': (True, False), 'título': (False, True),
            'resúmenes+título': (True, True)}
CAPS = (None, 2, 1)
N_BOOT, BOOT_SEED = 10000, 20261227


# --------------------------------------------------------------------------------------------------
# Métricas (relevancia binaria, varios relevantes posibles)
# --------------------------------------------------------------------------------------------------
def doc_metrics(ranking, relevant):
    """[Recall@5, Recall@10, MRR@10, nDCG@10] de un ranking de artículos."""
    hits = [d in relevant for d in ranking[:10]]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), 10)))
    first = next((i for i, h in enumerate(hits, 1) if h), None)
    return [sum(hits[:5]) / len(relevant), sum(hits) / len(relevant), 1 / first if first else 0.0, dcg / ideal]


def context_metrics(docs, relevant):
    """docs: artículo de cada uno de los K fragmentos del contexto."""
    found = set(docs) & set(relevant)
    return [float(bool(found)), len(found) / len(relevant), float(len(set(docs)))]


# --------------------------------------------------------------------------------------------------
# Comprobación de los índices
# --------------------------------------------------------------------------------------------------
def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check():
    import corpus_builder
    import dense
    with open(FROZEN_FILE, encoding='utf-8') as f:
        index = json.load(f)['index']
    checks = [('corpus.jsonl', lambda: sha256(utils.MANIFEST_FILE) == index['corpus_sha256'], True),
              ('fragmentos', lambda: corpus_builder.chunk_index_fingerprint(utils.CHUNKS_DIR)
               == index['chunk_index_sha256'], True),
              ('embeddings', lambda: sha256(dense.emb_path(dense.DEFAULT_MODEL)) == index['embeddings_sha256'], True),
              ('caché de lemas (si falla se recalcula)',
               lambda: sha256(utils.LEMMAS_FILE) == index['lemma_cache_sha256'], False),
              ('Chroma', lambda: dense.get_collection().count() == index['chunks'], True)]
    failed = False
    for name, test, required in checks:
        try:
            ok, detail = test(), ''
        except Exception as error:      # fichero ausente, versión de chromadb incompatible...
            ok, detail = False, f' ({type(error).__name__}: {error})'
        print(f"{'OK   ' if ok else 'FALLA'} {name}{detail}")
        failed |= required and not ok
    if failed:
        sys.exit('Los índices no son los de la configuración congelada: no sigáis sin revisarlo.')


# --------------------------------------------------------------------------------------------------
# Ejecución de las variantes
# --------------------------------------------------------------------------------------------------
def translations(queries, backend):
    cfg = rag.translation_config()
    done = {r['query']: r['translation'] for r in rag._read(TRANSLATIONS_FILE)}
    for q in tqdm([q for q in queries if q['query'] not in done], desc='traducción'):
        done[q['query']] = rag.translate(q['query'], cfg, backend)     # si falla, se relanza y continúa
        rag._append(TRANSLATIONS_FILE, {'query': q['query'], 'translation': done[q['query']]})
    return done


class Runner:
    def __init__(self, backend, docs_df=None, chunks_df=None, sparse=None, emb=None, encoder=None, reranker=None):
        """Lo que ya esté cargado (p. ej. en el notebook) se reutiliza para no duplicar modelos en memoria."""
        import dense
        import retrieval_extras as X
        self.X, self.dense_mod, self.backend = X, dense, backend
        if docs_df is None or chunks_df is None:
            docs_df, chunks_df = utils.load_corpus()
        self.docs_df, self.chunks_df = docs_df, chunks_df
        self.sparse = sparse or utils.SparseIndex(chunks_df)
        self.emb = (np.load(dense.emb_path(dense.DEFAULT_MODEL)) if emb is None else emb).astype(np.float32)
        self.encoder = encoder or dense.DenseRetriever()
        self.abstracts = X.AbstractIndex(self.docs_df, self.chunks_df, self.encoder)
        self.reranker = reranker or X.Reranker()
        self.ev = utils.Evaluator(self.docs_df, self.chunks_df, [])
        self.texts = self.chunks_df['text'].tolist()
        self.docs = self.chunks_df['doc_id'].tolist()
        self.titles = dict(zip(self.docs_df['doc_id'], self.docs_df['title']))

    def run(self, queries, lang, variants):
        """queries con 'query' en el idioma lang -> {variante: [(ranking de 10 artículos, fragmentos ordenados)]}."""
        X = self.X
        if lang == 'es':
            english = translations(queries, self.backend)
            texts = [english[q['query']] for q in queries]
        else:
            texts = [q['query'] for q in queries]
        q_emb = self.encoder.embed_queries(texts)
        out = {v: [] for v in variants}
        for i, tokens in enumerate(tqdm(self.sparse.preprocess(texts), desc=f'variantes {lang}')):
            bm25 = self.sparse.bm25_scores(tokens)
            dense_s = 1.0 + self.emb @ q_emb[i]
            base = self.dense_mod.rrf_scores(bm25[None, :], dense_s[None, :])[0]
            cache = {}                                  # (fragmento, con título) -> puntuación del reranker
            for v in variants:
                use_abstracts, title = VARIANTS[v]
                first = base + self.abstracts.boost(q_emb[i]) if use_abstracts else base
                top = [j for j in np.argsort(-first, kind='stable')[:X.RERANK_DEPTH] if first[j] > 0]
                new = [j for j in top if (j, title) not in cache]
                if new:
                    scores = self.reranker.score(texts[i], [X.rerank_text(self.titles[self.docs[j]], self.texts[j],
                                                                          title) for j in new])
                    cache.update({(j, title): s for j, s in zip(new, scores)})
                scores = np.array([cache[j, title] for j in top])
                full = first.copy()
                full[top] = 2.0 + scores                 # re-puntuados por delante del resto, como en el Hito 2
                order = [top[j] for j in np.argsort(-scores, kind='stable')]
                out[v].append((self.ev.top_docs(full, 10), order))
        return out

    def context(self, order, cap):
        chosen = self.X.limit_per_doc(order, rag.K, cap, key=lambda j: self.docs[j])
        return [self.docs[j] for j in chosen]


def write_csv(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rag.md_table(rows, 3))
    print('->', os.path.relpath(path, utils.PROJECT_DIR))


def load_dev():
    """Consultas de desarrollo en los dos idiomas y sus relevantes (versión ampliada_v2)."""
    rows = utils.read_jsonl(os.path.join(rag.Q, 'dev.jsonl'))
    with open(os.path.join(rag.Q, 'dev_qrels_v2.json'), encoding='utf-8') as f:
        qrels = json.load(f)['ampliada_v2']
    queries = {'es': rows, 'en': [{**r, 'query': r['query_en']} for r in rows]}
    return queries, [set(qrels[r['qid']]) for r in rows]


def dev(backend, runner=None):
    queries, relevants = load_dev()
    runner = runner or Runner(backend)
    runs = {lang: runner.run(queries[lang], lang, list(VARIANTS)) for lang in ('es', 'en')}
    per_query = {(lang, v): np.array([doc_metrics(rank, rel) for (rank, _), rel in zip(runs[lang][v], relevants)])
                 for lang in runs for v in VARIANTS}

    print('\nLínea base: comparadla con dev_v2_metricas.csv (es: «Traducción + reranking»; en: «Reranking»).')
    write_csv(os.path.join(utils.TUNING_DIR, 'tune_dev_metricas.csv'),
              [{'idioma': lang, 'variante': v, **dict(zip(METRICS, per_query[lang, v].mean(axis=0).round(6)))}
               for lang, v in per_query])

    # R4
    ndcg = {v: (per_query['es', v][:, 3] + per_query['en', v][:, 3]) / 2 for v in VARIANTS}
    intervals = {v: utils.bootstrap(ndcg[v] - ndcg['base'], N_BOOT, BOOT_SEED) for v in VARIANTS if v != 'base'}
    for v, (mean, lo, hi) in intervals.items():
        print(f'nDCG@10 {v} - base: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    passing = [v for v, (_, lo, _) in intervals.items() if lo > 0]
    chosen = max(passing, key=lambda v: intervals[v][0]) if passing else 'base'

    # R3
    ctx = {cap: np.array([context_metrics(runner.context(order, cap), rel)
                          for lang in ('es', 'en') for (_, order), rel in zip(runs[lang][chosen], relevants)]
                         ).mean(axis=0) for cap in CAPS}
    print(f'\nContexto de {rag.K} fragmentos con la variante «{chosen}» (media ES y EN):')
    write_csv(os.path.join(utils.TUNING_DIR, 'tune_dev_contexto.csv'),
              [{'máx. por artículo': cap or 'sin límite', **dict(zip(CONTEXT_METRICS, ctx[cap].round(6)))}
               for cap in CAPS])
    admitted = [cap for cap in CAPS if cap and ctx[cap][0] >= ctx[None][0] - 1e-9 and ctx[cap][2] > ctx[None][2]]
    cap = max(admitted, key=lambda c: (round(ctx[c][1], 9), round(ctx[c][0], 9), c)) if admitted else None

    config = {'abstracts': VARIANTS[chosen][0], 'title_rerank': VARIANTS[chosen][1], 'max_per_doc': cap,
              'dataset': 'data/queries/queries/dev_qrels_v2.json (ampliada_v2)',
              'ndcg_delta_vs_base': {v: [round(float(x), 6) for x in i] for v, i in intervals.items()}}
    with open(rag.RETRIEVAL_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f'\nElegida: {rag.load_retrieval_config()} -> {os.path.relpath(rag.RETRIEVAL_FILE, utils.PROJECT_DIR)}')


def test(backend, runner=None):
    config = rag.load_retrieval_config()
    if config == rag.RESULTS_CONFIG_DEFAULT:
        sys.exit('La configuración es la de partida (o falta ejecutar dev): no hay nada nuevo que medir en test.')
    out = os.path.join(utils.TUNING_DIR, 'tune_test_metricas.csv')
    if os.path.exists(out):
        sys.exit(f'{out} ya existe: el test se ejecuta una sola vez.')
    chosen = next(v for v, flags in VARIANTS.items() if flags == (config['abstracts'], config['title_rerank']))
    runner = runner or Runner(backend)
    rows, rankings = [], []
    for name, filename in [('test_final', 'test_final.jsonl'), ('hitos54', 'queries_es.jsonl')]:
        base_queries = utils.read_jsonl(os.path.join(rag.Q, filename))
        relevants = [set(q['relevant_ids']) for q in base_queries]
        for lang in ('es', 'en'):
            queries = base_queries if lang == 'es' else [{**q, 'query': q['query_en']} for q in base_queries]
            runs = runner.run(queries, lang, list(dict.fromkeys(['base', chosen])))
            for label, v, cap in [('base', 'base', None), ('elegida', chosen, config['max_per_doc'])]:
                docs = np.array([doc_metrics(r, rel) for (r, _), rel in zip(runs[v], relevants)]).mean(axis=0)
                ctx = np.array([context_metrics(runner.context(o, cap), rel)
                                for (_, o), rel in zip(runs[v], relevants)]).mean(axis=0)
                rows.append({'conjunto': name, 'idioma': lang, 'configuración': label,
                             **dict(zip(METRICS, docs.round(6))), **dict(zip(CONTEXT_METRICS, ctx.round(6)))})
            if name == 'test_final':
                rankings += [{'qid': q['qid'], 'lang': lang, 'method': 'Elegida', 'top10': r}
                             for q, (r, _) in zip(queries, runs[chosen])]
    utils.write_jsonl(os.path.join(utils.TUNING_DIR, 'tune_test_rankings.jsonl'), rankings)
    write_csv(out, rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['check', 'dev', 'test'])
    ap.add_argument('--backend', default=rag.BACKEND, choices=['uc3m', 'ollama'])
    args = ap.parse_args()
    if args.command == 'check':
        check()
    else:
        {'dev': dev, 'test': test}[args.command](args.backend)
