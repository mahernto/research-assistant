"""Juicios de relevancia agrupados (pooling): cada consulta de test solo tiene un relevante etiquetado.

    python src/pool_eval.py export   # hoja data/results/human_review/pool_review.csv, para rellenar a mano
    python src/pool_eval.py score    # métricas con los juicios (recall agrupado = cobertura documental)

Se toman N_QUERIES consultas de test_final al azar (semilla 42) y se juntan los 10 primeros artículos de los
métodos de POOL según los rankings guardados (no ejecuta modelos). En la hoja los artículos van barajados, sin decir
qué método los recuperó; en la columna «relevante» se escribe 1 si responde a la consulta y 0 si no.
"""
import argparse
import csv
import os
import random
import sys

import numpy as np

import rag
import tune_retrieval as T
import utils

N_QUERIES, SEED = 15, 42
SHEET = os.path.join(utils.REVIEW_DIR, 'pool_review.csv')
POOL = [('es', 'Traducción + reranking'), ('es', 'Reranking'), ('es', 'Denso'), ('en', 'Reranking'),
        ('es', 'Elegida'), ('en', 'Elegida')]          # «Elegida»: solo si se ha ejecutado tune_retrieval.py test
COLUMNS = ['qid', 'consulta', 'doc_id', 'titulo', 'resumen', 'relevante', 'notas']


def load_rankings():
    """{(idioma, método): {qid: top10}}"""
    out = {}
    for name in ('test_100/test_final_rankings.jsonl', 'tuning/tune_test_rankings.jsonl'):
        for r in rag._read(os.path.join(utils.RETRIEVAL_DIR, name)):
            out.setdefault((r['lang'], r['method']), {})[r['qid']] = r['top10']
    return out


def load_queries():
    return {q['qid']: q for q in utils.read_jsonl(os.path.join(rag.Q, 'test_final.jsonl'))}


def export():
    if os.path.exists(SHEET):
        sys.exit(f'{SHEET} ya existe: no se sobrescribe.')
    queries, rankings = load_queries(), load_rankings()
    docs = {d['doc_id']: d for d in utils.read_jsonl(utils.MANIFEST_FILE)}
    rng = random.Random(SEED)
    rows = []
    for qid in sorted(rng.sample(sorted(queries), N_QUERIES)):
        pool = {d for key in POOL for d in rankings.get(key, {}).get(qid, [])} | set(queries[qid]['relevant_ids'])
        pool = sorted(pool)
        rng.shuffle(pool)
        rows += [{'qid': qid, 'consulta': queries[qid]['query'], 'doc_id': d, 'titulo': docs[d]['title'],
                  'resumen': docs[d]['abstract'], 'relevante': '', 'notas': ''} for d in pool]
    with open(SHEET, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} juicios de {N_QUERIES} consultas -> {os.path.relpath(SHEET, utils.PROJECT_DIR)}')


def score():
    with open(SHEET, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    pending = [r for r in rows if r['relevante'].strip() not in ('0', '1')]
    if pending:
        sys.exit(f"Quedan {len(pending)} filas sin 0/1 en la columna «relevante» (p. ej. {pending[0]['qid']}).")
    queries = load_queries()
    original = {r['qid']: set(queries[r['qid']]['relevant_ids']) for r in rows}
    pooled = {qid: set(rel) for qid, rel in original.items()}
    for r in rows:
        if r['relevante'].strip() == '1':
            pooled[r['qid']].add(r['doc_id'])
    table = []
    for key, by_qid in sorted(load_rankings().items()):
        row = {'idioma': key[0], 'método': key[1], 'en el pool': 'sí' if key in POOL else 'no'}
        for label, qrels in [('1 relevante', original), ('agrupados', pooled)]:
            values = np.array([T.doc_metrics(by_qid[q], qrels[q]) for q in pooled]).mean(axis=0)
            row |= {f'{m} ({label})': round(float(v), 3) for m, v in zip(T.METRICS, values)}
        table.append(row)
    print(f"Relevantes por consulta: {np.mean([len(v) for v in pooled.values()]):.1f}. Los métodos que no están en "
          'el pool salen perjudicados (lo no juzgado cuenta como no relevante).')
    T.write_csv(os.path.join(utils.RETRIEVAL_DIR, 'pool_metricas.csv'), table)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['export', 'score'])
    {'export': export, 'score': score}[ap.parse_args().command]()
