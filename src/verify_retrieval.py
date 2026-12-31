"""Recalcula las métricas y los IC desde los rankings guardados, sin ejecutar modelos."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import utils


ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / 'data/queries/queries'
RESULTS = ROOT / 'data/results'
FOLDERS = {'test_final': RESULTS / 'retrieval/test_100', 'hitos54': RESULTS / 'retrieval/test_54'}
METRICS = ('Recall@5', 'Recall@10', 'MRR@10', 'nDCG@10')
METHODS = ('TF-IDF', 'BM25', 'Denso', 'Híbrido', 'Reranking',
           'Denso + HyDE', 'BM25 + HyDE', 'Híbrido + HyDE')
TRANSLATED = 'Traducción + reranking'


def per_query(rankings, references):
    """Con un único relevante, DCG ideal = 1. Los fallos tienen posición infinita."""
    positions = np.array([utils.rank_in(rank, doc) for rank, doc in zip(rankings, references, strict=True)])
    positions[positions > 10] = np.inf
    return np.column_stack((positions <= 5, positions <= 10, 1 / positions, 1 / np.log2(positions + 1)))


def verify_csv(path, expected, key_columns, value_columns):
    with path.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(expected):
        raise ValueError(f'{path.name}: número de filas inesperado')
    for row in rows:
        key = tuple(row[k] for k in key_columns)
        values = [float(row[k]) for k in value_columns]
        np.testing.assert_allclose(values, expected.pop(key), rtol=0, atol=5.1e-10,
                                   err_msg=f'{path.name}: {key}')


def verify(name, query_file, n, bootstrap):
    queries = utils.read_jsonl(str(QUERIES / query_file))
    qids = [q['qid'] for q in queries]
    if len(qids) != n or len(set(qids)) != n or any(len(q['relevant_ids']) != 1 for q in queries):
        raise ValueError(f'{query_file}: se esperan {n} consultas distintas con un relevante cada una')
    references = [q['relevant_ids'][0] for q in queries]
    rankings = {}
    for row in utils.read_jsonl(str(FOLDERS[name] / f'{name}_rankings.jsonl')):
        key = row['lang'], row['method'], row['qid']
        top = row['top10']
        if key in rankings or len(top) > 10 or len(top) != len(set(top)):
            raise ValueError(f'Ranking duplicado o inválido: {key}')
        rankings[key] = top

    scores = {}
    averages = {}
    for lang in ('es', 'en'):
        selected = TRANSLATED if lang == 'es' else 'Reranking'
        for method in METHODS + ((TRANSLATED,) if lang == 'es' else ()):
            ordered = [rankings.pop((lang, method, qid)) for qid in qids]
            scores[lang, method] = per_query(ordered, references)
            flag = 'sí' if method == selected else 'no'
            averages[str(n), lang, method, flag] = scores[lang, method].mean(axis=0)
    if rankings:
        raise ValueError(f'{name}: rankings adicionales')
    verify_csv(FOLDERS[name] / f'{name}_metricas.csv', averages,
               ('n_consultas', 'idioma', 'metodo', 'elegido'), METRICS)

    intervals = {}
    samples, seed = bootstrap['samples'], bootstrap['seed']
    for comparator in ('Reranking', 'Híbrido + HyDE'):
        # Restar por consulta antes del remuestreo conserva el emparejamiento.
        delta = scores['es', TRANSLATED] - scores['es', comparator]
        for metric, values in zip(METRICS, delta.T, strict=True):
            key = str(n), TRANSLATED, comparator, metric, str(samples), str(seed)
            intervals[key] = utils.bootstrap(values, n_boot=samples, seed=seed)
    verify_csv(FOLDERS[name] / f'{name}_bootstrap.csv', intervals,
               ('n_consultas', 'metodo_a', 'metodo_b', 'metrica', 'muestras', 'semilla'),
               ('diferencia_a_menos_b', 'ic95_inferior', 'ic95_superior'))
    print(f'{name}: {n} consultas, {17*n} rankings, 17 filas de métricas y 8 intervalos verificados.')


def main():
    test = QUERIES / 'test_final.jsonl'
    if hashlib.sha256(test.read_bytes()).hexdigest() != test.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('El SHA-256 del test independiente no coincide')
    config = json.loads((RESULTS / 'config/retrieval_frozen_20261227.json').read_text())
    bootstrap = config['decision']['bootstrap']
    verify('test_final', test.name, 100, bootstrap)
    verify('hitos54', 'queries_es.jsonl', 54, bootstrap)


if __name__ == '__main__':
    main()
