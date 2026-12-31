"""Idioma del texto de cada artículo del corpus (R1b). No modifica el corpus ni los índices.

    python src/corpus_lang.py      # -> data/results/retrieval/corpus_languages.csv

Se detecta el idioma de hasta SAMPLE fragmentos repartidos por cada artículo (langdetect, semilla fija).
"""
import csv
import os
from collections import Counter

import numpy as np
from tqdm.auto import tqdm

import utils

SAMPLE = 8
OUT = os.path.join(utils.RETRIEVAL_DIR, 'corpus_languages.csv')


def main():
    from langdetect import DetectorFactory, detect
    from langdetect.lang_detect_exception import LangDetectException
    DetectorFactory.seed = utils.SEED
    docs_df, chunks_df = utils.load_corpus()
    titles = dict(zip(docs_df['doc_id'], docs_df['title']))
    rows = []
    for doc, group in tqdm(chunks_df.groupby('doc_id', sort=True), desc='idioma'):
        texts = group['text'].tolist()
        picked = np.unique(np.linspace(0, len(texts) - 1, min(SAMPLE, len(texts))).round().astype(int))
        langs = []
        for i in picked:
            try:
                langs.append(detect(texts[i]))
            except LangDetectException:       # fragmento sin letras
                pass
        rows.append({'doc_id': doc, 'titulo': titles[doc], 'fragmentos': len(texts), 'muestreados': len(langs),
                     'idioma': Counter(langs).most_common(1)[0][0] if langs else 'unknown',
                     'pct_no_ingles': round(100 * float(np.mean([l != 'en' for l in langs])), 1) if langs else 0.0})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    other = [r for r in rows if r['pct_no_ingles'] > 50]
    print(f'{len(other)} de {len(rows)} artículos con la mayoría del texto en otro idioma:')
    for r in other:
        print(f"  {r['doc_id']}  {r['idioma']}  {r['pct_no_ingles']:.0f} %  {r['titulo']}")
    print('->', os.path.relpath(OUT, utils.PROJECT_DIR))


if __name__ == '__main__':
    main()
