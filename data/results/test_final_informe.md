# Recuperación bilingüe

Configuración congelada en `retrieval_frozen_20261227.json`, commit `b972e312d5ecda1c52772d5ae4c8305e2da8f8a0`. La métrica principal es **nDCG@10 en español**. Se tradujo el texto español con qwen3:8b y se aplicó la búsqueda híbrida con reranking. En inglés se aplicó el mismo reranking directamente. La evaluación de cada idioma se hizo sobre los mismos artículos de referencia.

## Test nuevo e independiente

Se excluyeron los 113 artículos que figuran como relevantes en cualquier versión de desarrollo o en las 54 consultas anteriores. Se muestrearon sin reemplazo 20 artículos por tema, con Python `random.Random(20261228).sample` sobre identificadores ordenados y temas en orden alfabético. Cada pregunta se redactó a partir del primer fragmento del artículo seleccionado. Se revisó la correspondencia con el texto, la naturalidad y la equivalencia entre idiomas. Se comprobaron duplicados, cifras y solapamientos de cinco palabras consecutivas con el fragmento original antes de ejecutar búsquedas.

SHA-256 de `data/queries/test_final.jsonl` antes y después de la evaluación: `8bf4ec41fc247fc942e4fac35ca4625600ee244e08e3e88ee312fa6c2e6d3e1f`.

## Limitaciones

Las preguntas las genera un LLM y se revisaron sin anotación humana independiente. Cada pregunta tiene un solo artículo relevante etiquetado. Otros artículos que respondan correctamente se contabilizan como no relevantes. El primer fragmento suele dar una visión general y puede favorecer búsquedas sobre el tema central. La independencia se refiere a consultas y artículos de referencia, dentro del mismo corpus. Las versiones en inglés y español son pares, no observaciones independientes.

## Cálculo

Los rankings se obtuvieron una sola vez por consulta y método. Se ordenaron artículos por la puntuación máxima de sus fragmentos. Con un relevante, Recall@K indica si aparece entre los K primeros. MRR@10 y nDCG@10 valen cero fuera del top 10. En la posición r valen 1/r y 1/log₂(r+1), respectivamente. Las métricas se promedian por consulta.

El bootstrap pareado usa 10.000 remuestreos de consultas con reemplazo y NumPy default_rng con semilla 20261227. Se informan percentiles 2,5 y 97,5 para la diferencia del método elegido menos el comparador. El intervalo refleja la variación entre consultas con las salidas generadas fijas.

## Test independiente

| Idioma | Método | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| es | TF-IDF | 0.0100 | 0.0600 | 0.0169 | 0.0264 |
| es | BM25 | 0.0000 | 0.0500 | 0.0061 | 0.0156 |
| es | Denso | 0.7500 | 0.8200 | 0.5752 | 0.6346 |
| es | Híbrido | 0.6700 | 0.7800 | 0.3776 | 0.4763 |
| es | Reranking | 0.8200 | 0.8600 | 0.7310 | 0.7621 |
| es | Denso + HyDE | 0.6600 | 0.7300 | 0.5338 | 0.5809 |
| es | BM25 + HyDE | 0.6300 | 0.7000 | 0.3448 | 0.4323 |
| es | Híbrido + HyDE | 0.8000 | 0.8700 | 0.6233 | 0.6832 |
| es | Traducción + reranking | 0.9300 | 0.9600 | 0.9058 | 0.9188 |
| en | TF-IDF | 0.6200 | 0.7100 | 0.4679 | 0.5252 |
| en | BM25 | 0.8500 | 0.9100 | 0.7563 | 0.7929 |
| en | Denso | 0.8100 | 0.9200 | 0.7049 | 0.7558 |
| en | Híbrido | 0.9000 | 0.9500 | 0.7565 | 0.8035 |
| en | Reranking | 0.9700 | 0.9800 | 0.9395 | 0.9494 |
| en | Denso + HyDE | 0.7000 | 0.8100 | 0.6127 | 0.6588 |
| en | BM25 + HyDE | 0.8900 | 0.9500 | 0.7554 | 0.8030 |
| en | Híbrido + HyDE | 0.9200 | 0.9800 | 0.7798 | 0.8286 |

Diferencias en español para nDCG@10, en puntos porcentuales.

- Traducción + reranking frente a Reranking: +15.67 [+9.46, +22.26].
- Traducción + reranking frente a Híbrido + HyDE: +23.56 [+15.91, +31.34].

## Comparación con los Hitos 1 y 2, no independiente

Estas consultas ya orientaron decisiones de desarrollo. Se informa la nueva ejecución por separado, con pasajes HyDE generados de nuevo.

| Idioma | Método | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| es | TF-IDF | 0.0185 | 0.0185 | 0.0062 | 0.0093 |
| es | BM25 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| es | Denso | 0.5000 | 0.5185 | 0.4070 | 0.4341 |
| es | Híbrido | 0.4444 | 0.5000 | 0.2347 | 0.3005 |
| es | Reranking | 0.5370 | 0.5370 | 0.4506 | 0.4727 |
| es | Denso + HyDE | 0.4815 | 0.5185 | 0.3491 | 0.3906 |
| es | BM25 + HyDE | 0.4444 | 0.5000 | 0.1998 | 0.2734 |
| es | Híbrido + HyDE | 0.5185 | 0.5556 | 0.3711 | 0.4175 |
| es | Traducción + reranking | 0.7963 | 0.8148 | 0.7079 | 0.7341 |
| en | TF-IDF | 0.3889 | 0.4815 | 0.2684 | 0.3189 |
| en | BM25 | 0.5741 | 0.6852 | 0.4949 | 0.5395 |
| en | Denso | 0.6481 | 0.7222 | 0.5389 | 0.5823 |
| en | Híbrido | 0.7407 | 0.7963 | 0.5809 | 0.6333 |
| en | Reranking | 0.7963 | 0.8333 | 0.6944 | 0.7284 |
| en | Denso + HyDE | 0.4630 | 0.5370 | 0.3184 | 0.3714 |
| en | BM25 + HyDE | 0.7222 | 0.7778 | 0.5650 | 0.6173 |
| en | Híbrido + HyDE | 0.7037 | 0.7963 | 0.6234 | 0.6644 |

Diferencias en español para nDCG@10, en puntos porcentuales.

- Traducción + reranking frente a Reranking: +26.15 [+15.80, +37.17].
- Traducción + reranking frente a Híbrido + HyDE: +31.67 [+20.30, +43.04].
