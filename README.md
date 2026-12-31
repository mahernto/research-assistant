# research-assistant

Proyecto final de **Procesamiento del Lenguaje Natural** (Máster en IA Aplicada, UC3M).

**Grupo:** Antonio Bello, Martín Hernández, Iker Lekuona y Eduardo Jorge Sanjurjo

**Aplicación C1:** Sistema de asistencia en investigación académica sobre papers de arXiv.

**Repositorio:** [github.com/mahernto/research-assistant](https://github.com/mahernto/research-assistant)

| Hito | Contenido | Notebook | Estado |
|---|---|---|---|
| 1 | Corpus, preprocesado con spaCy, consultas de evaluación y baselines dispersos (TF-IDF, BM25) | `milestone1/milestone_1.ipynb` | Hecho |
| 2 | Sistema RAG: recuperación densa e híbrida (bge-m3 + Chroma + BM25) y generación con un LLM de pesos abiertos | `milestone2/milestone_2.ipynb` | Hecho |
| 3 | Extensión: modelado de tópicos o LoRA/QLoRA | — | Pendiente |

## Resultados

El [informe de recuperación](data/results/retrieval/test_100/test_final_informe.md) recoge el test independiente de 100 consultas y la comparación histórica con los Hitos 1 y 2. Para comprobar las métricas y los intervalos a partir de los rankings guardados, ejecuta `python src/verify_retrieval.py`. La verificación no requiere modelos ni acceso al servidor.

La selección de mejoras de la recuperación (`src/tune_retrieval.py`), la evaluación de las respuestas y el orden de ejecución están en [PLANNING.md](PLANNING.md), sección 5.

La demo y `python src/rag.py ask` traducen al inglés las consultas en español con `qwen3:8b` y aplican reranking en ambos idiomas. El generador recibe la pregunta original. La aplicación usa los fragmentos, Chroma y el [archivo de configuración](data/results/config/retrieval_frozen_20261227.json). Para consultar con las variantes del Hito 2, usa `--retriever hybrid` o `--retriever rerank`.

El test final calculó el coseno exacto sobre todos los fragmentos. En la aplicación, Chroma recupera los 1.000 vecinos más próximos con HNSW. La búsqueda híbrida combina esos resultados con BM25 y el reranker reordena los primeros 50 fragmentos.

Si la traducción falla o llega vacía, el sistema registra un aviso y busca con la pregunta original. La demo y `ask --threshold` usan el [umbral bilingüe](data/results/config/abstention_threshold_bilingual.json) calibrado sobre los 32 pares de `abstention_calibration.jsonl` y `abstention_calibration_es.jsonl`. El comando `python -m unittest discover -s tests -v` comprueba el flujo sin servidor.

### Comparación con los Hitos 1 y 2, no independiente

54 consultas, 114 494 fragmentos, evaluación a nivel de documento:

| Método | Recall@5 | Recall@10 | MRR | Contexto @5 | ES Recall@10 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + coseno (Hito 1) | 0,389 | 0,481 | 0,281 | 31,5 % | 0,019 |
| BM25 (Hito 1) | 0,574 | 0,685 | 0,502 | 55,6 % | 0,000 |
| Densa (`bge-m3`) | 0,648 | 0,722 | 0,544 | 61,1 % | 0,519 |
| Híbrida (RRF) | 0,741 | 0,796 | 0,587 | 70,4 % | 0,500 |
| Híbrida + re-ranking | **0,796** | **0,833** | **0,698** | **77,8 %** | **0,537** |
| Híbrida + HyDE | 0,722 | 0,778 | 0,559 | 68,5 % | 0,463 |

Con `qwen3:8b` (temperatura 0, recuperación híbrida, K = 5): 100 % citas válidas, 100 % idioma correcto, 88,9 % abstención con prompt (100 % con umbral de coseno 0,597) y 80 % en diferencias con la línea del usuario. Detalle, análisis de errores y limitaciones en [MILESTONE_1.md](milestone1/MILESTONE_1.md) y [MILESTONE_2.md](milestone2/MILESTONE_2.md).

## Cómo ejecutarlo

Todos los comandos se ejecutan desde la raíz del repositorio.

### 1. Entorno

Se recomienda Python 3.11 o 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Índice de fragmentos

`data/chunks/` no está en el repositorio: se genera con `src/corpus_builder.py` a partir de `data/corpus.jsonl`, que sí lo está.

* Si ya tenéis los textos extraídos en `data/txt/<tema>/<arxiv_id>.txt`, se construye sin conexión en pocos minutos:

  ```bash
  python src/corpus_builder.py --check   # comprueba que están los 4 000 TXT, sin escribir nada
  python src/corpus_builder.py           # genera data/chunks/
  ```

* Si no los tenéis, este comando descarga los PDF del bucket público de arXiv, extrae su texto y genera el índice. Tarda en torno a una hora:

  ```bash
  python src/corpus_builder.py --download
  ```

### 3. Notebook

Abrir `milestone1/milestone_1.ipynb` y seleccionar el kernel de `.venv` en Jupyter o VS Code. Los parámetros de ejecución (`SMOKE_TEST`, `REGENERATE_QUERIES`) se explican al principio del notebook.

Las consultas guardadas en `data/queries/` se reutilizan, así que no se vuelven a generar. Los pasos largos se guardan en disco y se reutilizan; para recalcular uno, borrad su archivo (por ejemplo, `data/chunks/chunk_lemmas.jsonl` para repetir la lematización).

### 4. Regenerar las consultas (opcional)

Solo hace falta un LLM con `REGENERATE_QUERIES = True`, y regenerarlas invalida la revisión manual:

* **Ollama en local** (`LLM_BACKEND = 'ollama'`): la celda de arranque del notebook lo instala, lo arranca y descarga el modelo.
* **Servidor de la UC3M** (`LLM_BACKEND = 'uc3m'`): la clave se lee de la variable de entorno `UC3M_API_KEY` (o se pide por teclado). 

### 5. Google Colab

La primera celda de código del notebook instala las dependencias automáticamente. Hay que ajustar `PROJECT_DIR` (sección 0) a la carpeta de Drive que contiene el repositorio completo (`src/` y `data/`, con `data/chunks/` ya generado).

### 6. Hito 2: índice denso y sistema RAG

```bash
pip install -r requirements.txt          # añade langdetect, gradio y dspy
python src/dense.py build                # embeddings bge-m3 + Chroma (~6 h; o copiad data/embeddings/ y data/chroma/)
export UC3M_LLM_KEY=...                  # clave del servidor de la UC3M, nunca en el repositorio
python src/rag.py models                 # comprobar que están qwen3:8b y llama3.1:8b
python src/rag.py ask "¿Qué artículos tratan el aprendizaje por refuerzo seguro?"
```

La evaluación completa se lanza desde `milestone2/milestone_2.ipynb` (secciones 2 y 3: recuperación con re-ranking, HyDE y consultas en español; generación, juez y análisis de errores). También desde la terminal:

```bash
python src/rag.py hyde                   # pasajes HyDE de las consultas (108 llamadas al LLM)
python src/rag.py calibrate              # umbral de abstención (sin LLM)
python src/rag.py run                    # respuestas a los 4 conjuntos (141 llamadas) y juicios (~260 llamadas)
python src/rag.py report                 # tablas en Markdown para milestone2/MILESTONE_2.md
python src/dspy_rag.py compile           # optimiza el prompt con DSPy (BootstrapFewShot)
python src/dspy_rag.py run               # respuestas del programa DSPy sin optimizar y compilado
python src/dspy_rag.py report            # comparación con el prompt manual
python app.py                            # demo de chat en http://127.0.0.1:7860
```

Todas las llamadas al LLM se guardan en `data/results/` y se reanudan si el servidor falla. Después de `run` hay que valorar a mano las 25 respuestas de `data/results/human_review/review_*.csv` (columnas `humano_faithfulness`: F/P/U y `humano_relevance`: R/P/I) para validar el juez. Detalle en [MILESTONE_2.md](milestone2/MILESTONE_2.md).

## Estructura del repositorio

```
research-assistant/
├── PLANNING.md                        # inventario, correcciones y plan hasta la entrega final [git]
├── milestone2/
│   ├── milestone_2.ipynb              # notebook del Hito 2                              [git]
│   └── MILESTONE_2.md                 # informe del Hito 2                               [git]
├── app.py                             # demo de chat (Gradio)                            [git]
├── milestone1/
│   ├── milestone_1.ipynb              # notebook del Hito 1                              [git]
│   └── MILESTONE_1.md                 # resumen de una página del Hito 1                 [git]
├── README.md
├── requirements.txt
├── src/
│   ├── corpus_builder.py              # arXiv -> PDF -> texto -> fragmentos              [git]
│   ├── utils.py                       # carga de datos, TF-IDF/BM25 y evaluación         [git]
│   ├── dense.py                       # embeddings, Chroma, búsqueda densa e híbrida     [git]
│   ├── retrieval_extras.py            # re-ranking (cross-encoder), HyDE, recall del contexto [git]
│   ├── rag.py                         # prompt, LLM, umbral, ejecución de la evaluación   [git]
│   ├── evaluation.py                  # citas, abstención, idioma, juez, kappa, errores    [git]
│   └── dspy_rag.py                    # el asistente como programa DSPy y su optimización [git]
└── data/
    ├── corpus.jsonl                   # los 4 000 papers del corpus (metadatos)          [git]
    ├── queries/                       # preguntas, por tipo                              [git]
    │   ├── queries/
    │   │   ├── queries.jsonl          # test principal: 54 consultas en inglés (Hito 1)
    │   │   ├── queries_es.jsonl       # las mismas 54 en español (Hito 2)
    │   │   ├── candidate_queries.jsonl # las 60 candidatas del LLM
    │   │   ├── queries_review.csv     # revisión de las candidatas
    │   │   ├── dev.jsonl              # desarrollo: 40 consultas para elegir la configuración
    │   │   ├── dev_qrels_v2.json      # artículos relevantes de desarrollo
    │   │   ├── test_final.jsonl       # test adicional: 100 consultas (solo recuperación)
    │   │   └── test_final.sha256      # huella del test adicional
    │   ├── research_lines/
    │   │   ├── research_lines.jsonl   # 15 líneas de investigación: diferencias
    │   │   └── research_lines_extra.jsonl # otras 15, posteriores al Hito 2
    │   ├── abstention/
    │   │   ├── abstention.jsonl       # test: 18 preguntas sin respuesta, en inglés salvo 2
    │   │   ├── abstention_es.jsonl    # test: 18 preguntas sin respuesta, en español
    │   │   └── abstention_calibration{,_es}.jsonl # 32 + 32 para fijar el umbral (no son test)
    │   └── dspy/
    │       └── dspy_train_es.jsonl    # 9 en español para entrenar DSPy (no son test)
    ├── embeddings/bge-m3.npy          # embeddings de los fragmentos                     [no git]
    ├── chroma/                        # base vectorial                                   [no git]
    ├── results/                       # resultados guardados, por tipo                  [git]
    │   ├── answers/                   # respuestas del LLM, en las mismas carpetas que las preguntas
    │   │   ├── queries/               # a las 54 consultas, en inglés y español
    │   │   ├── research_lines/        # a las líneas de investigación
    │   │   ├── abstention/            # a las preguntas sin respuesta
    │   │   └── temperature/           # prueba de temperatura (0, 0,2 y 0,7)
    │   ├── judge/                     # veredictos del juez
    │   ├── human_review/              # valoraciones a mano
    │   ├── retrieval/                 # métricas de la recuperación e idioma de los artículos
    │   │   ├── test_100/              # test adicional de 100 consultas
    │   │   ├── test_54/               # test principal de 54 consultas
    │   │   ├── dev_40/                # desarrollo: elección del método
    │   │   └── tuning/                # ajustes: resúmenes, títulos y fragmentos por artículo
    │   ├── config/                    # umbrales, configuración de la recuperación y programa DSPy
    │   └── cache/                     # HyDE, traducciones y re-ranking, para no repetirlos
    ├── chunks/
    │   ├── <tema>.jsonl               # todos los fragmentos válidos de cada paper       [no git]
    │   └── chunk_lemmas.jsonl         # caché de lemas de spaCy                          [no git]
    ├── txt/<tema>/<arxiv_id>.txt      # texto limpio de cada PDF                         [no git]
    ├── pdf/<tema>/<arxiv_id>.pdf      # PDF descargados                                  [no git]
    ├── candidates.jsonl               # candidatos de la API de arXiv                    [no git]
    └── smoke/                         # salidas del modo SMOKE_TEST                      [no git]
```

En `results/`, el nombre del archivo indica el sistema: `hybrid` es el entregado en el Hito 2, `bilingual` el actual (traducción y re-ranking) y `dspy-…` los programas DSPy.

`<tema>` es `av`, `rl`, `nlp`, `nn` o `dl`. Los archivos `[no git]` se regeneran con `src/corpus_builder.py` o con el notebook.

## Cómo se construye el corpus (`src/corpus_builder.py`)

1. **Candidatos**: la API de arXiv, una petición por tema y por mes (enero 2025 – noviembre 2026).
2. **PDF a texto**: descarga desde `gs://arxiv-dataset` (o `arxiv.org`), extracción con PyMuPDF (40 primeras páginas) y limpieza (Unicode, guiones de fin de línea, sello de arXiv, URLs, correos, bibliografía).
3. **Selección**: 800 papers válidos por tema; cada paper va al primer tema que lo reclama.
4. **Fragmentos**: ventanas de 300 palabras con un 15 % de solape. Se descartan las que no son prosa (menos del 70 % de palabras alfabéticas) y se indexan **todos los fragmentos válidos** de cada paper (unos 114 500 en total).

Con `data/corpus.jsonl` ya presente, el modo por defecto conserva esa selección y solo repite el paso 4 desde `data/txt/`.

## Formato de los archivos principales

**`data/corpus.jsonl`**: un paper por línea, sólo metadatos (`doc_id`, `arxiv_id`, `title`, `abstract`, `published`, `categories`, `topic`, `n_words`, `n_chunks_ok`). El resumen (`abstract`) procede de la API de arXiv.

**`data/chunks/<tema>.jsonl`**: un fragmento por línea.

```json
{"chunk_id": "doc_2609.02056_c00", "doc_id": "doc_2609.02056", "chunk_idx": 0,
 "n_chunks_doc": 35, "topic": "nlp", "n_words": 300, "text": "HyGRAIL: Cost-Aware and ..."}
```

**`data/queries/queries/queries.jsonl`**: el conjunto de test de todo el proyecto (se reutiliza en los Hitos 2 y 3), en el formato del enunciado más el fragmento que se dio al LLM para generar la consulta.

```json
{"qid": "q01", "query": "...", "relevant_ids": ["doc_2504.03160"], "source_chunk": "doc_2504.03160_c23"}
```

## Decisiones de diseño principales

* **Corpus**: 5 temas × 800 papers = 4 000 papers, con una ventana de fechas fija para que sea reproducible.
* **Unidad de indexación**: fragmentos de 300 palabras; el IDF y la longitud media de TF-IDF y BM25 se calculan sobre los fragmentos.
* **Evaluación a nivel de documento**: cada paper recibe la puntuación de su mejor fragmento, lo que permite comparar con el RAG del Hito 2.
* **BM25** con la librería `bm25s` (variante de Lucene, k1 = 1.5, b = 0.75). Sus parámetros no se ajustan sobre las consultas, porque son el conjunto de test.
