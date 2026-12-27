# Inventario y plan: Hitos 1-2, correcciones, Hito 3 y entrega final

## Contexto
Aplicación C (asistente de investigación, 4 000 artículos de arXiv). Hitos 1 y 2 entregados. Faltan la extensión (Hito 3), limpiar el proyecto y la entrega final de enero, con una demo ejecutable (front y back). Cada fase se ejecuta solo tras autorizarla.

## 1. Hecho

**Hito 1** (`milestone1/`, `src/corpus_builder.py`, `src/utils.py`)
- Corpus de 4 000 papers (5 temas × 800), 114 494 fragmentos de 300 palabras.
- Preprocesado spaCy (lemas, POS, stopwords, n-gramas, filtro por frecuencia).
- 60 consultas generadas, 12 revisadas a mano, 54 finales.
- TF-IDF y BM25 (Lucene, k1=1,5, b=0,75): BM25 R@5 0,574, R@10 0,685, MRR 0,502.
- Análisis de fallos, notebook ejecutado y MILESTONE_1.md.

**Hito 2** (`src/dense.py`, `rag.py`, `retrieval_extras.py`, `evaluation.py`, `dspy_rag.py`)
- bge-m3 + Chroma; híbrida BM25+densa (RRF); re-ranking; HyDE.
- Híbrida: R@10 0,796, MRR 0,587. Con re-ranking: 0,833 y 0,698.
- Generación con qwen3:8b: 100 % citas válidas, 100 % idioma, 88,9 % abstención (100 % con umbral).
- Juez llama3.1:8b, revisión manual de 25, análisis de errores, DSPy, demo Gradio (`app.py`), `milestone2/MILESTONE_2.md`.

## 2. Qué corregir

### Recuperación (lo más urgente)
| # | Problema | Evidencia | Arreglo |
|---|---|---|---|
| R1 | **BM25 en español contamina el contexto** | `doc_2504.12177` sale en 35 de 54 consultas en español y `doc_2504.12180` en 32. En inglés, ningún documento pasa de 3. Híbrida ES (R@10 0,500, MRR 0,246) peor que densa sola (0,519, 0,419) | Traducir la consulta al inglés antes de recuperar (o usar solo densa en español) |
| R1b | Causa probable, por confirmar | Parecen textos en español dentro del corpus: coinciden palabras como "que" o "para", que el preprocesado inglés no elimina | Revisar su texto y detectar el idioma de todo el corpus |
| R2 | El generador usa la híbrida, no el re-ranking | Contexto @5: 70,4 % frente a 77,8 % | Activar `rerank` |
| R3 | 5 fragmentos no son 5 artículos | Media de 3,4 a 3,9 artículos distintos en el contexto | Máximo 1-2 fragmentos por artículo |
| R4 | Fragmentos sin título ni resumen como contexto de búsqueda | Fragmentos intermedios pierden el tema | Probar un índice de resúmenes fusionado con RRF (barato, no recalcula los 114 000) |
| R5 | Las 54 consultas son el test; no hay desarrollo | Elegir mejoras con ellas sería fuga de datos | Crear unas 40 consultas de desarrollo y decidir ahí |

Recall@5 y @10 son obligatorios en el enunciado: se reportan ambos, no se cambia la métrica para "mejorar".

### Evaluación
- **Juez de fidelidad inservible**: 7,3 % FAITHFUL y κ=0,06 con la revisión manual. Usar un juez mayor (`qwen3:32b` o `llama3.3:70b`, en el servidor UC3M) y evaluar afirmación por afirmación (tipo FactScore). Revalidar con 2 anotadores.
- **Temperatura del generador sin justificar.** El generador (`qwen3:8b`) y el juez (`llama3.1:8b`) son modelos distintos; el experimento cambia solo la temperatura del generador y el juez se mantiene en 0. La temperatura 0 es razonable, pero no hay ninguna prueba de que sea mejor que 0,2. Para justificarlo en el informe, en la fase 3 se comparan 0, 0,2 y 0,7 sobre las consultas de desarrollo (nunca sobre las 54 de test), midiendo citas válidas, abstención y fidelidad. Es un experimento barato; la fidelidad solo cuenta cuando el juez esté arreglado. El valor elegido se fija en `src/rag.py`.
- Un solo relevante por consulta: juzgar el top-10 agrupado de una muestra.
- Falta la métrica explícita de "cobertura documental" (Tabla 3).
- "Diferencias con la línea del usuario" solo tiene 15 casos y depende del mismo juez.

### Entrega y código
- MILESTONE_1 (1 150 palabras) y MILESTONE_2 (803) superan previsiblemente 1 página.
- `requirements.txt` sin versiones; en el equipo de desarrollo actual hay Python 3.14 y faltan las librerías (hace falta un venv 3.12).
- `milestone2/milestone_2_copy.ipynb` sobrante, `.gitignore` modificado sin commit, sin tests, TLS desactivado (`VERIFY_SSL=False`).

## 3. Qué falta

### A. Extensión (Hito 3; hasta 2 puntos, originalidad 0,4)
Debe usar modelado de tópicos o LoRA/QLoRA. Propuesta: **"Mapa de novedad"** con tópicos (BERTopic sobre los embeddings ya calculados, agregados por artículo):
- modelado de tópicos no supervisado sobre el corpus;
- la línea del usuario se asigna a uno o varios tópicos y los artículos recuperados se organizan por tópico;
- métricas de similitud entre la idea y cada artículo, con una puntuación de novedad de la idea (no de los tópicos), relativa a este corpus;
- sugerencia de temas vecinos;
- opcional: evolución del número de artículos por tópico en 2025-2026. No mide el avance del estado del arte y el corpus (800 por tema, por relevancia) la sesga.

Métricas: coherencia NPMI y diversidad frente a LDA, concordancia con las categorías arXiv (NMI), test de intrusión y validación de la puntuación de novedad con líneas conocidas/nuevas.

**Confirmado: etiqueta de enfoque con LLM.** Cada artículo recuperado se etiqueta por prompting (propuesta de método, benchmark, survey, aplicación…). Se evalúa con una muestra etiquetada a mano (accuracy, F1 macro).

**Confirmado: consultas multilingües con modelos de traducción** (`src/translate.py`, nuevo)
- Modelo preentrenado de pesos abiertos: NLLB-200-distilled-600M, comparado con opus-mt y con `qwen3:8b` como traductor. Sin fine-tuning salvo que los resultados lo pidan.
- Pregunta → inglés → recuperación y generación. Esto resuelve además R1.
- Respuesta → idioma original, sin traducir identificadores `[doc_…]` ni títulos. Se compara con generar directamente en ese idioma (hoy 100 % correcto en español) y se queda la mejor.
- Idiomas: español e inglés, más francés y alemán si hay tiempo.
- Métricas: Recall@5/10 y MRR con consulta traducida frente a sin traducir; chrF y COMET usando las consultas inglesas originales como referencia; citas preservadas; idioma correcto; latencia.

La traducción por sí sola no cumple el requisito de tópicos o LoRA: lo cubre el mapa de novedad, y ambas van como una única extensión (máximo 2 puntos en total, según alcance).

### B. Demo front y back
- Back: FastAPI (`/ask`, `/topics`, `/novelty`) reutilizando `rag.RAG`.
- Front: web ligera (chat, fuentes con enlace a arXiv, mapa de tópicos).
- LLM: servidor UC3M o Ollama local (una RTX 5060 portátil admite un 8B cuantizado; hoy solo está descargado `llama3.1:8b`). Embeddings y re-ranker en CPU si no cabe todo en la GPU.
- El front no puntúa como mejora de NLP: se mantiene sencillo.

### C. Entrega final
- Repo limpio: paquete ordenado, comentado, con tests, un solo punto de arranque y README.
- PDF de máximo 2 páginas: decisiones, configuración, requisitos y alucinaciones, evaluación frente al Hito 1, **conclusiones** y **limitaciones** (su omisión penaliza), uso de IA.
- Presentación de enero.

## 4. Orden de ejecución (cada fase con autorización previa)
0. Hecho: este documento y la carpeta `milestone2/`.
1. Entorno (venv 3.12) y reproducción de las cifras actuales.
2. Recuperación: R1-R5 (`dense.py`, `rag.py`, `retrieval_extras.py`).
3. Regenerar respuestas y mejorar el juez (`evaluation.py`).
   - Después, y **antes de la extensión**, experimento de temperatura del generador (ver "Evaluación", sección 2).
4. Extensión: traducción (`src/translate.py`, se adelanta a la fase 2 porque arregla R1), tópicos y novedad (`src/topics.py`) y etiqueta de enfoque.
5. Back y front (`app.py` pasa a `backend/` y `frontend/`).
6. Limpieza, informe y presentación.

## Verificación
- Las cifras del Hito 1 se reproducen exactas antes de tocar nada.
- Cada cambio de recuperación: Recall@5/10 y MRR con IC bootstrap (`utils.bootstrap`), en desarrollo y después una sola vez en test, en inglés y español.
- Demo: arranque desde un clon limpio siguiendo el README; una pregunta en inglés, otra en español y otra sin respuesta.
