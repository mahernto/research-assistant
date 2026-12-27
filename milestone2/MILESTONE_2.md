# Hito 2: Sistema RAG

**Grupo:** Antonio Bello, Martín Hernández, Iker Lekuona y Eduardo Jorge Sanjurjo · **Aplicación C1:** asistente de investigación sobre papers de arXiv · **Repositorio:** [github.com/mahernto/research-assistant](https://github.com/mahernto/research-assistant) (rama `main`). Detalle y salidas en `milestone_2.ipynb`.

## Decisiones

- **Datos:** mismos 114 494 fragmentos, 54 consultas y evaluación por documento que el Hito 1 (TF-IDF y BM25 reproducen sus cifras).
- **Embeddings:** `BAAI/bge-m3`, `max_seq_length` 4 096 (8 192 posibles). **0 % de fragmentos truncados** (mediana 519 tokens, máx. 3 590). `multilingual-e5-base` (512) truncaría el 56,2 %.
- **Base vectorial:** Chroma, coseno. **Recuperación:** BM25 + densa con RRF (k = 60), K = 5 fragmentos. Probamos también re-ranking (`bge-reranker-v2-m3`, 50 primeros) y HyDE.
- **LLM:** `qwen3:8b`, temperatura 0. Prompt: responder solo con los fragmentos (`[doc_id]` y título), citarlos, explicar diferencias con la línea de investigación del usuario, abstenerse con frase fija y responder en el idioma de la pregunta. Umbral de coseno 0,597 para abstenerse sin llamar al LLM.

## Recuperación frente al baseline

| 54 consultas | Recall@5 | Recall@10 | MRR | Contexto @5 | ES Recall@10 |
|---|---:|---:|---:|---:|---:|
| TF-IDF (Hito 1) | 0,389 | 0,481 | 0,281 | 31,5 % | 0,019 |
| BM25 (Hito 1) | 0,574 | 0,685 | 0,502 | 55,6 % | 0,000 |
| Densa (bge-m3) | 0,648 | 0,722 | 0,544 | 61,1 % | 0,519 |
| Híbrida (RRF) | 0,741 | 0,796 | 0,587 | 70,4 % | 0,500 |
| Híbrida + re-ranking | **0,796** | **0,833** | **0,698** | **77,8 %** | **0,537** |
| Híbrida + HyDE | 0,722 | 0,778 | 0,559 | 68,5 % | 0,463 |

La híbrida mejora a BM25 en Recall@10 (+0,111, IC 95 % [+0,019; +0,222]) y el re-ranking mejora el MRR de la híbrida (+0,111 [+0,022; +0,205]). HyDE no aporta. En español, BM25 y TF-IDF fallan. Usamos la híbrida; el re-ranking es la mejora pendiente.

## Evaluación de los requisitos

| Requisito (conjunto de prueba) | Métrica | Resultado |
|---|---|---|
| Citar (54 consultas) | citas a documentos recuperados / citan el artículo fuente | 100 % / 100 % (ES: 90,5 %) |
| Diferencias con la línea del usuario (15) | juez | 80 % |
| No inventar (18 sin respuesta) | abstención: prompt / prompt + umbral | 88,9 % / 100 % |
| | abstención errónea (con respuesta) | 6,5 % / 8,1 % |
| Idioma (54 en español) | respuestas en español | 100 % |
| Fidelidad y relevancia (123) | FAITHFUL / RELEVANT (juez) | 7,3 % / 95,9 % |
| Validación del juez (25) | coincidencias · κ | fidelidad 7/25 · 0,06; relevancia 22/25 · 0,38 |
| Tiempo | mediana / p90 | 2,7 s / 11,5 s |
| DSPy (`BootstrapFewShot`) | métrica: manual / sin optimizar / compilado | 95,3 / 94,8 / 93,9 % |

**Limitación del juez.** `llama3.1:8b` es muy estricto (80,5 % PARTIAL; 87 % en inglés). Validado con 25 respuestas revisadas a mano. Discrepan en fidelidad, donde el juez es siempre más duro; las cifras de fidelidad son una cota inferior, no la tasa real de alucinación. DSPy no mejora el prompt manual, que mantenemos.

## Ejemplos y análisis de errores

Reparto (artículo en el contexto / respuesta buena): en inglés, 16 fallos de recuperación y 36 de generación; en español, 33 y 20. El español es sobre todo un problema de recuperación.

- **es_q01** (aprender con búsquedas web): cita DeepResearcher y el curriculum con RAG, ambos en el contexto. Respuesta correcta; el juez da UNFAITHFUL por exceso de rigor.
- **es_q27** (interrupciones en modelos de voz): el contexto no contiene el tema y responde «No lo sé». Abstención correcta, fallo de recuperación.
- **es_q24** (ajuste automático con pocos datos): BM25 y densa fallan en esta consulta y el modelo cita un artículo tangencial (baselines automáticos). Fallo de recuperación con respuesta parcialmente relevante.

## Reproducir

```bash
pip install -r requirements.txt
python src/dense.py build                 # embeddings bge-m3 + Chroma (~6 h)
export UC3M_LLM_KEY=...                   # nunca en el repositorio
python src/rag.py calibrate               # umbral de abstención (sin LLM)
python src/rag.py run                     # respuestas y juicios (cacheados en data/results/)
python src/rag.py report                  # tablas de este informe
```

La evaluación completa está en `milestone_2.ipynb`. Más detalle en el [README](../README.md#6-hito-2-índice-denso-y-sistema-rag).

## Siguiente paso

Pasar el generador a la recuperación con re-ranking (`bge-reranker-v2-m3`), mejorar la recuperación en español (descartar BM25 en inglés o traducir la consulta) y ajustar o sustituir el juez de fidelidad para mejorar su calibración. Para el Hito 3 añadiremos la extensión del proyecto (modelado de tópicos o ajuste con LoRA/QLoRA) y presentaremos la demo `app.py`.

## IA generativa

`qwen3:8b` genera respuestas y pasajes HyDE; `llama3.1:8b` juzga. Se usaron asistentes de IA para el código, la traducción de consultas y la redacción.
