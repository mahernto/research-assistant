# Hito 2: Sistema RAG

**Grupo:** Antonio Bello, Martín Hernández, Iker Lekuona y Eduardo Jorge Sanjurjo · **Aplicación C1:** asistente de investigación sobre papers de arXiv · **Repositorio:** [github.com/mahernto/research-assistant](https://github.com/mahernto/research-assistant) (rama `hito2`). Detalle y salidas en `milestone_2.ipynb`; cómo reproducirlo, en el [README](README.md#6-hito-2-índice-denso-y-sistema-rag).

<!-- PENDIENTE antes de entregar: completar las celdas marcadas con «—» con la salida del notebook / `python src/rag.py report`, y los párrafos marcados. Borrar este comentario. -->

## Qué se ha hecho

**Recuperación.** Mismos 114 494 fragmentos, mismas 54 consultas y misma evaluación por documento que el Hito 1 (el notebook comprueba que TF-IDF y BM25 reproducen sus cifras). Embeddings con **`BAAI/bge-m3`** (multilingüe, `max_seq_length` 4 096 de 8 192 posibles): **no se trunca ningún fragmento**, frente al 56,2 % que truncaría `multilingual-e5-base` (512 tokens; los fragmentos ocupan 519 tokens de mediana). Base vectorial **Chroma** (coseno, HNSW). Comparamos BM25, densa, **híbrida con RRF** (k = 60), **re-ranking** de los 50 primeros con el cross-encoder `bge-reranker-v2-m3` y **HyDE** (el LLM escribe un pasaje hipotético que se busca en lugar de la consulta), en inglés y con las 54 consultas traducidas al español.

**Generación.** `qwen3:8b` (servidor UC3M, temperatura 0, `think=False`, `num_ctx` 8 192) con K = 5 fragmentos. El prompt pone las reglas en el mensaje de sistema y los fragmentos, con su `[doc_id]` y título, dentro de `<documents>`: responder solo con ellos, citarlos, explicar las **diferencias con la línea de investigación** del usuario, abstenerse con una frase fija si ninguno es relevante y responder en el idioma de la pregunta. Además, un **umbral sobre el coseno máximo** (calibrado en un conjunto aparte) evita llamar al LLM cuando nada es relevante. Por último, reescribimos el asistente como programa **DSPy** (misma recuperación e instrucciones) y lo optimizamos con `BootstrapFewShot`, con una métrica que agrupa los requisitos automáticos y un conjunto de entrenamiento distinto de los de test.

## Resultados

| Recuperación (54 consultas) | Recall@5 | Recall@10 | MRR | Contexto @5 | ES Recall@10 |
|---|---:|---:|---:|---:|---:|
| TF-IDF (Hito 1) | 0,389 | 0,481 | 0,281 | — | — |
| BM25 (Hito 1) | 0,574 | 0,685 | 0,502 | — | — |
| Densa (bge-m3) | 0,648 | 0,722 | 0,544 | — | — |
| Híbrida (RRF) | **0,741** | **0,796** | **0,587** | — | — |
| Híbrida + re-ranking | — | — | — | — | — |
| Híbrida + HyDE | — | — | — | — | — |

La híbrida es la única mejora significativa sobre BM25 (Recall@10 +0,111, IC 95 % [+0,019; +0,222]): BM25 y la densa fallan en consultas distintas (paráfrasis frente a términos exactos). *PENDIENTE: re-ranking, HyDE y español.*

| Requisito funcional (conjunto de prueba) | Métrica | Resultado |
|---|---|---|
| Citar los artículos (54 consultas) | citas a documentos recuperados / citan el artículo fuente | — / — |
| Diferencias con la línea del usuario (15 líneas) | identifica diferencias concretas (juez) | — |
| No inventar artículos (18 sin respuesta) | abstención correcta: solo prompt / prompt + umbral | — / — |
| | abstención errónea en preguntas con respuesta | — |
| Idioma de la pregunta (54 en español) | respuestas en español | — |
| Fidelidad y relevancia (123 con respuesta) | FAITHFUL / RELEVANT (juez) | — / — |
| Validación del juez (25 revisadas a mano) | coincidencias · κ de Cohen | — |
| Tiempo de respuesta | mediana / percentil 90 | — s / — s |
| Optimización con DSPy (los 4 conjuntos) | métrica de requisitos: prompt manual / DSPy sin optimizar / compilado | — / — / — |

**Análisis de errores.** Cada respuesta se clasifica según si el artículo relevante estaba en el contexto y si es buena: *PENDIENTE: reparto entre fallos de recuperación y de generación, y 2-3 ejemplos comentados (sección 3.7).*

## Problemas y decisiones

- **Truncado:** la elección de bge-m3 se basa en medir los tokens con el tokenizador del modelo, no en las 300 palabras (1,74 tokens por palabra).
- **Juez:** un criterio por llamada, tres niveles, razonamiento antes del veredicto y salida JSON con esquema; juez (`llama3.1:8b`) distinto del generador. Validado con 25 respuestas valoradas a mano a ciegas.
- **Un único relevante por consulta:** las métricas de recuperación son una cota inferior; la categoría «buena con otros artículos» del análisis de errores lo cuantifica.
- **Conjuntos nuevos:** las consultas en español, las líneas de investigación y las preguntas sin respuesta los hemos escrito nosotros; la calibración del umbral usa preguntas distintas de las de test.
- **DSPy:** la métrica solo cubre los requisitos automáticos, así que también juzgamos fidelidad y relevancia del programa compilado; sus ejemplos alargan el prompt (ventana de 16 384 tokens).
- **Servidor compartido:** todas las llamadas se guardan en `data/results/` y la ejecución es reanudable.

## Siguiente paso

Probar optimizadores de DSPy más potentes (`MIPROv2`) cuando el servidor esté menos cargado, un generador mayor, y conjuntos de prueba con varios artículos relevantes por consulta. Presentaremos el sistema con la demo `app.py` (Gradio).

## Uso de IA generativa

`qwen3:8b` genera respuestas y pasajes HyDE; `llama3.1:8b` actúa como juez. Se han usado asistentes de IA para apoyar el desarrollo del código, la traducción de las consultas al español y la redacción.
