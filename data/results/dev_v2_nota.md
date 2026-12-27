# Recuperación en desarrollo con ampliada_v2

Se eliminaron los cinco pares indicados de la versión ampliada. Quedan 56 pares relevantes en 40 consultas. Entre los ocho métodos originales se mantienen todos los primeros puestos, tanto con 40 consultas como con 39 sin dev_01. Reranking lidera las cuatro métricas en inglés y tres en español. Híbrido + HyDE lidera Recall@10 en español.

Al incorporar Traducción + reranking en español, obtiene la media más alta en las cuatro métricas en ambos conjuntos. En las 40 consultas, su ventaja sobre Híbrido + HyDE en Recall@10 es de 0,10 puntos porcentuales. El intervalo pareado incluye el cero. En nDCG@10 mejora 9,95 puntos sobre Reranking y 12,09 sobre Híbrido + HyDE, con ambos intervalos por encima de cero.

## Condiciones

- La traducción se generó con qwen3:8b, temperatura 0, usando únicamente el texto español. Se pidió preservar el significado y la terminología, sin añadir información ni responder a la consulta. Se mantuvo la traducción literal de «puerta trasera» en dev_01.
- La tabla de métricas utiliza los rankings originales para los ocho métodos previos y la nueva ejecución para las traducciones. Los resultados se agrupan por artículo con la máxima puntuación de sus fragmentos. Recall se promedia por consulta, MRR@10 usa el primer acierto y nDCG@10 usa relevancia binaria.
- El bootstrap pareado usa 10.000 muestras de 40 consultas con reemplazo, semilla 20261227, generador NumPy default_rng y percentiles 2,5 y 97,5. Las diferencias son A menos B. La variación de generación no forma parte del remuestreo.
- El tiempo medio suma la duración de la llamada a UC3M y el procesamiento local por consulta con modelos e índice cargados, sin caché de resultados, en Apple Silicon con MPS. Se excluye la carga inicial. Las llamadas y el procesamiento se cronometraron por separado.
- Para medir HyDE se regeneraron los pasajes con el mismo prompt y modelo. Cambiaron 19 de 40 pasajes y 23 de 40 rankings. El CSV de bootstrap incluye tanto los rankings originales como los cronometrados. En la segunda ejecución, el intervalo de la diferencia de Recall@10 entre Reranking e Híbrido + HyDE incluye el cero. El reranking sin traducción reprodujo los 40 rankings.
