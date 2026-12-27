"""Demo del asistente de investigación (para la presentación): una interfaz de chat en el navegador.

Desde la raíz del repositorio, con data/chroma/, data/chunks/ y la clave en UC3M_LLM_KEY:

    python app.py            # abre http://127.0.0.1:7860

Usa la misma configuración que la evaluación (src/rag.py) y, si existe, el umbral de abstención calibrado.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import gradio as gr

import rag

_system = []


def system():
    if not _system:
        _system.append(rag.RAG(retriever_name=rag.DEMO_RETRIEVER,
                               threshold=rag.load_threshold(rag.BILINGUAL_THRESHOLD_FILE)))
    return _system[0]


def sources_md(r):
    lines = []
    for d in r['retrieved_docs']:
        arxiv = d.removeprefix('doc_')
        cited = ' ✓ citado' if f'[{d}]' in r['answer'] or d in r['answer'] else ''
        lines.append(f'- [{r["titles"][d]}](https://arxiv.org/abs/{arxiv}) `{d}`{cited}')
    return '\n'.join(lines)


def respond(message, history):
    r = system().answer(message)
    meta = (f"\n\n---\n**Documentos recuperados** ({r['seconds_total']:.1f} s · coseno máx. {r['top_cosine']:.2f}"
            f"{' · sin generar respuesta: por debajo del umbral' if r['skipped_llm'] else ''})\n\n{sources_md(r)}")
    return r['answer'] + meta


demo = gr.ChatInterface(
    respond,
    title='Research assistant · arXiv (UC3M, PLN)',
    description=(f'RAG sobre 4 000 artículos de arXiv: búsqueda híbrida con reranking y traducción al inglés '
                 'de las consultas en español para la búsqueda. Generación con '
                 f'{rag.LLM_MODEL}. Responde solo con los artículos recuperados, los cita y dice que no lo sabe '
                 'si no hay ninguno relevante.'),
    examples=['I am looking for methods to safely train reinforcement learning agents that avoid catastrophic failures.',
              'Mi investigación usa LiDAR compartido entre vehículos para ver detrás de obstáculos. ¿Qué trabajos '
              'relacionados hay y en qué se diferencia mi enfoque?',
              '¿Cuál es el precio medio del alquiler en Madrid?'],
)

if __name__ == '__main__':
    demo.launch()
