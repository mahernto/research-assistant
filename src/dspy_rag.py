"""El asistente de investigación como programa DSPy, optimizado con BootstrapFewShot (sección 3.9 del notebook).

En lugar de escribir el prompt a mano (src/rag.py), DSPy (Khattab et al., 2023) lo construye a partir de una
Signature (entradas, salidas e instrucciones) y un Module (la recuperación es nuestra; solo se optimiza la llamada al
LLM). BootstrapFewShot ejecuta el programa sobre un conjunto de entrenamiento y guarda como ejemplos (demos) las
trazas que superan la métrica; el programa compilado los incluye en su prompt.

- Recuperación: la misma que el sistema principal (rag.RETRIEVER, K = 5).
- Métrica: los requisitos que se comprueban automáticamente, sin juez ni respuestas de referencia: no abstenerse si
  hay respuesta, citas válidas, citar el artículo fuente si está en el contexto, abstenerse con la frase exacta si no
  hay respuesta y responder en el idioma de la pregunta.
- Entrenamiento: el conjunto de calibración (abstention_calibration.jsonl) y 9 preguntas en español
  (dspy_train_es.jsonl). Ninguna está en los conjuntos de test; la comparación se hace sobre los cuatro de test.
- LLM: DSPy llama al servidor de la UC3M a través de rag.chat (misma clave, temperatura 0, think=False), con una
  ventana de 16 384 tokens porque los demos incluyen sus documentos.

    python src/dspy_rag.py compile    # optimiza y guarda data/results/config/dspy_<modelo>_<recuperación>_k5.json
    python src/dspy_rag.py run        # respuestas a los conjuntos de test sin optimizar y compilado
    python src/dspy_rag.py report     # tabla comparativa con el prompt manual
"""
import argparse
import hashlib
import os
import random
import time

import numpy as np
import dspy
from dspy.clients.engines.base import validate_request
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events

import evaluation as E
import rag
import utils

NUM_CTX = 16384            # los demos llevan sus 5 documentos: con 2 demos el prompt ronda los 9 000 tokens
MAX_DEMOS = 2              # demos que puede añadir BootstrapFewShot
TRAIN_FILES = [rag.CALIBRATION_FILE, os.path.join(utils.DSPY_DIR, 'dspy_train_es.jsonl')]
VARIANTS = ('dspy-zeroshot', 'dspy-compiled')


# --------------------------------------------------------------------------------------------------
# LLM: un engine de DSPy que llama al servidor con rag.chat
# --------------------------------------------------------------------------------------------------
def _text(parts):
    return ''.join(p.text for p in parts if isinstance(p, TextPart))


def _role(m):
    return str(getattr(m.role, 'value', m.role))


class ChatEngine:
    """Engine de DSPy (complete(Request) -> Response) sobre rag.chat: servidor UC3M u Ollama local."""

    def __init__(self, model=rag.LLM_MODEL, backend=rag.BACKEND, num_ctx=NUM_CTX):
        self.model, self.backend, self.num_ctx = model, backend, num_ctx

    def complete(self, request):
        validate_request(request)
        messages = []
        if request.system is not None:
            messages.append({'role': 'system',
                             'content': request.system if isinstance(request.system, str) else _text(request.system)})
        messages += [{'role': _role(m), 'content': _text(m.parts)} for m in request.messages]
        text = rag.chat(messages, self.model, self.backend, num_ctx=self.num_ctx)
        return Response(id=None, model=self.model, message=Message.assistant([TextPart(text)]), finish_reason='stop',
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


class AsyncChatEngine:
    def __init__(self, sync):
        self.sync = sync

    async def complete(self, request):
        return self.sync.complete(request)

    async def stream(self, request):
        for event in self.sync.stream(request):
            yield event

    async def aclose(self):
        pass


def configure(model=rag.LLM_MODEL, backend=rag.BACKEND):
    """Configura DSPy con el generador. La caché de DSPy evita repetir llamadas idénticas."""
    engine = ChatEngine(model, backend)
    lm = dspy.LM(f'ollama/{model}', engine=engine, async_engine=AsyncChatEngine(engine), cache=True)
    dspy.configure(lm=lm)
    return lm


# --------------------------------------------------------------------------------------------------
# Signature y módulo
# --------------------------------------------------------------------------------------------------
class ResearchAnswer(dspy.Signature):
    """Answer as a research assistant over arXiv papers, using ONLY the given documents."""
    documents: list[str] = dspy.InputField(desc='retrieved passages; each starts with the paper identifier in square '
                                                'brackets, e.g. [doc_2504.03160], and the paper title')
    request: str = dspy.InputField(desc='the user request: a topic to find papers on, or a description of their '
                                        'own research line')
    language: str = dspy.InputField(desc='language the whole answer must be written in (the language of the request)')
    abstention_phrase: str = dspy.InputField(desc='exact sentence to reply with if no document is relevant')
    answer: str = dspy.OutputField(desc='answer in `language`, citing papers as [doc_id]')


# Mismas reglas que el prompt manual (rag.SYSTEM_PROMPT), como instrucciones de la Signature
# El idioma y la frase de abstención, que el prompt manual inserta según el idioma de la pregunta, aquí son entradas.
INSTRUCTIONS = rag.SYSTEM_PROMPT.format(abstain='ABSTAIN', language='the language given in `language`').replace(
    'inside <documents>', 'in `documents`').replace('<documents>', '`documents`').replace(
    '"ABSTAIN"', 'the sentence given in `abstention_phrase`')
SIGNATURE = ResearchAnswer.with_instructions(INSTRUCTIONS)


class ResearchAssistant(dspy.Module):
    """Recuperación (no se optimiza) + generación (dspy.Predict sobre SIGNATURE, sí se optimiza)."""

    def __init__(self, retriever, k=rag.K):
        super().__init__()
        self.retriever, self.k, self._hits = retriever, k, {}
        self.generate = dspy.Predict(SIGNATURE)

    def hits(self, request):
        if request not in self._hits:                    # la recuperación se reutiliza durante la compilación
            self._hits[request] = self.retriever.search(request, k=self.k)
        return self._hits[request]

    def forward(self, request, lang=None):
        lang = lang if lang in rag.LANGUAGES else rag.query_language(request)
        hits = self.hits(request)
        docs = [f'[{h["doc_id"]}] "{h["title"]}" (fragment {h["chunk_idx"]})\n{h["text"]}' for h in hits]
        pred = self.generate(documents=docs, request=request, language=rag.LANGUAGES[lang],
                             abstention_phrase=E.ABSTAIN[lang])
        return dspy.Prediction(answer=pred.answer, hits=hits)


# --------------------------------------------------------------------------------------------------
# Métrica y datos de entrenamiento
# --------------------------------------------------------------------------------------------------
def requirement_checks(answer, hits, answerable, relevant_ids, lang):
    """Lista de comprobaciones (bool) de los requisitos automáticos para una respuesta."""
    retrieved = [h['chunk_id'] for h in hits]
    docs = {h['doc_id'] for h in hits}
    if answerable:
        c = E.check_citations(answer, retrieved)
        checks = [not E.is_abstention(answer), bool(c['cited']) and not c['invented']]
        if docs & set(relevant_ids):
            checks.append(any(d in c['cited'] for d in relevant_ids))
    else:
        checks = [E.is_abstention(answer, strict=True)]
    checks.append(E.detect_language(answer) == lang)
    return checks


def requirement_metric(example, pred, trace=None):
    """Media de las comprobaciones; durante el bootstrapping (trace) solo vale un demo que las cumple todas."""
    checks = requirement_checks(pred.answer, pred.hits, example.answerable, example.relevant_ids, example.lang)
    return all(checks) if trace is not None else float(np.mean(checks))


def trainset():
    """Ejemplos de entrenamiento barajados con semilla fija: BootstrapFewShot se queda con las primeras trazas que
    superan la métrica, así que sin barajar todos los demos serían preguntas en inglés con respuesta."""
    rows = [r for f in TRAIN_FILES for r in utils.read_jsonl(f)]
    random.Random(utils.SEED).shuffle(rows)
    return [dspy.Example(request=r['query'], answerable=r['answerable'], relevant_ids=r['relevant_ids'],
                         lang=r.get('lang', 'en'), qid=r['qid']).with_inputs('request') for r in rows]


# --------------------------------------------------------------------------------------------------
# Compilación y adaptador con la interfaz de rag.RAG (para reutilizar la ejecución y la evaluación)
# --------------------------------------------------------------------------------------------------
def program_path(model=rag.LLM_MODEL, retriever=rag.RETRIEVER, k=rag.K):
    return os.path.join(utils.CONFIG_DIR, f'dspy_{rag.run_tag(model=model, k=k, retriever=retriever)}.json')


def compile_program(retriever, path=None, max_demos=MAX_DEMOS):
    """BootstrapFewShot sobre trainset(). Si ya hay un programa compilado guardado, lo carga."""
    path = path or program_path()
    program = ResearchAssistant(retriever)
    if os.path.exists(path):
        program.load(path)
        return program
    opt = dspy.BootstrapFewShot(metric=requirement_metric, max_bootstrapped_demos=max_demos, max_labeled_demos=0,
                                max_rounds=1)
    compiled = opt.compile(ResearchAssistant(retriever), trainset=trainset())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    compiled.save(path)
    return compiled


def demos(program):
    """Demos que eligió el optimizador: list[dict] con la petición y la respuesta."""
    return [{'request': d.get('request'), 'answer': d.get('answer')} for d in program.generate.demos]


class DSPySystem:
    """Adaptador: misma interfaz que rag.RAG.answer, para usar rag.run_answers y las métricas de evaluation."""

    def __init__(self, program, variant, model=rag.LLM_MODEL, retriever_name=rag.RETRIEVER):
        self.program, self.variant, self.model = program, variant, model
        self.retriever_name, self.k = retriever_name, program.k
        demo_key = '|'.join(str(d) for d in demos(program))
        self.prompt_version = f'{variant}-' + hashlib.sha1((INSTRUCTIONS + demo_key).encode()).hexdigest()[:8]

    def answer(self, question, lang=None):
        lang = lang if lang in rag.LANGUAGES else rag.query_language(question)
        t0 = time.time()
        hits = self.program.hits(question)
        t1 = time.time()
        pred = self.program(request=question, lang=lang)
        t2 = time.time()
        return {'query': question, 'lang': lang, 'answer': pred.answer, 'retrieved': [h['chunk_id'] for h in hits],
                'retrieved_docs': list(dict.fromkeys(h['doc_id'] for h in hits)),
                'titles': {h['doc_id']: h['title'] for h in hits}, 'context': rag.build_context(hits),
                'top_cosine': None, 'skipped_llm': False, 'model': self.model, 'k': self.k,
                'retriever': self.retriever_name, 'prompt_version': self.prompt_version,
                'seconds_retrieval': round(t1 - t0, 2), 'seconds_llm': round(t2 - t1, 2), 'seconds_total': round(t2 - t0, 2)}


def answers_path(name, variant, model=rag.LLM_MODEL, retriever=rag.RETRIEVER, k=rag.K):
    return os.path.join(rag.answers_dir(name), f'answers_{name}_{variant}_{rag.run_tag(model=model, k=k, retriever=retriever)}.jsonl')


def run_variant(system):
    """Respuestas del sistema a los cuatro conjuntos de test. Devuelve {conjunto: list[dict]}."""
    return {name: rag.run_answers(system, rag.load_set(name),
                                  answers_path(name, system.variant, system.model, system.retriever_name, system.k))
            for name in rag.SETS}


# --------------------------------------------------------------------------------------------------
# Comparación con el prompt manual (requisitos automáticos)
# --------------------------------------------------------------------------------------------------
def metric_score(answers):
    """Media de requirement_metric sobre todas las respuestas de test (la métrica que optimiza DSPy)."""
    scores = []
    for rows in answers.values():
        for r in rows:
            hits = [{'chunk_id': c, 'doc_id': E.to_doc_id(c)} for c in r['retrieved']]
            scores.append(np.mean(requirement_checks(r['answer'], hits, r['answerable'], r['relevant_ids'], r['lang'])))
    return 100 * float(np.mean(scores)) if scores else float('nan')


def comparison_table(variants):
    """variants: {nombre: {conjunto: respuestas}} -> una fila por variante con los requisitos automáticos (%)."""
    rows = []
    for label, answers in variants.items():
        en, es, rl, ab = (answers.get(n) or [] for n in ('queries', 'queries_es', 'research_lines', 'abstention'))
        answerable = en + es + rl
        if not answerable:
            continue
        c = E.citation_metrics(answerable)
        rows.append({'variante': label, 'métrica DSPy (%)': metric_score(answers),
                     'citas válidas (%)': c['pct_citas_validas'], 'cita el artículo fuente (%)': c['pct_cita_fuente'],
                     'idioma correcto, ES (%)': E.language_metrics(es).get('pct_idioma_correcto_es', float('nan')),
                     'abstención correcta (%)': E.abstention_metrics(ab)['pct_abstencion_estricta'] if ab else float('nan'),
                     'abstención errónea (%)': E.abstention_metrics([], answerable)['pct_abstencion_erronea'],
                     'tiempo mediano (s)': E.timing(answerable)['mediana_s']})
    return rows


def load_variants(model=rag.LLM_MODEL, retriever=rag.RETRIEVER, k=rag.K):
    """Respuestas guardadas: prompt manual (rag) y las dos variantes de DSPy."""
    manual, _ = rag.load_results(model, k, retriever)
    out = {'prompt manual (rag.py)': manual}
    for v in VARIANTS:
        out[v] = {n: rag._read(answers_path(n, v, model, retriever, k)) for n in rag.SETS}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['compile', 'run', 'report'])
    ap.add_argument('--model', default=rag.LLM_MODEL)
    ap.add_argument('--retriever', default=rag.RETRIEVER, choices=['hybrid', 'rerank'])
    ap.add_argument('--backend', default=rag.BACKEND, choices=['uc3m', 'ollama'])
    args = ap.parse_args()
    if args.command == 'report':
        print(rag.md_table(comparison_table(load_variants(args.model, args.retriever))))
        return
    configure(args.model, args.backend)
    retriever = rag.build_retriever(args.retriever)
    path = program_path(args.model, args.retriever)
    compiled = compile_program(retriever, path)
    print(f'Programa compilado en {path} con {len(demos(compiled))} demos')
    if args.command == 'run':
        for variant, program in [('dspy-zeroshot', ResearchAssistant(retriever)), ('dspy-compiled', compiled)]:
            run_variant(DSPySystem(program, variant, args.model, args.retriever))
        print(rag.md_table(comparison_table(load_variants(args.model, args.retriever))))


if __name__ == '__main__':
    main()
