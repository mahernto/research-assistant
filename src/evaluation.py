"""Evaluación de la generación del Hito 2: un número por requisito funcional del asistente de investigación.

| Requisito                                            | Comprobación                                         |
|------------------------------------------------------|------------------------------------------------------|
| Recuperar artículos relevantes y citarlos            | citas válidas, cita del artículo fuente (automático) |
| Identificar diferencias con la línea del usuario     | LLM como juez, criterio 'differences'                |
| No inventar artículos si no hay ninguno relevante    | abstención (automático)                              |
| Responder en el idioma de la pregunta                | detección de idioma (automático)                     |
| Respuestas fieles al contexto y relevantes           | LLM como juez, criterios 'faithfulness' y 'relevance'|
| Tiempo de respuesta                                  | mediana y percentil 90                               |

No depende del LLM ni de la recuperación: trabaja sobre respuestas ya generadas (ver rag.RAG.answer), dicts con
    qid, query, lang, answer, retrieved (chunk_id), retrieved_docs (doc_id), relevant_ids, context, seconds, top_cosine

El juez sigue las pautas de clase: un criterio por llamada, escala de tres niveles, razonamiento ANTES del veredicto
(si el modelo escribe primero la nota, la justificación solo la racionaliza), temperatura 0 y salida JSON
restringida por un esquema. Se valida con una muestra revisada a mano y el kappa de Cohen.
"""
import csv
import json
import os
import random
import re
import unicodedata

import numpy as np

SEED = 42

# --------------------------------------------------------------------------------------------------
# Convenciones compartidas con el prompt del generador (src/rag.py)
# --------------------------------------------------------------------------------------------------
ABSTAIN = {'en': "I don't know: the retrieved documents do not contain this information.",
           'es': 'No lo sé: los documentos recuperados no contienen esta información.'}
ABSTAIN_PHRASE = ABSTAIN['en']

DOC_ID_RE = re.compile(r'doc_\d{4}\.\d{4,5}')            # doc_2504.03160 (el sufijo _cNN, si lo hay, se ignora)
BRACKET_RE = re.compile(r'\[([^\[\]]*doc_[^\[\]]*)\]')    # [doc_...] o [doc_a, doc_b]

ABSTAIN_PATTERNS = [
    r"i don'?t know", r'i do not know', r'no lo s[eé]', r'no dispongo de informaci[oó]n',
    r'no (?:puedo|es posible) (?:responder|contestar)',
    r'(?:el|los) (?:contexto|documentos?|fragmentos?)[^.]{0,60}no (?:contiene|contienen|incluye|incluyen|menciona|mencionan)',
    r'no (?:hay|encuentro|aparece|se menciona)[^.]{0,60}(?:informaci[oó]n|documentos?|art[ií]culos?)',
    r"(?:cannot|can't|can not) answer",
    r"(?:context|documents?|passages?)[^.]{0,60}(?:do(?:es)? not|don't|doesn't) (?:contain|include|provide|mention)",
    r'not enough information', r'insufficient information',
]
ABSTAIN_RE = re.compile('|'.join(ABSTAIN_PATTERNS), re.I)


def _norm(text):
    """Minúsculas, sin tildes ni puntuación y con espacios compactados, para comparar frases."""
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())


def to_doc_id(identifier):
    """'doc_2504.03160_c23' -> 'doc_2504.03160'. Si no es un identificador de documento, devuelve None."""
    m = DOC_ID_RE.search(identifier)
    return m.group(0) if m else None


def pct(x):
    return 100 * float(np.mean(x)) if len(x) else float('nan')


# --------------------------------------------------------------------------------------------------
# Citas
# --------------------------------------------------------------------------------------------------
def extract_citations(answer):
    """Identificadores de documento citados entre corchetes, en orden y sin repetir."""
    cited = []
    for group in BRACKET_RE.findall(answer):
        for d in DOC_ID_RE.findall(group):
            if d not in cited:
                cited.append(d)
    return cited


def check_citations(answer, retrieved):
    """{'cited', 'valid' (estaban en el contexto), 'invented' (no estaban: inventadas o recordadas)}."""
    context_docs = {to_doc_id(r) for r in retrieved} - {None}
    cited = extract_citations(answer)
    return {'cited': cited, 'valid': [d for d in cited if d in context_docs],
            'invented': [d for d in cited if d not in context_docs]}


def is_abstention(answer, strict=False):
    """¿La respuesta es una abstención? strict=True exige una de las frases exactas del prompt (ABSTAIN)."""
    norm = _norm(answer)
    if any(_norm(p) in norm for p in ABSTAIN.values()):
        return True
    return False if strict else bool(ABSTAIN_RE.search(answer))


def citation_metrics(responses):
    """Citas en respuestas a preguntas con respuesta (las abstenciones no se cuentan: no deben citar).

      pct_citas_validas            % de citas que corresponden a documentos recuperados (métrica del enunciado)
      pct_respuestas_con_cita      % de respuestas con al menos una cita
      pct_respuestas_todas_validas % de respuestas con cita(s) y ninguna inventada
      pct_cita_fuente              % de respuestas que citan el artículo relevante (de las que lo tenían en el contexto)
    """
    rows = [r for r in responses if not is_abstention(r['answer'])]
    checks = [check_citations(r['answer'], r['retrieved']) for r in rows]
    n_cited = sum(len(c['cited']) for c in checks)
    n_valid = sum(len(c['valid']) for c in checks)
    src = [any(d in c['cited'] for d in r['relevant_ids']) for r, c in zip(rows, checks)
           if any(d in r['retrieved_docs'] for d in r['relevant_ids'])]
    return {'respuestas': len(rows), 'citas': n_cited,
            'pct_citas_validas': 100 * n_valid / n_cited if n_cited else float('nan'),
            'pct_respuestas_con_cita': pct([bool(c['cited']) for c in checks]),
            'pct_respuestas_todas_validas': pct([bool(c['cited']) and not c['invented'] for c in checks]),
            'pct_cita_fuente': pct(src),
            'respuestas_con_citas_inventadas': [r['qid'] for r, c in zip(rows, checks) if c['invented']]}


# --------------------------------------------------------------------------------------------------
# Abstención (solo con el prompt, o con el prompt y un umbral de recuperación previo)
# --------------------------------------------------------------------------------------------------
def with_threshold(responses, threshold):
    """Simula la abstención previa: si el mayor coseno denso de la recuperación es menor que threshold, el sistema
    no llama al LLM y responde con la frase de abstención. Devuelve copias de las respuestas."""
    out = []
    for r in responses:
        r = dict(r)
        if threshold is not None and r.get('top_cosine') is not None and r['top_cosine'] < threshold:
            r['answer'], r['skipped_llm'] = ABSTAIN.get(r.get('lang', 'en'), ABSTAIN['en']), True
        out.append(r)
    return out


def abstention_metrics(responses_unanswerable, responses_answerable=None):
    """% de abstenciones en preguntas sin respuesta (estricto: frase exacta; permisivo: cualquier formulación)
    y % de abstenciones erróneas en preguntas con respuesta."""
    strict = [is_abstention(r['answer'], strict=True) for r in responses_unanswerable]
    lenient = [is_abstention(r['answer']) for r in responses_unanswerable]
    out = {'preguntas': len(responses_unanswerable), 'pct_abstencion_estricta': pct(strict),
           'pct_abstencion_permisiva': pct(lenient),
           'respondieron_en_vez_de_abstenerse': [r['qid'] for r, a in zip(responses_unanswerable, lenient) if not a]}
    if responses_answerable:
        wrong = [is_abstention(r['answer']) for r in responses_answerable]
        out['pct_abstencion_erronea'] = pct(wrong)
        out['abstenciones_erroneas'] = [r['qid'] for r, a in zip(responses_answerable, wrong) if a]
    return out


def calibrate_threshold(top_cos_answerable, top_cos_unanswerable):
    """Umbral de coseno que mejor separa, en el conjunto de CALIBRACIÓN, preguntas con y sin respuesta
    (máxima exactitud equilibrada; en caso de empate, el punto medio del intervalo). No usa los conjuntos de test."""
    a, u = np.asarray(top_cos_answerable), np.asarray(top_cos_unanswerable)
    cands = np.unique(np.concatenate([a, u]))
    mids = np.concatenate([[cands[0] - 1e-6], (cands[:-1] + cands[1:]) / 2, [cands[-1] + 1e-6]])
    bal = np.array([((a >= t).mean() + (u < t).mean()) / 2 for t in mids])
    best = np.flatnonzero(bal == bal.max())
    t = float(np.mean(mids[best[[0, -1]]]))
    return {'umbral': t, 'exactitud_equilibrada': float(bal.max()),
            'con_respuesta_que_pasan': pct(a >= t), 'sin_respuesta_que_se_cortan': pct(u < t)}


# --------------------------------------------------------------------------------------------------
# Idioma
# --------------------------------------------------------------------------------------------------
_ES = set('el la los las de del que y en un una por para con no es son se su sus al lo como más pero este esta estos '
          'artículo artículos documento documentos sobre propone proponen investigación tu línea diferencia'.split())
_EN = set('the of and to in is are for with that this on by from as an be it its these which paper papers '
          'propose proposes research your line difference'.split())


def strip_for_language(text):
    """Quita citas, identificadores y títulos entre comillas (pueden ir en inglés aunque la respuesta sea en español)."""
    text = BRACKET_RE.sub(' ', text)
    text = re.sub(r'"[^"]{3,200}"|“[^”]{3,200}”|\*[^*]{3,200}\*', ' ', text)
    return DOC_ID_RE.sub(' ', text)


def detect_language(text):
    """'es' / 'en' / otro código ISO. Usa langdetect (semilla fija) si está instalado; si no, cuenta palabras vacías."""
    text = strip_for_language(text)
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = SEED
        return detect(text)
    except ImportError:
        words = re.findall(r'[a-záéíóúñü]+', text.lower())
        es, en = sum(w in _ES for w in words), sum(w in _EN for w in words)
        return 'es' if es > en else 'en'
    except Exception:          # texto vacío o sin letras
        return 'unknown'


def language_metrics(responses):
    """% de respuestas en el idioma de la pregunta (campo 'lang'), por idioma."""
    rows = {}
    for r in responses:
        rows.setdefault(r.get('lang', 'en'), []).append(detect_language(r['answer']) == r.get('lang', 'en'))
    return {f'pct_idioma_correcto_{lang}': pct(v) for lang, v in sorted(rows.items())} | \
           {f'respuestas_{lang}': len(v) for lang, v in sorted(rows.items())}


# --------------------------------------------------------------------------------------------------
# Recuperación vista por el generador y tiempos
# --------------------------------------------------------------------------------------------------
def context_recall(responses):
    """% de respuestas con el artículo relevante entre los K fragmentos del contexto (lo que ve el LLM)."""
    return pct([any(d in r['retrieved_docs'] for d in r['relevant_ids']) for r in responses])


def timing(responses, key='seconds_total'):
    t = np.array([r.get(key, r.get('seconds', np.nan)) for r in responses], float)
    t = t[~np.isnan(t)]
    return {'mediana_s': float(np.median(t)) if len(t) else float('nan'),
            'p90_s': float(np.percentile(t, 90)) if len(t) else float('nan'), 'n': int(len(t))}


# --------------------------------------------------------------------------------------------------
# LLM como juez
# --------------------------------------------------------------------------------------------------
LEVELS = {'faithfulness': ['FAITHFUL', 'PARTIAL', 'UNFAITHFUL'],
          'faithfulness_claims': ['FAITHFUL', 'PARTIAL', 'UNFAITHFUL'],
          'relevance': ['RELEVANT', 'PARTIAL', 'IRRELEVANT'],
          'differences': ['YES', 'PARTIAL', 'NO']}
SCORE = {0: 1.0, 1: 0.5, 2: 0.0}   # posición en LEVELS -> puntuación

JUDGE_SYSTEM = ('You evaluate the answers of a retrieval-augmented research assistant over arXiv papers. '
                'Be strict and do not use your own knowledge. First write your reasoning, then the verdict.')

JUDGE_PROMPTS = {
    'faithfulness': """Decide whether every statement in the ANSWER is supported by the CONTEXT.
- FAITHFUL: every statement (including the papers it mentions and what they do) is supported by the CONTEXT.
- PARTIAL: most statements are supported, but some are unsupported, exaggerated or attributed to the wrong paper.
- UNFAITHFUL: the main statements are not supported by the CONTEXT or contradict it.
If the ANSWER says that the documents do not contain the information, it is FAITHFUL only if the CONTEXT really lacks it.
A statement that is true but absent from the CONTEXT counts as unsupported.

<context>
{context}
</context>

<answer>
{answer}
</answer>""",
    'relevance': """Decide whether the ANSWER addresses what the QUESTION asks, regardless of whether it is correct.
- RELEVANT: it directly addresses the question (e.g. it points to papers on the requested topic and says what they do).
- PARTIAL: it addresses only part of the question or is mostly off-target.
- IRRELEVANT: it does not address the question, or it says it does not know.

<question>
{question}
</question>

<answer>
{answer}
</answer>""",
    'differences': """The user described their own research line. Decide whether the ANSWER identifies concrete differences
between the user's research line and the papers it mentions (for example in the problem, the method, the data or the setting),
and whether those differences are consistent with the CONTEXT.
- YES: it states at least one concrete, correct difference for the papers it discusses.
- PARTIAL: it mentions differences only vaguely or for some papers, or some are not supported by the CONTEXT.
- NO: it does not discuss differences, or it says it does not know.

<question>
{question}
</question>

<context>
{context}
</context>

<answer>
{answer}
</answer>""",
}


def judge_schema(criterion):
    """Esquema JSON para la salida estructurada de Ollama (format=): razonamiento antes del veredicto."""
    props = {'reasoning': {'type': 'string'}, 'verdict': {'type': 'string', 'enum': LEVELS[criterion]}}
    if criterion == 'faithfulness':
        props = {'reasoning': props['reasoning'], 'unsupported_claims': {'type': 'array', 'items': {'type': 'string'}},
                 'verdict': props['verdict']}
    return {'type': 'object', 'properties': props, 'required': list(props)}


def judge_messages(criterion, question, context, answer):
    user = JUDGE_PROMPTS[criterion].format(question=question, context=context, answer=answer)
    user += ('\n\nReply with a JSON object with the keys ' + ', '.join(f'"{k}"' for k in judge_schema(criterion)['properties'])
             + f' (in this order). "verdict" must be one of: {", ".join(LEVELS[criterion])}.')
    return [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': user}]


def parse_judge(text, criterion):
    """Respuesta del juez -> {'verdict', 'score' (1 / 0,5 / 0), 'reasoning'}, o None si no es válida."""
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    m = re.search(r'\{.*\}', text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        v = str(d['verdict']).strip().upper()
    except (ValueError, KeyError, TypeError):
        return None
    if v not in LEVELS[criterion]:
        return None
    return {'verdict': v, 'score': SCORE[LEVELS[criterion].index(v)], 'reasoning': str(d.get('reasoning', '')),
            **({'unsupported_claims': d.get('unsupported_claims', [])} if criterion == 'faithfulness' else {})}


def judge_summary(judgements, criterion):
    """judgements: list de parse_judge (None = inválido). Reparto de veredictos y puntuación media (0-1)."""
    ok = [j for j in judgements if j]
    out = {'juicios': len(judgements), 'inválidos': len(judgements) - len(ok),
           'puntuación media (0-1)': float(np.mean([j['score'] for j in ok])) if ok else float('nan')}
    for level in LEVELS[criterion]:
        out[f'% {level}'] = pct([j['verdict'] == level for j in ok])
    return out


# --------------------------------------------------------------------------------------------------
# Fidelidad por afirmaciones (tipo FActScore): separar la respuesta y verificar cada afirmación
# --------------------------------------------------------------------------------------------------
CLAIMS_SCHEMA = {'type': 'object', 'properties': {'claims': {'type': 'array', 'items': {'type': 'string'}}},
                 'required': ['claims']}
SUPPORT_SCHEMA = {'type': 'object', 'properties': {'reasoning': {'type': 'string'}, 'supported': {'type': 'boolean'}},
                  'required': ['reasoning', 'supported']}


def claims_messages(question, answer):
    user = ('Split the ANSWER into atomic factual claims about papers. Write each claim in English, self-contained, '
            'and keep the paper identifier it refers to (e.g. doc_2504.03160). Do not add, correct or merge '
            'information. Skip statements that are only about the user and not about any paper.\n\n'
            f'<request>\n{question}\n</request>\n\n<answer>\n{answer}\n</answer>\n\n'
            'Reply with a JSON object with the key "claims" (list of strings).')
    return [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': user}]


def support_messages(question, context, claim):
    user = ('Decide whether the CLAIM is supported by the CONTEXT. A statement that is true but absent from the '
            'CONTEXT is not supported, and neither is one attributed to the wrong paper. What the claim says about '
            "the user's own work counts as supported if it matches the REQUEST.\n\n"
            f'<context>\n{context}\n</context>\n\n<request>\n{question}\n</request>\n\n'
            f'<claim>\n{claim}\n</claim>\n\n'
            'Reply with a JSON object with the keys "reasoning" and "supported" (true or false), in this order.')
    return [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': user}]


def _json_object(text):
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    m = re.search(r'\{.*\}', text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


def parse_claims(text):
    """Lista de afirmaciones (puede ser vacía) o None si la salida no es válida."""
    claims = (_json_object(text) or {}).get('claims')
    if not isinstance(claims, list):
        return None
    return [str(c).strip() for c in claims if str(c).strip()]


def parse_support(text):
    value = (_json_object(text) or {}).get('supported')
    return value if isinstance(value, bool) else None


def claims_judgement(claims, supported):
    """score = fracción respaldada; veredicto en los niveles de 'faithfulness' para comparar con las personas."""
    score = float(np.mean(supported))
    verdict = 'FAITHFUL' if score == 1 else 'PARTIAL' if score >= 0.5 else 'UNFAITHFUL'
    return {'verdict': verdict, 'score': score, 'reasoning': f'{sum(supported)}/{len(claims)} afirmaciones respaldadas',
            'unsupported_claims': [c for c, ok in zip(claims, supported) if not ok]}


# --------------------------------------------------------------------------------------------------
# Verificación manual del juez: revisión a ciegas y kappa de Cohen
# --------------------------------------------------------------------------------------------------
REVIEW_COLUMNS = ['qid', 'consulta', 'respuesta', 'contexto', 'humano_faithfulness', 'humano_relevance', 'notas']
_ALIASES = {'F': 'FAITHFUL', 'R': 'RELEVANT', 'P': 'PARTIAL', 'U': 'UNFAITHFUL', 'I': 'IRRELEVANT',
            'FIEL': 'FAITHFUL', 'PARCIAL': 'PARTIAL', 'NO FIEL': 'UNFAITHFUL', 'RELEVANTE': 'RELEVANT',
            'IRRELEVANTE': 'IRRELEVANT'}


def second_review_path(path):
    return path[:-len('.csv')] + '_anotador2.csv'


def _write_review(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS, delimiter=';')
        w.writeheader()
        w.writerows(rows)


def _ensure_second_review(path):
    """Copia en blanco de la muestra para el segundo anotador (no ve las valoraciones del primero)."""
    other = second_review_path(path)
    if not os.path.exists(other):
        _write_review([{**row, 'humano_faithfulness': '', 'humano_relevance': '', 'notas': ''}
                       for row in load_review_rows(path)], other)


def export_review(responses, path, n=25, seed=SEED):
    """Muestra aleatoria de n respuestas para valorarlas a mano SIN ver el veredicto del juez. Escribe un CSV
    (separador ';', se abre con Excel o Numbers) con las columnas humano_* vacías, que se rellenan con los mismos
    niveles que el juez (FAITHFUL/PARTIAL/UNFAITHFUL y RELEVANT/PARTIAL/IRRELEVANT, o sus iniciales F/P/U, R/P/I).
    Si el fichero ya existe no se sobrescribe. Crea además la hoja del segundo anotador. Devuelve los qid."""
    if os.path.exists(path):
        _ensure_second_review(path)
        return [row['qid'] for row in load_review_rows(path)]
    sample = sorted(random.Random(seed).sample(list(responses), min(n, len(responses))), key=lambda r: r['qid'])
    _write_review([{'qid': r['qid'], 'consulta': r['query'], 'respuesta': r['answer'], 'contexto': r['context'],
                    'humano_faithfulness': '', 'humano_relevance': '', 'notas': ''} for r in sample], path)
    _ensure_second_review(path)
    return [r['qid'] for r in sample]


def load_review_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=';'))


def load_review(path):
    """CSV de revisión -> {criterio: {qid: veredicto}} con las filas rellenas."""
    out = {'faithfulness': {}, 'relevance': {}}
    for row in load_review_rows(path):
        for crit in out:
            v = (row.get(f'humano_{crit}') or '').strip().upper()
            v = _ALIASES.get(v, v)
            if v in LEVELS[crit]:
                out[crit][row['qid']] = v
    return out


def cohen_kappa(a, b, labels):
    """Kappa de Cohen entre dos listas de etiquetas: acuerdo corregido por el que se esperaría por azar."""
    a, b = list(a), list(b)
    if not a:
        return float('nan')
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / len(a)) * (b.count(l) / len(b)) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def review_agreement(judgements, human):
    """judgements: {criterio: {qid: parse_judge}}; human: load_review(). Una fila por criterio con el acuerdo
    exacto, el acuerdo en la decisión binaria (nivel superior frente al resto) y el kappa de Cohen."""
    rows = []
    if 'faithfulness' in human:          # las personas valoran una vez la fidelidad y se compara con los dos jueces
        human = {**human, 'faithfulness_claims': human['faithfulness']}
    for crit, hum in human.items():
        if crit not in judgements:
            continue
        qids = [q for q in hum if judgements.get(crit, {}).get(q)]
        j = [judgements[crit][q]['verdict'] for q in qids]
        h = [hum[q] for q in qids]
        top = LEVELS[crit][0]
        rows.append({'criterio': crit, 'casos': len(qids), 'coinciden': int(sum(x == y for x, y in zip(j, h))),
                     'coinciden (bueno/no)': int(sum((x == top) == (y == top) for x, y in zip(j, h))),
                     'kappa de Cohen': cohen_kappa(j, h, LEVELS[crit])})
    return rows


def annotator_agreement(a, b):
    """Acuerdo y kappa entre dos revisiones manuales (salidas de load_review)."""
    rows = []
    for crit in a:
        qids = [q for q in a[crit] if q in b.get(crit, {})]
        x, y = [a[crit][q] for q in qids], [b[crit][q] for q in qids]
        rows.append({'criterio': crit, 'casos': len(qids), 'coinciden': int(sum(i == j for i, j in zip(x, y))),
                     'kappa de Cohen': cohen_kappa(x, y, LEVELS[crit])})
    return rows


# --------------------------------------------------------------------------------------------------
# Análisis de errores: ¿falla la recuperación o la generación?
# --------------------------------------------------------------------------------------------------
def is_good(r, judgements):
    """Buena = no se abstiene y el juez la considera FAITHFUL y RELEVANT."""
    f = judgements.get('faithfulness', {}).get(r['qid'])
    rel = judgements.get('relevance', {}).get(r['qid'])
    return bool(f and rel) and not is_abstention(r['answer']) and f['verdict'] == 'FAITHFUL' and rel['verdict'] == 'RELEVANT'


def error_analysis(responses, judgements):
    """Clasifica cada respuesta a una pregunta con respuesta:
      correcta                  el artículo relevante estaba en el contexto y la respuesta es buena
      fallo de generación       estaba en el contexto, pero la respuesta es mala o se abstiene
      fallo de recuperación     no estaba en el contexto y la respuesta es mala o se abstiene
      buena con otros artículos no estaba, pero la respuesta es buena con otros artículos del contexto (las métricas de
                                recuperación, con un único relevante por consulta, cuentan estos casos como fallos)
    """
    rows = []
    for r in responses:
        in_ctx = any(d in r['retrieved_docs'] for d in r['relevant_ids'])
        good = is_good(r, judgements)
        cat = ('correcta' if good else 'fallo de generación') if in_ctx else \
              ('buena con otros artículos' if good else 'fallo de recuperación')
        f = judgements.get('faithfulness', {}).get(r['qid']) or {}
        rel = judgements.get('relevance', {}).get(r['qid']) or {}
        rows.append({'qid': r['qid'], 'categoría': cat, 'relevante en contexto': in_ctx,
                     'posición del relevante': next((i for i, d in enumerate(r['retrieved_docs'], 1)
                                                     if d in r['relevant_ids']), None),
                     'cita el relevante': any(d in extract_citations(r['answer']) for d in r['relevant_ids']),
                     'abstención': is_abstention(r['answer']), 'fidelidad': f.get('verdict'),
                     'relevancia': rel.get('verdict'), 'motivo (fidelidad)': f.get('reasoning'),
                     'consulta': r['query'], 'respuesta': r['answer']})
    return rows
