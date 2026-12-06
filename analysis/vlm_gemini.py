"""Score the round-3 held-out crops with a Gemini model on Vertex AI as a label validator (issue #63, an API leg).

The open-weight legs read ``p_incorrect`` off the next-token distribution (``vlm_baseline.yes_no_score``). Gemini on
Vertex gives no usable first-token log-probabilities for this, so this leg's score is **elicited**: the prompt is
``vlm_baseline.build_prompt`` unchanged (image first, one user turn, as every other leg), followed by one fixed
sentence, ``JSON_SENTENCE``, asking for ``{"answer": "yes" | "no", "confidence": 0-100}``, the confidence being the
model's confidence that its answer is right. ``RESPONSE_SCHEMA`` enforces that shape (``response_mime_type`` JSON,
temperature 0.0). The score is

    ``p_incorrect = confidence / 100`` when the answer is ``no``, else ``1 - confidence / 100``.

**Thinking** (``--thinking-level``, default ``low``) is the model's own reasoning before it answers. It is not
matched to the open-weight legs, which answer with any thinking switch turned off (``vlm_baseline.chat_kwargs``),
so a difference between this leg and those is not a difference of model alone.

It is **self-reported**: every row carries ``score_source = "self_reported"`` and the meta file says so. The
log-probability columns of the shared score layout (``LOGPROB_COLUMNS``) are left empty. A reply that is empty, not
JSON, or outside the schema (answer not yes/no, confidence not a number in 0-100) is written as an **unscored** row:
``p_incorrect`` empty and ``unscored_reason`` saying why (with the finish reason when it was not ``STOP``), never a
0.5. ``vlm_scoreboard.load_leg`` drops those rows and the coverage table counts them.

**Arms.** ``--fewshot 0`` (default) or ``--fewshot 8``, with ``vlm_baseline``'s in-context machinery: the same
seeded order of the round-3 ``train`` rows (``fewshot_pools``, ``FEWSHOT_SEED``), the same rule (the first four per
class not on the query's panorama, interleaved), and the same example turns (the unchanged question, answered
``Yes``/``No``). Only the query turn carries ``JSON_SENTENCE``. With a cities list, an example from a deployment not
on the list is skipped like a panorama clash, so the eight examples equal the open-weight arm's whenever all of those
are on the list; the meta file records whether they did (``fewshot_matches_open_weight_arm``).

**Public deployments only.** ``--cities-file`` (required; a JSON list, a saved ``/v3/api/cities`` response, or one
city id per line) limits both the scored crops and the few-shot examples to those deployments; nothing else is sent.
The meta file records the list's sha256 (over the sorted ids, one per line) and its size, never the names of the
deployments left out. The leg is then "partial" on the scoreboard (``vlm_scoreboard.API_LEGS`` gives it a default
coverage note; a ``notes.json`` entry overrides it). The scoreboard's ``build`` does not restrict the other legs to
this leg's crops: its AUCs sit beside theirs on different crops, and a same-crop comparison is not produced.

**Cost.** After each label type one JSON line goes to ``--usage-log`` (outside any git checkout, or ``none``): model,
leg, type, calls, input / output / thinking / cached tokens from the SDK's usage metadata, wall time, and an estimate
from ``PRICES_USD_PER_MTOK`` (null for a model without a price there).

Subcommand ``score`` writes ``<out-dir>/<leg>/<Type>.csv`` (columns ``SCORE_COLUMNS``) and ``<Type>.meta.json``, where
``<leg>`` is ``vlm_baseline.leg_name(--name or --model, --variant, --fewshot)``; point ``--out-dir`` at
``<scores-dir>/scores`` and the scoreboard picks the leg up. Resumable: rows already in the CSV (scored or unscored)
are skipped; a request that still fails after ``--retries`` (429, 5xx, timeouts) writes nothing, so the next run
retries it. A run refuses to append to a leg whose metas were written under different settings (``binding``): the
leg-wide settings (``LEG_BINDING_KEYS``: model, thinking level, cities list, ...) are checked against every scored
type of the leg, and each type's exact query text (``query_text_sha256``) against that type's meta.
No ``timing.csv`` is written: API latency is not a GPU cost and would be misread by the scoreboard's GPU-hour columns.

The client is the ``google-genai`` SDK on Vertex AI with Application Default Credentials (``gcloud auth
application-default login``), project from ``GOOGLE_CLOUD_PROJECT``, location from ``GOOGLE_CLOUD_LOCATION``
(default ``global``, where the newest model ids are served). The SDK is imported only when a request is about to be
sent, so ``--help`` and the tests never need it. Per-crop outputs carry ``label_uid``s: keep them outside the repo.

**The arms of #47** (2026-12), all opt-in, all bound per leg so a leg never mixes them:

* ``--definitions-file`` replaces ``vlm_baseline.DEFINITIONS`` by a JSON ``{type: definition}`` (the centre sentence
  and the question stay); bound by ``definitions_sha256`` (None when absent, so earlier legs resume unchanged).
* ``--context-root`` adds the 4x wide crop of #14 (``<root>/<Type>/context/index.csv``, ``context_crops.py``) as a
  second image after the tight crop, and ``CONTEXT_SENTENCE`` before the question; bound by ``context_sentence``.
* ``--fewshot-seed`` draws the in-context examples from another seeded order of the same pools (default
  ``vlm_baseline.FEWSHOT_SEED``). Before any request of a few-shot leg, the examples of EVERY listed held-out crop
  are resolved (panorama-clash replacements included) and every file is checked. Subcommand ``examples`` lists
  those files without calling a model, to fetch exactly them.
* ``--sample-per-type N`` scores a seeded, class-stratified sample of N crops per type first (``wave_sample``,
  ``SAMPLE_SEED``); a later run without it resumes into the remainder. Subcommand ``sample`` writes the lists.

**Run control** (#47 plan): ``--stop-after`` (an ISO time with offset) is checked before every attempt, retries
included; ``--max-cost-usd`` stops a leg before a chunk whose estimated cost would pass it, counting the leg's earlier
ledger rows of the same ``--experiment``; the request timeout is ``--timeout-s`` (300). The ledger gets one row per
chunk (``run_id``, ``status``, timeouts counted), so a hard kill loses at most one chunk, and each request carries
the Vertex labels ``experiment`` and ``leg`` so billing can separate the spend. ``--raw-dir`` keeps one JSONL line per
request: the raw reply, usage, and the sha256 of every image sent. Exit status: 0 done, ``EXIT_UNSCORED_LEFT`` (2)
when crops are still unscored after retries (``vlm_gemini_launch.py`` relaunches), ``EXIT_COST_CAP`` (3),
``EXIT_STOP_TIME`` (4).

Usage (a 50-crop pilot: ``--limit 10`` is five crops per class per type)::

    D=~/Data/sidewalk-validator-ai-retrain-2026-10/round3; O=~/Data/sidewalk-validator-ai-vlm-scoreboard-2026-10/scores
    export GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> GOOGLE_CLOUD_LOCATION=global
    python analysis/vlm_gemini.py score --model gemini-3.8-flash --thinking-level low --data-root $D \\
        --out-dir $O --cities-file ~/Data/public_cities.txt --usage-log ~/Data/vlm-gemini-usage.jsonl --limit 10
    python analysis/vlm_gemini.py score ... --fewshot 8      # the in-context arm (leg gemini-3.8-flash-fewshot8)

Example (the score from a reply)::

    >>> s = score_response({"text": '{"answer": "no", "confidence": 80}', "finish_reason": "STOP"})
    >>> round(s["p_incorrect"], 2), s["unscored_reason"]
    (0.8, '')
    >>> score_response({"text": "", "finish_reason": "SAFETY"})["unscored_reason"]
    'empty answer (finish_reason SAFETY)'
"""
import argparse
import concurrent.futures
import datetime
import functools
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import threading
import time
import uuid

import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
from analysis import vlm_baseline as vb  # noqa: E402
from analysis import vlm_vllm as vv  # noqa: E402
from analysis.ai_disagree_relabel import inside_git_checkout  # noqa: E402

BACKEND = "vertex-gemini-genai"
JSON_SENTENCE = ('Reply with JSON only: {"answer": "yes" or "no", "confidence": an integer from 0 to 100 for how '
                 'confident you are that your answer is right}.')
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]},
                   "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["answer", "confidence"],
    "propertyOrdering": ["answer", "confidence"],   # answer first: the confidence is about that answer
}
TEMPERATURE = 0.0
THINKING_LEVELS = ("minimal", "low", "medium", "high")
DEFAULT_THINKING_LEVEL = "low"   # the first leg's level; Vertex refused "minimal" for gemini-3.8-flash
DEFAULT_LOCATION = "global"
DEFAULT_TIMEOUT_S = 300   # #47 plan: long enough for a slow frontier reply, short enough that a dropped one is retried
RETRY_CODES = (408, 429, 500, 502, 503, 504)
EXIT_UNSCORED_LEFT, EXIT_COST_CAP, EXIT_STOP_TIME = 2, 3, 4
DEFAULT_EXPERIMENT = "vlm-gemini"
SAMPLE_SEED = 20261206
"""The wave-1 sample's seed (#47, pre-registered)."""
CONTEXT_SENTENCE = ("Two images of the same place follow: the first is a close-up crop around the labelled point, "
                    "the second a wider crop of the same view, centred on the same point, showing its surroundings.")
"""The two-scale arm's sentence (#47, pre-registered), sent before the definition."""
SCORE_SOURCE = "self_reported"
SCORE_RULE = "p_incorrect = confidence/100 if answer == 'no' else 1 - confidence/100"
LOGPROB_COLUMNS = ("p_yes", "p_no", "answer_mass", "log_odds_incorrect", "top_token")
SCORE_COLUMNS = ["label_uid", "model", "variant", "p_yes", "p_no", "answer_mass", "log_odds_incorrect", "p_incorrect",
                 "p_correct", "top_token", "prompt_tokens", "latency_s", "batch_size", "gpu", "score_source", "answer",
                 "confidence", "unscored_reason", "finish_reason", "output_tokens", "thinking_tokens"]
"""The transformers path's columns (logprob ones empty, ``gpu`` empty), then this leg's own."""

PRICES_AS_OF = "2026-12-06"
PRICES_USD_PER_MTOK = {
    # USD per 1M tokens, Vertex AI, standard tier, global endpoint (the one this path calls); thinking tokens are billed
    # as output ("Text output (response and reasoning)"). Read on 2026-12-06 from
    # https://cloud.google.com/vertex-ai/generative-ai/pricing (the page's HTML, sha256 cfe3f19d...).
    # Flash is introductory through 2026-12-31 ($1.50/$7.50 from 2027-01-01). Argon's row from 2026-12-01 on was not
    # read; its entry keeps the 2026-11-08 introductory value, which has ended (no #47 leg uses Argon).
    # Implicit-cache discounts are not priced (cached tokens are logged), so a few-shot estimate is an upper bound.
    # The page also says a Gemini 4 completion over 32K tokens is billed even when the request times out.
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-4-neon": {"input": 3.00, "output": 15.00},
    "gemini-4-argon": {"input": 2.00, "output": 10.00},
}


# --------------------------------------------------------------------------------------------------------------------
# Pure logic -- unit-tested without the SDK
# --------------------------------------------------------------------------------------------------------------------

def prompt_text(label_type, variant="definition", definitions=None):
    """The question of one type: ``vlm_baseline.build_prompt`` unchanged, or with its definition replaced by
    ``definitions[label_type]`` (the centre sentence and the question stay).

    >>> prompt_text("Obstacle", definitions={"Obstacle": "D."})
    'D. The labelled point is at the centre of the image. Is this a correct obstacle label? Answer yes or no.'
    """
    if definitions is None:
        return vb.build_prompt(label_type, variant)
    if variant != "definition":
        raise ValueError("a definitions file replaces the definition; it needs --variant definition")
    question = vb.build_prompt(label_type, "no-definition")
    return " ".join([str(definitions[label_type]).strip(), question])


def query_text(label_type, variant="definition", definitions=None, context_sentence=None):
    """The query turn's text: ``prompt_text`` (``vlm_baseline.build_prompt`` unchanged by default), a space,
    ``JSON_SENTENCE``; with ``context_sentence``, that sentence and a space first."""
    text = prompt_text(label_type, variant, definitions) + " " + JSON_SENTENCE
    return (context_sentence + " " + text) if context_sentence else text


def load_definitions(path, label_types):
    """``(definitions, sha256)`` from a JSON object ``{label type: definition}``; exits unless every type in
    ``label_types`` has a non-empty string. The sha256 is over the canonical JSON (sorted keys, UTF-8)."""
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()):
        raise SystemExit(f"{path}: must be a JSON object of label type -> definition string")
    unknown = sorted(set(d) - set(vb.LABEL_TYPES))
    missing = [t for t in label_types if not d.get(t, "").strip()]
    if unknown or missing:
        raise SystemExit(f"{path}: unknown types {unknown}, missing or empty {missing}")
    return d, definitions_sha256(d)


def definitions_sha256(d):
    """sha256 of the canonical JSON of a definitions dict (the binding value).

    >>> len(definitions_sha256({"CurbRamp": "x"}))
    64
    """
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def wave_sample(df, n, seed=SAMPLE_SEED):
    """A seeded, class-stratified sample of ``n`` rows of one type (all rows when there are no more than ``n``).

    Classes get ``n`` in proportion to their counts (largest remainder, ties to ``evaluate.CLASSES`` order); within
    a class the rows are sorted by ``label_uid`` and permuted with ``seed``, and the first ones are taken, so the
    sample depends only on the rows and the seed. Returned sorted by ``label_uid``.

    >>> d = pd.DataFrame({"label_uid": [f"c:{i}" for i in range(10)], "label_class": ["correct"] * 7 + ["incorrect"] * 3})
    >>> wave_sample(d, 4).label_class.value_counts().to_dict(), len(wave_sample(d, 20))
    ({'correct': 3, 'incorrect': 1}, 10)
    """
    if len(df) <= n:
        return df.sort_values("label_uid").reset_index(drop=True)
    counts = {c: int((df.label_class == c).sum()) for c in vb.evaluate.CLASSES}
    exact = {c: n * k / len(df) for c, k in counts.items()}
    alloc = {c: int(math.floor(v)) for c, v in exact.items()}
    for c in sorted(exact, key=lambda c: -(exact[c] - alloc[c]))[:n - sum(alloc.values())]:
        alloc[c] += 1
    rng = np.random.default_rng(seed)
    parts = []
    for c in vb.evaluate.CLASSES:
        g = df[df.label_class == c].sort_values("label_uid").reset_index(drop=True)
        parts.append(g.iloc[rng.permutation(len(g))[:alloc[c]]])
    return pd.concat(parts).sort_values("label_uid").reset_index(drop=True)


def uid_sha256(uids):
    """sha256 of sorted ``label_uid`` values joined by newlines: pins a crop list without publishing it.

    >>> uid_sha256(["b:1", "a:2"]) == uid_sha256(["a:2", "b:1"])
    True
    """
    return hashlib.sha256("\n".join(sorted(map(str, uids))).encode()).hexdigest()


def parse_stop_after(text):
    """An ISO 8601 time WITH a UTC offset (``2026-12-07T05:00-08:00``), as an aware datetime; a naive time exits.

    >>> parse_stop_after("2026-12-07T05:00-08:00").isoformat()
    '2026-12-07T05:00:00-08:00'
    """
    try:
        t = datetime.datetime.fromisoformat(text)
    except ValueError:
        raise SystemExit(f"--stop-after: not an ISO time: {text!r}") from None
    if t.tzinfo is None:
        raise SystemExit(f"--stop-after needs a UTC offset (e.g. 2026-12-07T05:00-08:00), got {text!r}")
    return t


def vertex_label(value):
    """A Vertex request label value: lower case, ``[a-z0-9_-]``, at most 63 characters.

    >>> vertex_label("gemini-3.8-flash-fewshot4")
    'gemini-3_8-flash-fewshot4'
    """
    return re.sub(r"[^a-z0-9_-]", "_", str(value).lower())[:63]


def parse_elicited(text):
    """``(answer, confidence)`` from the model's JSON reply; ``ValueError`` with a short reason when unusable.

    >>> parse_elicited('{"answer": "Yes", "confidence": 90}')
    ('yes', 90.0)
    >>> parse_elicited('{"answer": "yes", "confidence": 101}')
    Traceback (most recent call last):
    ...
    ValueError: confidence outside 0-100
    """
    if text is None or not str(text).strip():
        raise ValueError("empty answer")
    try:
        d = json.loads(str(text))
    except json.JSONDecodeError:
        raise ValueError("not JSON") from None
    if not isinstance(d, dict):
        raise ValueError("not a JSON object")
    a = d.get("answer")
    if not isinstance(a, str) or a.strip().lower() not in ("yes", "no"):
        raise ValueError("answer not yes/no")
    c = d.get("confidence")
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        raise ValueError("confidence not a number")
    try:
        finite = math.isfinite(c)   # an integer of hundreds of digits overflows a float
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("confidence not a number")
    if not 0 <= c <= 100:
        raise ValueError("confidence outside 0-100")
    return a.strip().lower(), float(c)


def elicited_p_incorrect(answer, confidence):
    """``p_incorrect`` from a yes/no answer and its 0-100 confidence (``SCORE_RULE``).

    >>> elicited_p_incorrect("no", 80), elicited_p_incorrect("yes", 80), elicited_p_incorrect("yes", 50)
    (0.8, 0.19999999999999996, 0.5)
    """
    c = confidence / 100.0
    return c if answer == "no" else 1.0 - c


def score_response(resp):
    """The score columns from one response dict (``{"text", "finish_reason", "usage", "model_version"}``, the shape
    ``VertexGemini`` returns). The logprob columns stay empty; an unusable reply gets ``unscored_reason``."""
    usage = resp.get("usage") or {}
    finish = resp.get("finish_reason") or ""
    out = {c: None for c in LOGPROB_COLUMNS}
    out.update(gpu="", score_source=SCORE_SOURCE, finish_reason=finish, prompt_tokens=usage.get("prompt"),
               output_tokens=usage.get("output"), thinking_tokens=usage.get("thinking"))
    try:
        answer, conf = parse_elicited(resp.get("text"))
    except ValueError as e:
        reason = str(e) + (f" (finish_reason {finish})" if finish and finish != "STOP" else "")
        out.update(answer="", confidence=None, p_incorrect=None, p_correct=None, unscored_reason=reason)
        return out
    p = elicited_p_incorrect(answer, conf)
    out.update(answer=answer, confidence=conf, p_incorrect=p, p_correct=1.0 - p, unscored_reason="")
    return out


def build_request(model, label_type, image, variant="definition", examples=(), thinking_level=None, definitions=None,
                  context_image=None, context_sentence=None, labels=None):
    """The request for one crop, as plain data: in-context ``examples`` (``[(image_path, "Yes"|"No"), ...]``) as
    user/model turn pairs with the question (``prompt_text``), then the query turn: the image first (and the wide
    ``context_image`` second, when given), then ``query_text``. ``labels`` are Vertex request labels.

    >>> r = build_request("m", "Obstacle", "q.webp", examples=[("e.webp", "No")])
    >>> [c["role"] for c in r["contents"]], r["contents"][-1]["parts"][0], r["config"]["temperature"]
    (['user', 'model', 'user'], {'image': 'q.webp'}, 0.0)
    >>> [list(p) for p in build_request("m", "Obstacle", "q", context_image="w", context_sentence="S.")["contents"][0]["parts"]]
    [['image'], ['image'], ['text']]
    """
    if bool(context_image) != bool(context_sentence):
        raise ValueError("context_image and context_sentence go together")
    q = prompt_text(label_type, variant, definitions)
    contents = []
    for ex_image, answer in examples:
        contents.append({"role": "user", "parts": [{"image": ex_image}, {"text": q}]})
        contents.append({"role": "model", "parts": [{"text": answer}]})
    parts = [{"image": image}] + ([{"image": context_image}] if context_image else [])
    parts.append({"text": query_text(label_type, variant, definitions, context_sentence)})
    contents.append({"role": "user", "parts": parts})
    config = {"temperature": TEMPERATURE, "response_mime_type": "application/json",
              "response_schema": RESPONSE_SCHEMA, "thinking_level": thinking_level}
    if labels:
        config["labels"] = dict(labels)
    return {"model": model, "contents": contents, "config": config}


def request_images(request):
    """The image paths of a request, in the order they are sent."""
    return [p["image"] for c in request["contents"] for p in c["parts"] if "image" in p]


def status_code(exc):
    """The HTTP status of an SDK or HTTP error (``code`` on google-genai's ``APIError``), or None."""
    for attr in ("code", "status_code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


def is_retryable(exc):
    """429 / 5xx / 408, a connection or timeout error, or a transport error of the HTTP stack; never a 4xx.

    >>> class E(Exception):
    ...     def __init__(self, code): self.code = code
    >>> is_retryable(E(429)), is_retryable(E(503)), is_retryable(E(400)), is_retryable(TimeoutError())
    (True, True, False, True)
    """
    code = status_code(exc)
    if code is not None:
        return code in RETRY_CODES
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return type(exc).__module__.split(".")[0] in ("httpx", "httpcore", "requests", "urllib3")


def is_timeout(exc):
    """A client-side or gateway timeout (counted in the ledger: the server may still bill such a request).

    >>> is_timeout(TimeoutError()), is_timeout(ValueError())
    (True, False)
    """
    if status_code(exc) in (408, 504):
        return True
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def backoff_s(attempt, base=2.0, cap=60.0, rng=random):
    """Seconds before retry ``attempt`` (0-based): exponential, capped, with jitter in [0.5, 1) of the step."""
    return min(cap, base * 2 ** attempt) * (0.5 + 0.5 * rng.random())


CITY_ID = re.compile(r"[a-z0-9][a-z0-9-]*")
"""A Project Sidewalk deployment id as the API spells it (``seattle-wa``); anything else in a cities file is a typo."""


def load_cities_file(path):
    """``(sorted city ids, sha256)`` from a JSON list of ids, a saved ``/v3/api/cities`` response (its public ones),
    or one id per line (``#`` starts a comment, whole-line or trailing). A UTF-8 byte-order mark is ignored (Windows
    PowerShell 5.1 writes one). Anything else exits: JSON of another shape, or an id not matching ``CITY_ID``. The
    sha256 is over the sorted ids joined by newlines, so it does not depend on the file's format."""
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        d = text
    if isinstance(d, list):
        if not all(isinstance(x, str) for x in d):
            raise SystemExit(f"{path}: a JSON cities list must hold strings only")
        ids = {x.strip() for x in d if x.strip()}
    elif isinstance(d, dict):
        cities = d.get("cities")
        if not isinstance(cities, list) or not all(isinstance(c, dict) and "city_id" in c for c in cities):
            raise SystemExit(f"{path}: JSON must be a list of ids or a /v3/api/cities response "
                             f"({{\"cities\": [{{\"city_id\": ..., \"visibility\": ...}}, ...]}})")
        ids = {str(c["city_id"]).strip() for c in cities if c.get("visibility") == "public"}
    elif isinstance(d, str):
        ids = {ln.split("#", 1)[0].strip() for ln in text.splitlines()} - {""}
    else:
        raise SystemExit(f"{path}: JSON must be a list of ids or a /v3/api/cities response")
    bad = sorted(x for x in ids if not CITY_ID.fullmatch(x))
    if bad:
        raise SystemExit(f"{path}: {len(bad)} entries are not deployment ids (lower-case letters, digits, hyphens), "
                         f"e.g. {bad[0]!r}")
    if not ids:
        raise SystemExit(f"{path}: no city ids")
    ids = sorted(ids)
    return ids, hashlib.sha256("\n".join(ids).encode()).hexdigest()


def rewrite_prefix(paths, old, new):
    """Replace the leading directory ``old`` with ``new`` in each path (whole components only); others unchanged.
    For a ``split.csv`` whose ``crop_path`` holds absolute paths of another machine.

    >>> rewrite_prefix(["/g/run/x.webp", "/g/runs/y.webp", "/h/z.webp"], "/g/run", "D:/data")
    ['D:/data/x.webp', '/g/runs/y.webp', '/h/z.webp']
    """
    if not old:
        return list(paths)
    old, new = old.rstrip("/\\"), str(new).rstrip("/\\")
    out = []
    for p in map(str, paths):
        # On Windows, joining the data root with a drive-less absolute crop_path keeps the root's drive ("D:/g/...")
        q = os.path.splitdrive(p)[1] if not os.path.splitdrive(old)[0] else p
        hit = q == old or (q.startswith(old) and q[len(old)] in "/\\")
        out.append(new + q[len(old):] if hit else p)
    return out


def with_city(df):
    """``df`` with a ``city`` column, from ``label_uid`` (``city:label_id``) when ``split.csv`` has none."""
    return df if "city" in df else df.assign(city=df.label_uid.astype(str).str.split(":").str[0])


def listed_pools(train, cities):
    """``vlm_baseline.fewshot_pools`` over EVERY train row (the open-weight arm's seeded order), then rows of
    deployments not in ``cities`` dropped in place, so the examples are the open-weight arm's whenever those are all
    listed, and otherwise the next listed ones in the same order."""
    return {c: p[p.city.isin(cities)].reset_index(drop=True) for c, p in vb.fewshot_pools(train).items()}


def check_cities_match(cities, held_by_type):
    """Exit when no listed id matches a held-out crop (a typo'd or mis-cased list would otherwise score nothing and
    still write metas); print how many listed ids match none (a count only: no deployment is named)."""
    seen = set()
    for h in held_by_type.values():
        seen |= set(h.city.dropna().astype(str))
    n_unmatched = sum(c not in seen for c in cities)
    if n_unmatched == len(cities):
        raise SystemExit(f"none of the {len(cities)} ids in --cities-file matches a held-out crop of "
                         f"{', '.join(held_by_type)}; check the file")
    if n_unmatched:
        print(f"note: {n_unmatched} of {len(cities)} ids in --cities-file match no held-out crop of these types",
              flush=True)


def estimate_cost_usd(model, input_tokens, output_tokens, thinking_tokens, prices=PRICES_USD_PER_MTOK):
    """USD estimate (thinking billed as output), or None for a model without a price.

    >>> round(estimate_cost_usd("gemini-3.8-flash", 1_000_000, 100_000, 100_000), 4), estimate_cost_usd("x", 1, 1, 1)
    (1.5, None)
    """
    p = prices.get(model)
    if not p or p.get("input") is None or p.get("output") is None:
        return None
    return (input_tokens * p["input"] + (output_tokens + thinking_tokens) * p["output"]) / 1e6


def usage_record(model, leg, label_type, results, wall_s, **extra):
    """One ``--usage-log`` line from per-crop results (scored, unscored and failed); ``extra`` fields are added
    (``run_id``, ``experiment``, ``chunk``, ``status``). ``n_timeouts`` counts attempts that timed out."""
    ok = [r for r in results if "error" not in r]
    tok = {k: int(sum(r.get(f"_{k}") or 0 for r in ok)) for k in ("prompt", "output", "thinking", "cached", "total")}
    return {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "model": model,
            "model_versions": sorted({r["_model_version"] for r in ok if r.get("_model_version")}), "leg": leg,
            "label_type": label_type, "n_calls": len(ok),
            "n_attempts": int(sum(r.get("_attempts", 1) for r in results)),
            "n_scored": sum(not r["unscored_reason"] for r in ok),
            "n_unscored": sum(bool(r["unscored_reason"]) for r in ok),
            "n_failed": len(results) - len(ok), "n_timeouts": int(sum(r.get("_timeouts") or 0 for r in results)),
            "n_stopped": sum(bool(r.get("stopped")) for r in results), "input_tokens": tok["prompt"], "output_tokens": tok["output"],
            "thinking_tokens": tok["thinking"], "cached_tokens": tok["cached"], "total_tokens": tok["total"],
            "wall_s": round(float(wall_s), 2),
            "est_cost_usd": estimate_cost_usd(model, tok["prompt"], tok["output"], tok["thinking"]),
            "prices_usd_per_mtok": PRICES_USD_PER_MTOK.get(model), "prices_as_of": PRICES_AS_OF, **extra}


def ledger_spent_usd(path, experiment, leg):
    """``(sum, last)`` of ``est_cost_usd`` over the ledger rows of one ``experiment`` and ``leg`` (the last row's
    cost estimates the next chunk's). Rows written before ``experiment`` was recorded count as ``DEFAULT_EXPERIMENT``.

    >>> ledger_spent_usd("/nonexistent/ledger.jsonl", "x", "y")
    (0.0, 0.0)
    """
    total = last = 0.0
    if not path or path == "none" or not os.path.exists(path):
        return total, last
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("experiment", DEFAULT_EXPERIMENT) == experiment and r.get("leg") == leg:
                last = float(r.get("est_cost_usd") or 0.0)
                total += last
    return total, last


# --------------------------------------------------------------------------------------------------------------------
# The Vertex client -- the only code that needs google-genai; ``post`` is injectable so the tests never load it
# --------------------------------------------------------------------------------------------------------------------

def image_mime(path):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/webp")


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


_example_bytes = functools.lru_cache(maxsize=64)(_read_bytes)
"""Example crops repeat in every 8-shot request; query crops are read once each."""


def to_sdk_contents(contents, types, read=_read_bytes):
    """``build_request`` contents as google-genai ``Content`` objects (image bytes inline)."""
    def part(p):
        if "image" in p:
            data = read(p["image"])
            return types.Part.from_bytes(data=data, mime_type=image_mime(p["image"]))
        return types.Part.from_text(text=p["text"])
    return [types.Content(role=c["role"], parts=[part(p) for p in c["parts"]]) for c in contents]


def to_sdk_config(config, types):
    """``build_request`` config as a ``GenerateContentConfig`` (thinking level only when set)."""
    kw = dict(temperature=config["temperature"], response_mime_type=config["response_mime_type"],
              response_schema=config["response_schema"])
    if config.get("labels"):
        kw["labels"] = dict(config["labels"])
    if config.get("thinking_level"):
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=config["thinking_level"].upper())
    return types.GenerateContentConfig(**kw)


def from_sdk_response(resp):
    """A google-genai response as ``{"text", "finish_reason", "usage", "model_version"}``. The text joins the first
    candidate's non-thought parts; a blocked prompt (no candidate) reads ``BLOCKED_<reason>`` or ``NO_CANDIDATES``."""
    cands = getattr(resp, "candidates", None) or []
    if cands:
        fr = getattr(cands[0], "finish_reason", None)
        finish = (getattr(fr, "name", None) or str(fr)) if fr is not None else ""
        parts = getattr(getattr(cands[0], "content", None), "parts", None) or []
        text = "".join(getattr(p, "text", None) or "" for p in parts if not getattr(p, "thought", False)) or None
    else:
        br = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
        finish = f"BLOCKED_{getattr(br, 'name', None) or br}" if br is not None else "NO_CANDIDATES"
        text = None
    um = getattr(resp, "usage_metadata", None)
    usage = {"prompt": getattr(um, "prompt_token_count", None) or 0,
             "output": getattr(um, "candidates_token_count", None) or 0,
             "thinking": getattr(um, "thoughts_token_count", None) or 0,
             "cached": getattr(um, "cached_content_token_count", None) or 0,
             "total": getattr(um, "total_token_count", None) or 0}
    return {"text": text, "finish_reason": finish, "usage": usage,
            "model_version": getattr(resp, "model_version", None)}


class VertexGemini:
    """The real ``post``: a ``build_request`` dict in, ``from_sdk_response`` out, via google-genai on Vertex AI.
    The SDK's own retries are off (``attempts=1``) so ``Scorer`` is the only retry layer."""

    def __init__(self, timeout_s=DEFAULT_TIMEOUT_S):
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise SystemExit("the Gemini leg needs google-genai (pip install google-genai)") from e
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise SystemExit("set GOOGLE_CLOUD_PROJECT (and GOOGLE_GENAI_USE_VERTEXAI=true; ADC via "
                             "`gcloud auth application-default login`)")
        self.location = os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION
        self.sdk_version = getattr(genai, "__version__", None)
        self.types = types
        self.client = genai.Client(vertexai=True, project=project, location=self.location,
                                   http_options=types.HttpOptions(timeout=int(timeout_s * 1000),
                                                                  retry_options=types.HttpRetryOptions(attempts=1)))

    def __call__(self, request):
        contents = request["contents"]
        last = len(contents) - 1   # the query image is read fresh; example images repeat and are cached
        sdk_contents = []
        for i, c in enumerate(contents):
            sdk_contents += to_sdk_contents([c], self.types, _read_bytes if i == last else _example_bytes)
        resp = self.client.models.generate_content(model=request["model"], contents=sdk_contents,
                                                   config=to_sdk_config(request["config"], self.types))
        return from_sdk_response(resp)


class StopTimeReached(Exception):
    """``--stop-after`` passed before an attempt: nothing more is sent."""


class Scorer:
    """Sends one request with retries on retryable errors (``is_retryable``), exponential backoff with jitter. With
    ``stop_after`` (an aware datetime), no attempt starts at or after it, retries included."""

    def __init__(self, post, retries=6, sleep=time.sleep, stop_after=None, now=None):
        self.post, self.retries, self.sleep, self.stop_after = post, retries, sleep, stop_after
        self.now = now or (lambda: datetime.datetime.now(datetime.timezone.utc))

    def past_stop(self):
        return self.stop_after is not None and self.now() >= self.stop_after

    def call(self, request):
        """``(response, attempts, timeouts)``; re-raises a non-retryable error at once and a retryable one after
        ``retries`` (with ``attempts`` and ``timeouts`` set on it); ``StopTimeReached`` past the stop time."""
        timeouts = 0
        for attempt in range(self.retries + 1):
            if self.past_stop():
                e = StopTimeReached(f"stop time {self.stop_after.isoformat()} reached")
                e.attempts, e.timeouts = attempt, timeouts
                raise e
            try:
                return self.post(request), attempt + 1, timeouts
            except Exception as e:   # noqa: BLE001 -- classified below
                timeouts += is_timeout(e)
                if not is_retryable(e) or attempt == self.retries:
                    try:
                        e.attempts, e.timeouts = attempt + 1, timeouts
                    except AttributeError:
                        pass
                    raise
                wait = backoff_s(attempt)
                print(f"  retry {attempt + 1} in {wait:.1f}s after {type(e).__name__} {status_code(e) or ''}: "
                      f"{str(e)[:200]}", flush=True)
                self.sleep(wait)

    def score(self, request):
        """One crop's result: the score columns plus private ``_``-prefixed fields (usage, attempts, timeouts, the
        raw reply), or ``{"error", "retryable", "stopped", ...}``."""
        t0 = time.perf_counter()
        try:
            resp, attempts, timeouts = self.call(request)
        except Exception as e:   # noqa: BLE001 -- reported by the caller, which decides whether to stop
            stopped = isinstance(e, StopTimeReached)
            return {"error": f"{type(e).__name__}: {str(e)[:300]}", "retryable": stopped or is_retryable(e),
                    "stopped": stopped, "_attempts": getattr(e, "attempts", 1), "_timeouts": getattr(e, "timeouts", 0)}
        out = score_response(resp)
        usage = resp.get("usage") or {}
        out.update(latency_s=time.perf_counter() - t0, _attempts=attempts, _timeouts=timeouts,
                   _model_version=resp.get("model_version"), _text=resp.get("text"),
                   **{f"_{k}": usage.get(k) for k in ("prompt", "output", "thinking", "cached", "total")})
        return out


# --------------------------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------------------------

LEG_BINDING_KEYS = ("backend", "model", "variant", "fewshot", "fewshot_seed", "json_sentence", "response_schema",
                    "temperature", "thinking_level", "cities_sha256", "definitions_sha256", "context_sentence")
"""``definitions_sha256`` and ``context_sentence`` (#47) are None when unused, which equals their absence from an
older meta, so the legs scored before them resume unchanged."""
"""The settings every label type of one leg must share; a type's binding adds ``query_text_sha256``."""
LEGACY_UNBOUND_KEYS = ("fewshot_seed", "query_text_sha256")
"""Binding keys added after the first legs were scored: a meta written before them lacks them, and a resume skips
the comparison of those keys (with a printed note) instead of refusing a leg it cannot check."""


def fewshot_seed(args):
    """The few-shot pools' seed: ``--fewshot-seed`` or ``vlm_baseline.FEWSHOT_SEED`` (read at call time)."""
    return vb.FEWSHOT_SEED if getattr(args, "fewshot_seed", None) is None else args.fewshot_seed


def leg_binding(args, cities_sha256, definitions_digest=None):
    """The leg-wide part of the binding (``LEG_BINDING_KEYS``) for this run's arguments."""
    return {"backend": BACKEND, "model": args.model, "variant": args.variant, "fewshot": args.fewshot,
            "fewshot_seed": fewshot_seed(args), "json_sentence": JSON_SENTENCE, "response_schema": RESPONSE_SCHEMA,
            "temperature": TEMPERATURE, "thinking_level": args.thinking_level, "cities_sha256": cities_sha256,
            "definitions_sha256": definitions_digest,
            "context_sentence": CONTEXT_SENTENCE if getattr(args, "context_root", None) else None}


def type_binding(leg_bind, label_type, variant, definitions=None):
    """One type's binding: the leg-wide one plus the sha256 of the exact query text sent for that type.

    >>> b = type_binding({"model": "m"}, "CurbRamp", "definition")
    >>> sorted(b), len(b["query_text_sha256"])
    (['model', 'query_text_sha256'], 64)
    """
    text = query_text(label_type, variant, definitions, leg_bind.get("context_sentence"))
    return {**leg_bind, "query_text_sha256": hashlib.sha256(text.encode()).hexdigest()}


def binding_diff(old, new, keys=None):
    """``(differing keys, keys skipped)`` between a meta's binding and this run's, over ``keys`` (default: all).
    A ``LEGACY_UNBOUND_KEYS`` key absent from ``old`` is skipped (a meta written before that key was bound).

    >>> binding_diff({"model": "a"}, {"model": "a", "fewshot_seed": 1})
    ([], ['fewshot_seed'])
    >>> binding_diff({"model": "a", "fewshot_seed": 1}, {"model": "b", "fewshot_seed": 2})
    (['fewshot_seed', 'model'], [])
    """
    keys = sorted(set(old) | set(new)) if keys is None else sorted(keys)
    skipped = [k for k in keys if k in LEGACY_UNBOUND_KEYS and k not in old]
    diff = [k for k in keys if k not in skipped and old.get(k) != new.get(k)]
    return diff, skipped


def _note_skipped(meta_path, skipped):
    if skipped:
        print(f"note: {meta_path} predates the binding of {', '.join(skipped)}; those settings are not checked "
              f"for its rows", flush=True)


def check_owned(path, meta_path, binding):
    """Refuse a score CSV or meta another backend wrote, or a type whose meta was written under other settings.
    Returns the binding keys that could not be checked (absent from an old meta)."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        header = list(pd.read_csv(path, nrows=0).columns)
        if header != SCORE_COLUMNS:
            raise SystemExit(f"{path} was not written by vlm_gemini (columns {header}); "
                             f"use another --out-dir or --name")
    if os.path.exists(meta_path):
        meta = vb._read_meta(meta_path)
        if meta.get("backend") != BACKEND:
            raise SystemExit(f"{meta_path} was not written by vlm_gemini; use another --out-dir or --name")
        old = meta.get("binding")
        # A meta with no scored row beside it binds nothing: a run that failed on its first request (a setting the
        # API refused, say) must not block the retry with corrected settings.
        if old is not None and vv.done_uids(path):
            diff, skipped = binding_diff(old, binding)
            if diff:
                raise SystemExit(f"{meta_path}: this leg was scored with other settings ({', '.join(diff)}); "
                                 f"use another --out-dir or --name")
            _note_skipped(meta_path, skipped)
            return skipped
    return []


def check_leg(leg_dir, leg_bind):
    """Refuse a run whose leg-wide settings differ from those of ANY label type already scored in ``leg_dir`` (not
    only the types this run scores), so one leg never mixes models, thinking levels or cities lists across types.
    A meta with no scored row beside it binds nothing (as in ``check_owned``)."""
    for name in sorted(os.listdir(leg_dir)) if os.path.isdir(leg_dir) else []:
        if not name.endswith(".meta.json"):
            continue
        meta_path = os.path.join(leg_dir, name)
        csv_path = meta_path[:-len(".meta.json")] + ".csv"
        if not vv.done_uids(csv_path):
            continue
        meta = vb._read_meta(meta_path)
        if meta.get("backend") != BACKEND:
            raise SystemExit(f"{meta_path} was not written by vlm_gemini; use another --out-dir or --name")
        diff, skipped = binding_diff(meta.get("binding") or {}, leg_bind, LEG_BINDING_KEYS)
        if diff:
            raise SystemExit(f"{meta_path}: this leg was scored with other settings ({', '.join(diff)}); "
                             f"use another --out-dir or --name")
        _note_skipped(meta_path, skipped)


def check_rows_listed(path, held, cities):
    """Refuse a score CSV holding rows that are not held-out crops of the listed deployments (a list shrunk after
    rows were written, with the meta that would have caught it deleted). Gives a count only, no ids."""
    done = vv.done_uids(path)
    extra = done - set(held.label_uid[held.city.isin(cities)])
    if extra:
        raise SystemExit(f"{path}: {len(extra)} of its {len(done)} rows are not held-out crops of the deployments "
                         f"in --cities-file; use another --out-dir or --name")


def append_rows(path, rows):
    """Append rows in ``SCORE_COLUMNS`` order, writing the header only for a new (or empty) file."""
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    pd.DataFrame(rows, columns=SCORE_COLUMNS).to_csv(path, mode="a", header=new_file, index=False)


def summarize_scores(path):
    """Aggregates of one score CSV for the meta file (no ``label_uid``)."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    # An all-empty text column reads back as float64; cast before filling (pandas 3 refuses "" in float64).
    text = {c: df[c].astype("string").fillna("") for c in ("unscored_reason", "finish_reason", "answer")}
    reasons = text["unscored_reason"].str.strip()
    conf = pd.to_numeric(df.confidence, errors="coerce").dropna()
    lat = pd.to_numeric(df.latency_s, errors="coerce").dropna()
    return {"n_rows": int(len(df)), "n_scored": int((reasons == "").sum()), "n_unscored": int((reasons != "").sum()),
            "unscored_reasons": {str(k): int(v) for k, v in reasons[reasons != ""].value_counts().items()},
            "finish_reasons": {str(k): int(v) for k, v in text["finish_reason"].value_counts().items()},
            "answers": {str(k): int(v) for k, v in text["answer"].value_counts().items()},
            "confidence_top_values": {str(int(k)) if float(k).is_integer() else str(k): int(v)
                                      for k, v in conf.value_counts().head(8).items()},
            "s_per_crop": float(lat.median()) if len(lat) else None}


def append_usage(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------------------------------------------------

def _rewrite(args):
    return lambda paths: rewrite_prefix(list(paths), args.crop_root_from, args.crop_root_to)


def validate_args(args):
    """Exit on arguments that would otherwise fail late, after requests were sent or files written."""
    if args.fewshot < 0 or args.fewshot % 2:
        raise SystemExit("--fewshot must be 0 or a positive even number (half per class)")
    for flag, v, low in (("--concurrency", args.concurrency, 1), ("--retries", args.retries, 0),
                         ("--chunk", args.chunk, 0), ("--limit", args.limit, 0),
                         ("--sample-per-type", args.sample_per_type, 0), ("--timeout-s", args.timeout_s, 1)):
        if v < low:
            raise SystemExit(f"{flag} must be at least {low}")
    types = args.label_types.split(",")
    bad = [t for t in types if t not in vb.LABEL_TYPES]
    if bad or len(set(types)) != len(types):
        raise SystemExit(f"--label-types: comma-separated, no spaces or repeats, from {','.join(vb.LABEL_TYPES)} "
                         f"(got {args.label_types!r})")
    if bool(args.crop_root_from) != bool(args.crop_root_to):
        raise SystemExit("--crop-root-from and --crop-root-to go together")
    if args.limit and args.sample_per_type:
        raise SystemExit("--limit and --sample-per-type are two ways to pick a subset; give one")
    if args.context_root and args.fewshot:
        raise SystemExit("--context-root with --fewshot is not a designed arm (examples would lack the wide crop)")
    if args.definitions_file and args.variant != "definition":
        raise SystemExit("--definitions-file replaces the definition; it needs --variant definition")
    if args.max_cost_usd is not None and (args.max_cost_usd <= 0 or args.usage_log == "none"):
        raise SystemExit("--max-cost-usd must be positive and needs a --usage-log (it counts the leg's ledger rows)")
    if args.stop_after:
        parse_stop_after(args.stop_after)
    if args.fewshot_seed is not None and not args.fewshot:
        raise SystemExit("--fewshot-seed needs --fewshot")


def load_context_index(context_root, label_type):
    """``{label_uid: (wide crop path, wide_clipped)}`` from ``<context_root>/<Type>/context/index.csv``
    (``context_crops.INDEX_COLUMNS``; ``wide_path`` relative to the ``context`` directory)."""
    cdir = os.path.join(context_root, label_type, "context")
    idx_path = os.path.join(cdir, "index.csv")
    if not os.path.exists(idx_path):
        raise SystemExit(f"{label_type}: no context index at {idx_path}")
    idx = pd.read_csv(idx_path, keep_default_na=False)
    clipped = idx.wide_clipped.astype(str).str.lower().isin(["true", "1"])
    return {u: (os.path.join(cdir, w), bool(c)) for u, w, c in zip(idx.label_uid, idx.wide_path, clipped)}


def resolve_examples(rows, pools, n):
    """The in-context examples of every row (``{label_uid: DataFrame}``): the shared set, or the clash-replaced one
    for a row whose panorama is among the shared examples (``vlm_baseline.fewshot_examples``)."""
    base = vb.fewshot_examples(pools, None, n)
    base_panos = set(base.pano_id)
    out = {}
    for r in rows.itertuples():
        out[r.label_uid] = base if r.pano_id not in base_panos else vb.fewshot_examples(pools, r.pano_id, n)
    return base, out


def type_examples(args, label_type, listed, cities, rewrite):
    """``(train rows, pools, base examples, {label_uid: examples})`` of a few-shot leg for one type, resolved for
    EVERY listed held-out row (not only the rows of this run) so the file check covers the whole leg."""
    train = with_city(vb.load_split_rows(args.data_root, label_type, ("train",)))
    train["image"] = rewrite(train.image)
    pools = {c: p[p.city.isin(cities)].reset_index(drop=True)
             for c, p in vb.fewshot_pools(train, seed=fewshot_seed(args)).items()}
    base, by_uid = resolve_examples(listed, pools, args.fewshot)
    return train, pools, base, by_uid


def _image_sha256(path, _cache={}, _lock=threading.Lock()):
    with _lock:
        if path in _cache:
            return _cache[path]
    h = vb.sha256_of(path)
    with _lock:
        _cache[path] = h
    return h


class RawLog:
    """``--raw-dir``: one JSONL line per request (``<raw-dir>/<leg>/<Type>.jsonl``) with the raw reply or error,
    usage, attempts, timeouts and the sha256 of every image sent, in order. Thread-safe appends."""

    def __init__(self, raw_dir, leg, label_type, run_id):
        self.path = None
        if raw_dir:
            os.makedirs(os.path.join(raw_dir, leg), exist_ok=True)
            self.path = os.path.join(raw_dir, leg, f"{label_type}.jsonl")
        self.leg, self.label_type, self.run_id = leg, label_type, run_id
        self.lock = threading.Lock()

    def write(self, label_uid, request, result):
        if not self.path:
            return
        rec = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "run_id": self.run_id, "leg": self.leg, "label_type": self.label_type, "label_uid": label_uid,
               "image_sha256": [_image_sha256(p) for p in request_images(request)],
               "attempts": result.get("_attempts"), "timeouts": result.get("_timeouts")}
        if "error" in result:
            rec.update(error=result["error"], stopped=bool(result.get("stopped")))
        else:
            rec.update(text=result.get("_text"), finish_reason=result.get("finish_reason"),
                       model_version=result.get("_model_version"), latency_s=result.get("latency_s"),
                       usage={k: result.get(f"_{k}") for k in ("prompt", "output", "thinking", "cached", "total")})
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self.lock, open(self.path, "a", encoding="utf-8", newline="") as f:
            f.write(line)


class Ledger:
    """The per-chunk ledger: ``chunk(results)`` writes one row for the results not yet logged, ``spent()`` is the
    leg's estimated spend (earlier ledger rows of the same experiment and leg, plus this run's)."""

    def __init__(self, path, model, leg, experiment, run_id, prior=(0.0, 0.0)):
        self.path, self.model, self.leg, self.experiment, self.run_id = path, model, leg, experiment, run_id
        (self.prior, self.last_chunk_usd), self.run_usd, self.n_rows = prior, 0.0, 0

    def write(self, label_type, results, wall_s, status, chunk):
        if not results:
            return None
        rec = usage_record(self.model, self.leg, label_type, results, wall_s, run_id=self.run_id,
                           experiment=self.experiment, chunk=chunk, status=status)
        cost = rec["est_cost_usd"] or 0.0
        self.run_usd += cost
        self.last_chunk_usd = cost
        self.n_rows += 1
        if self.path and self.path != "none":
            append_usage(self.path, rec)
        return rec

    def spent(self):
        return self.prior + self.run_usd

    def would_pass(self, cap):
        """True when the next chunk, estimated at the last chunk's cost, would take the spend past ``cap``."""
        return cap is not None and self.spent() + self.last_chunk_usd > cap


def run_score(args, post=None):
    """Score one leg; returns the exit status (0, ``EXIT_UNSCORED_LEFT``, ``EXIT_COST_CAP``, ``EXIT_STOP_TIME``)."""
    validate_args(args)
    for what, p in (("--out-dir", args.out_dir), ("--usage-log", None if args.usage_log == "none" else args.usage_log),
                    ("--raw-dir", args.raw_dir)):
        if p is not None and inside_git_checkout(p):
            raise SystemExit(f"refusing {what} inside a git checkout (per-crop data and costs stay outside): {p}")
    if args.usage_log != "none" and os.path.isdir(args.usage_log):
        raise SystemExit(f"--usage-log is a directory: {args.usage_log}")
    if args.usage_log != "none":
        # Open the ledger before anything is sent, so a bad path fails now and not after a type's requests are billed
        os.makedirs(os.path.dirname(os.path.abspath(args.usage_log)), exist_ok=True)
        open(args.usage_log, "a", encoding="utf-8").close()
    stop_after = parse_stop_after(args.stop_after) if args.stop_after else None
    cities, digest = load_cities_file(args.cities_file)
    types = args.label_types.split(",")
    definitions, defs_digest = (load_definitions(args.definitions_file, types) if args.definitions_file
                                else (None, None))
    held_by_type = {t: with_city(vv.load_heldout(args.data_root, t)) for t in types}
    check_cities_match(cities, held_by_type)
    leg = vb.leg_name(args.name or args.model, args.variant, args.fewshot)
    leg_dir = os.path.join(args.out_dir, leg)
    leg_bind = leg_binding(args, digest, defs_digest)
    rewrite = _rewrite(args)
    # Everything that can refuse is checked before the leg directory is made or a request is sent.
    prepared = {}
    for t in types:
        held = held_by_type[t]
        listed = held[held.city.isin(cities)].copy()
        listed["image"] = rewrite(listed.image)
        if args.sample_per_type:
            df = wave_sample(listed, args.sample_per_type)
        else:
            df = vv.limit_rows(listed, args.limit).copy()
        ex = type_examples(args, t, listed, cities, rewrite) if args.fewshot else None
        ctx = load_context_index(args.context_root, t) if args.context_root else None
        needed = list(listed.image) if (ex or ctx) else list(df.image)
        if ex:
            needed += sorted({p for e in ex[3].values() for p in e.image})
        if ctx:
            lacking = [u for u in listed.label_uid if u not in ctx]
            if lacking:
                raise SystemExit(f"{t}: {len(lacking)} listed held-out crops have no wide crop in the context index")
            needed += [ctx[u][0] for u in listed.label_uid]
        missing = [p for p in needed if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{t}: {len(missing)} crop files missing, e.g. {missing[0]} "
                             f"(see --crop-root-from / --crop-root-to, --context-root)")
        prepared[t] = (held, listed, df, ex, ctx)
    os.makedirs(leg_dir, exist_ok=True)
    check_leg(leg_dir, leg_bind)
    unchecked_by_type = {}
    for t in types:      # every type's files are checked before the first request of any type
        path = os.path.join(leg_dir, f"{t}.csv")
        unchecked_by_type[t] = check_owned(path, path.replace(".csv", ".meta.json"),
                                           type_binding(leg_bind, t, args.variant, definitions))
        check_rows_listed(path, held_by_type[t], cities)
    run_id = uuid.uuid4().hex[:12]
    labels = {"experiment": vertex_label(args.experiment), "leg": vertex_label(leg)}
    ledger = Ledger(args.usage_log, args.model, leg, args.experiment, run_id,
                    ledger_spent_usd(args.usage_log, args.experiment, leg))
    scorer = None
    status, any_failed = 0, False
    for t in types:
        held, listed, df, ex, ctx = prepared[t]
        path = os.path.join(leg_dir, f"{t}.csv")
        meta_path = path.replace(".csv", ".meta.json")
        binding = type_binding(leg_bind, t, args.variant, definitions)
        unchecked = unchecked_by_type[t]
        done = vv.done_uids(path)
        todo = df[~df.label_uid.isin(done)]
        print(f"{leg} {t}: {len(todo)} to score, {len(df) - len(todo)} done ({len(listed)} of {len(held)} held-out "
              f"crops on the cities list), concurrency {args.concurrency}", flush=True)
        meta = vb._read_meta(meta_path)
        meta.update({"backend": BACKEND, "model": args.model, "leg": leg, "variant": args.variant, "label_type": t,
                     "prompt": prompt_text(t, args.variant, definitions), "json_sentence": JSON_SENTENCE,
                     "query_text": query_text(t, args.variant, definitions, leg_bind["context_sentence"]),
                     "response_schema": RESPONSE_SCHEMA,
                     "response_mime_type": "application/json", "temperature": TEMPERATURE,
                     "thinking_level": args.thinking_level, "score_source": SCORE_SOURCE, "score_rule": SCORE_RULE,
                     "logprob_columns_empty": list(LOGPROB_COLUMNS), "fewshot": args.fewshot,
                     "concurrency": args.concurrency, "batch_size": args.concurrency,
                     "cities_sha256": digest, "n_cities": len(cities), "n_crops_heldout": int(len(held)),
                     "n_crops_listed": int(len(listed)), "n_crops": int(len(df)), "limit": args.limit,
                     "crop_root_from": args.crop_root_from, "crop_root_to": args.crop_root_to, "binding": binding,
                     "prices_usd_per_mtok": PRICES_USD_PER_MTOK.get(args.model), "prices_as_of": PRICES_AS_OF})
        if definitions is not None:
            meta.update(definitions_file_sha256=defs_digest, definition=definitions[t])
        if ctx is not None:
            meta.update(context_sentence=CONTEXT_SENTENCE, n_wide_clipped_listed=int(sum(ctx[u][1]
                                                                                     for u in listed.label_uid)))
        if ex is not None:
            train, pools, base, by_uid = ex
            open_arm = vb.fewshot_examples(vb.fewshot_pools(train, seed=fewshot_seed(args)), None, args.fewshot)
            distinct = sorted({u for e in by_uid.values() for u in e.label_uid})
            meta.update(fewshot_seed=fewshot_seed(args), fewshot_examples=base.label_uid.tolist(),
                        fewshot_matches_open_weight_arm=base.label_uid.tolist() == open_arm.label_uid.tolist(),
                        fewshot_n_distinct_examples=len(distinct), fewshot_examples_all_sha256=uid_sha256(distinct),
                        fewshot_example_turns="the unchanged question, answered Yes/No (vlm_baseline.answer_word); "
                                              "JSON_SENTENCE on the query turn only")
        run = {"start": datetime.datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
               "experiment": args.experiment, "n_todo": int(len(todo)), "python": platform.python_version(),
               "host": platform.node(), "git_commit": vb._git(REPO_DIR, "rev-parse", "HEAD"),
               "timeout_s": args.timeout_s, "stop_after": args.stop_after, "max_cost_usd": args.max_cost_usd,
               "request_labels": labels}
        if args.sample_per_type:
            run.update(sample_per_type=args.sample_per_type, sample_seed=SAMPLE_SEED,
                       sample_sha256=uid_sha256(df.label_uid))
        if unchecked:
            run["binding_unchecked"] = unchecked   # keys an older meta lacked: not compared for its earlier rows
        meta.setdefault("runs", []).append(run)
        vb._write_meta(meta_path, meta)

        def make_request(r, ex=ex, ctx=ctx, t=t):
            examples = ([(e.image, vb.answer_word(e.label_class)) for e in ex[3][r.label_uid].itertuples()]
                        if ex else [])
            wide = ctx[r.label_uid][0] if ctx else None
            return build_request(args.model, t, r.image, args.variant, examples, args.thinking_level, definitions,
                                 context_image=wide, context_sentence=CONTEXT_SENTENCE if ctx else None,
                                 labels=labels)
        results, t0 = [], time.perf_counter()
        logged = [0]
        stop = None
        try:
            if len(todo):
                if ledger.would_pass(args.max_cost_usd):
                    stop = "cost"
                elif scorer is None:
                    post = post or VertexGemini(timeout_s=args.timeout_s)
                    scorer = Scorer(post, retries=args.retries, stop_after=stop_after)
                if scorer is not None and stop is None:
                    meta.update(location=getattr(post, "location", None),
                                sdk_version=getattr(post, "sdk_version", None))

                    def on_chunk(i, t=t):
                        new = results[logged[0]:]
                        logged[0] = len(results)
                        st = "stopped" if any(r.get("stopped") for r in new) else "ok"
                        ledger.write(t, new, time.perf_counter() - t0, st, i)
                        if st == "stopped":
                            return "time"
                        return "cost" if ledger.would_pass(args.max_cost_usd) else None
                    stop = score_frame(scorer, todo, args, t, leg, path, make_request, results,
                                       on_chunk=on_chunk, raw=RawLog(args.raw_dir, leg, t, run_id))
        finally:
            # Every completed request is billed, so its ledger line is written even when the run stops early (an
            # interrupt, a crash), including requests whose rows never reached the CSV.
            if len(results) > logged[0]:
                ledger.write(t, results[logged[0]:], time.perf_counter() - t0, "interrupted", -1)
        failed = [r for r in results if "error" in r and not r.get("stopped")]
        run.update(end=datetime.datetime.now().isoformat(timespec="seconds"), n_failed=len(failed),
                   n_written=sum("error" not in r for r in results),
                   n_stopped=sum(bool(r.get("stopped")) for r in results), stop=stop,
                   model_versions=sorted({r["_model_version"] for r in results if r.get("_model_version")}))
        if os.path.exists(path) and os.path.getsize(path) > 0:
            meta.update(summarize_scores(path))
        vb._write_meta(meta_path, meta)
        fatal = [r for r in failed if not r["retryable"]]
        if fatal:
            raise SystemExit(f"{t}: stopped on a non-retryable error ({fatal[0]['error']}); rows scored before it "
                             f"are written")
        if failed:
            any_failed = True
            print(f"  {t}: {len(failed)} requests still failing after {args.retries} retries (not written; the next "
                  f"run retries them), e.g. {failed[0]['error']}", flush=True)
        if stop == "time":
            print(f"{leg}: stop time {args.stop_after} reached; nothing more is sent", flush=True)
            return EXIT_STOP_TIME
        if stop == "cost":
            print(f"{leg}: estimated spend ${ledger.spent():.4f} plus the next chunk would pass --max-cost-usd "
                  f"{args.max_cost_usd}; stopped", flush=True)
            return EXIT_COST_CAP
    print(f"{leg}: estimated spend of this run ${ledger.run_usd:.4f}, leg total ${ledger.spent():.4f} "
          f"(experiment {args.experiment})", flush=True)
    if any_failed:
        return EXIT_UNSCORED_LEFT
    return status


def score_frame(scorer, todo, args, label_type, leg, path, make_request, results=None, on_chunk=None, raw=None):
    """Score ``todo`` with ``args.concurrency`` requests in flight, appending each chunk's written rows in input
    order. Every result (failed ones carry ``error``) is appended to ``results`` as soon as its request completes,
    so a caller still holds the completed ones when the run stops mid-chunk. After each chunk ``on_chunk(i)`` may
    return a stop reason (``"time"``, ``"cost"``), which ends the loop and is returned. Stops after the first chunk
    with a non-retryable error, once that chunk's good rows are on disk; on an interrupt, requests not yet started
    are cancelled. ``raw`` (``RawLog``) gets one line per request."""
    chunk = args.chunk or max(4 * args.concurrency, 16)
    rows = list(todo.itertuples())
    results = [] if results is None else results

    def one(item):
        r, req = item
        out = scorer.score(req)
        results.append(out)      # list.append is atomic; read only after the pool has shut down
        if raw is not None:
            raw.write(r.label_uid, req, out)
        return out
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
    stop = None
    try:
        for i, start in enumerate(range(0, len(rows), chunk)):
            part = rows[start:start + chunk]
            got = list(pool.map(one, [(r, make_request(r)) for r in part]))
            out = [{"label_uid": r.label_uid, "model": leg, "variant": args.variant, "batch_size": args.concurrency,
                    **{k: v for k, v in s.items() if not k.startswith("_")}}
                   for r, s in zip(part, got) if "error" not in s]
            if out:
                append_rows(path, out)
            print(f"  {label_type} {start + len(part)}/{len(rows)}  written {len(out)}  "
                  f"unscored {sum(bool(o['unscored_reason']) for o in out)}  "
                  f"failed {sum('error' in s for s in got)}", flush=True)
            if on_chunk is not None:
                stop = on_chunk(i)
            if stop or any("error" in s and not s["retryable"] for s in got):
                break
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return stop


def run_sample(args):
    """Subcommand ``sample``: the wave-1 crops per type (``wave_sample`` of the listed held-out crops) to
    ``<out>/<Type>.txt`` (one label_uid per line; outside any git checkout), and a summary without ids to stdout and
    ``--summary`` (counts per class and the sha256 of each list, for the pre-registration)."""
    if inside_git_checkout(args.out):
        raise SystemExit(f"refusing --out inside a git checkout: {args.out}")
    cities, digest = load_cities_file(args.cities_file)
    os.makedirs(args.out, exist_ok=True)
    summary = {"sample_seed": SAMPLE_SEED, "sample_per_type": args.sample_per_type, "cities_sha256": digest,
               "types": {}}
    for t in args.label_types.split(","):
        held = with_city(vv.load_heldout(args.data_root, t))
        listed = held[held.city.isin(cities)]
        s = wave_sample(listed, args.sample_per_type)
        with open(os.path.join(args.out, f"{t}.txt"), "w", encoding="utf-8", newline="") as f:
            f.write("".join(u + "\n" for u in s.label_uid))
        summary["types"][t] = {"n_listed": int(len(listed)), "n_sample": int(len(s)),
                               "n_sample_by_class": {c: int((s.label_class == c).sum()) for c in vb.evaluate.CLASSES},
                               "sample_sha256": uid_sha256(s.label_uid)}
    text = json.dumps(summary, indent=2) + "\n"
    print(text, end="")
    if args.summary:
        with open(args.summary, "w", encoding="utf-8", newline="") as f:
            f.write(text)


def run_examples(args):
    """Subcommand ``examples``: the train crops a few-shot leg will send, resolved for every listed held-out crop
    (clash replacements included), as ``<Type>/<crop_path>`` lines to ``--out`` (for a fetch of exactly these), and
    per type the count and the sha256 of the example ids to stdout."""
    cities, _ = load_cities_file(args.cities_file)
    lines, summary = set(), {}
    for t in args.label_types.split(","):
        held = with_city(vv.load_heldout(args.data_root, t))
        listed = held[held.city.isin(cities)]
        _, _, base, by_uid = type_examples(args, t, listed, cities, lambda p: list(p))
        ex = pd.concat(list(by_uid.values())).drop_duplicates("label_uid")
        lines |= {f"{t}/{p}" for p in ex.crop_path}
        summary[t] = {"n_examples": int(len(ex)), "examples_sha256": uid_sha256(ex.label_uid),
                      "shared_examples": base.label_uid.tolist()}
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        f.write("".join(x + "\n" for x in sorted(lines)))
    print(json.dumps({"fewshot": args.fewshot, "fewshot_seed": fewshot_seed(args), "types": summary}, indent=2))


def main(argv=None, post=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score the held-out crops of the listed deployments")
    s.add_argument("--model", required=True, help="Vertex model id, e.g. gemini-3.8-flash")
    s.add_argument("--name", default=None, help="leg name instead of the model id (directory <out-dir>/<leg>/)")
    s.add_argument("--data-root", required=True, help="round-3 run root with <Type>/split.csv and crops")
    s.add_argument("--out-dir", required=True, help="<scores-dir>/scores of the scoreboard; outside any git checkout")
    s.add_argument("--cities-file", required=True,
                   help="deployments whose crops may be sent: JSON list, saved /v3/api/cities response, "
                        "or one id per line")
    s.add_argument("--usage-log", required=True, help="JSONL cost ledger outside any git checkout, or 'none'")
    s.add_argument("--label-types", default=",".join(vb.LABEL_TYPES))
    s.add_argument("--variant", default="definition", choices=vb.VARIANTS)
    s.add_argument("--fewshot", type=int, default=0, help="in-context train examples per prompt (0, 4 or 8)")
    s.add_argument("--fewshot-seed", type=int, default=None,
                   help=f"seed of the example pools' order (default vlm_baseline.FEWSHOT_SEED {vb.FEWSHOT_SEED})")
    s.add_argument("--definitions-file", default=None, help="JSON {label type: definition} replacing the built-in ones")
    s.add_argument("--context-root", default=None,
                   help="root with <Type>/context/index.csv and wide/ (context_crops.py): send the wide crop too")
    s.add_argument("--thinking-level", default=DEFAULT_THINKING_LEVEL, choices=THINKING_LEVELS + ("default",),
                   help=f"Gemini thinking level (default {DEFAULT_THINKING_LEVEL}; gemini-3.8-flash on Vertex refused "
                        f"'minimal'); 'default' sends no thinking config (the model's own default)")
    s.add_argument("--concurrency", type=int, default=6)
    s.add_argument("--retries", type=int, default=6, help="retries per request on 429 / 5xx / timeouts")
    s.add_argument("--timeout-s", type=int, default=DEFAULT_TIMEOUT_S, help="request timeout in seconds")
    s.add_argument("--chunk", type=int, default=0, help="rows per CSV append (default max(4 x concurrency, 16))")
    s.add_argument("--limit", type=int, default=0, help="pilot: first limit//2 rows per class per type")
    s.add_argument("--sample-per-type", type=int, default=0,
                   help=f"score a seeded class-stratified sample of N crops per type (seed {SAMPLE_SEED}); a run "
                        f"without it resumes into the remainder")
    s.add_argument("--max-cost-usd", type=float, default=None,
                   help="stop the leg before its estimated spend (ledger rows of this experiment and leg) passes this")
    s.add_argument("--stop-after", default=None, help="ISO time with offset; no request attempt starts after it")
    s.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="ledger field and Vertex request label")
    s.add_argument("--raw-dir", default=None, help="one JSONL line per request (raw reply, usage, image sha256s)")
    s.add_argument("--crop-root-from", default=None, help="leading directory of crop paths in split.csv to replace")
    s.add_argument("--crop-root-to", default=None, help="its replacement on this machine")
    sm = sub.add_parser("sample", help="write the wave-1 sample (label_uid lists) and its summary")
    ex = sub.add_parser("examples", help="list the train crops a few-shot leg sends, for every listed held-out crop")
    for q in (sm, ex):
        q.add_argument("--data-root", required=True)
        q.add_argument("--cities-file", required=True)
        q.add_argument("--label-types", default=",".join(vb.LABEL_TYPES))
    sm.add_argument("--sample-per-type", type=int, required=True)
    sm.add_argument("--out", required=True, help="directory for <Type>.txt (outside any git checkout)")
    sm.add_argument("--summary", default=None, help="also write the summary JSON here")
    ex.add_argument("--fewshot", type=int, required=True)
    ex.add_argument("--fewshot-seed", type=int, default=None)
    ex.add_argument("--out", required=True, help="text file of <Type>/<crop_path> lines")
    args = p.parse_args(argv)
    if args.cmd == "sample":
        return run_sample(args)
    if args.cmd == "examples":
        return run_examples(args)
    if args.thinking_level == "default":
        args.thinking_level = None
    code = run_score(args, post=post)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
