"""How this repository's scripts call Project Sidewalk's public ``/v3/api/`` (issue #142).

Every call carries ``utm_source=team``. The app's admin API Analytics page (SidewalkWebpage#5533) counts a call as the
team's own only when its URL does, and an untagged whole-city ``rawLabels`` pull would swamp the real outside numbers.
The tag is added when the request is made, never to a URL this repository records: ``CITIES_API`` is written into
``cities.json``, the deployment priors and the publish provenance, and a tagged URL copied out of a published file
would count someone else's calls as ours.

Every call also names the running script in its User-Agent, which the app stores with each call
(SidewalkWebpage#6108), so our own traffic can be split by tool. The defaults (``python-requests/x.y``,
``Python-urllib/3.x``, curl's) could be anyone's.
"""
import os
import sys

TEAM_PARAMS = {"utm_source": "team"}
REPO_URL = "https://github.com/ProjectSidewalk/sidewalk-validator-ai"
# Names the caller when the running script has none: a heredoc on stdin (``python - <<'PY'``, as data_generation.slurm
# pulls rawLabels), ``python -c``, a notebook.
SCRIPT_ENV = "SIDEWALK_API_SCRIPT"
# sys.argv[0] names that are not a script: stdin, -c, a package run with -m (its __main__.py), a Jupyter kernel.
_NOT_A_SCRIPT = {"", "-", "-c", "__main__", "ipykernel_launcher"}


def script_name():
    """The name the User-Agent gives the caller: ``$SIDEWALK_API_SCRIPT``, else the running script's file name without
    its extension, else ``python``. A listing fetched through ``data_generation`` by ``analysis/type_readiness.py`` is
    credited to type_readiness."""
    if os.environ.get(SCRIPT_ENV):
        return os.environ[SCRIPT_ENV]
    name = os.path.splitext(os.path.basename(sys.argv[0] if sys.argv else ""))[0]
    return "python" if name in _NOT_A_SCRIPT else name


def user_agent(script=None):
    """``sidewalk-validator-ai <script> (+<repository url>)``; ``script`` defaults to :func:`script_name`.

    >>> user_agent("fetch_all")
    'sidewalk-validator-ai fetch_all (+https://github.com/ProjectSidewalk/sidewalk-validator-ai)'
    """
    return f"sidewalk-validator-ai {script or script_name()} (+{REPO_URL})"


def headers():
    """The request headers of every call: the User-Agent of :func:`user_agent`."""
    return {"User-Agent": user_agent()}


def team_url(url):
    """``url`` with ``utm_source=team`` added to its query, for a client without ``params`` (urllib).

    >>> team_url("https://x/v3/api/cities"), team_url("https://x/v3/api/rawLabels?filetype=csv")
    ('https://x/v3/api/cities?utm_source=team', 'https://x/v3/api/rawLabels?filetype=csv&utm_source=team')
    """
    query = "&".join(f"{k}={v}" for k, v in TEAM_PARAMS.items())
    return f"{url}{'&' if '?' in url else '?'}{query}"


def get(url, timeout, session=None):
    """``GET url`` tagged and named, through ``session`` (a ``requests.Session``) or ``requests``. ``url`` may carry
    its own query; ``requests`` adds the tag to it."""
    if session is None:
        import requests as session
    return session.get(url, params=TEAM_PARAMS, headers=headers(), timeout=timeout)
