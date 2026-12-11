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


def user_agent(script=None):
    """``sidewalk-validator-ai <script> (+<repository url>)``. ``script`` defaults to the running script's name, so a
    listing fetched through ``data_generation`` by ``analysis/type_readiness.py`` is credited to type_readiness.

    >>> user_agent("fetch_all")
    'sidewalk-validator-ai fetch_all (+https://github.com/ProjectSidewalk/sidewalk-validator-ai)'
    """
    script = script or os.path.splitext(os.path.basename(sys.argv[0] if sys.argv else ""))[0] or "python"
    return f"sidewalk-validator-ai {script} (+{REPO_URL})"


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
