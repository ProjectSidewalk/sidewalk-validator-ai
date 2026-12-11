"""sidewalk_api.py: every /v3/api/ call is tagged utm_source=team and names its script, without the tag ever
reaching a recorded URL (issue #142). No network: requests and urllib are stubbed."""
import doctest
import io
import json
import urllib.request

import requests

import data_generation as dg
import sidewalk_api
from analysis import fetch_all as fa
from analysis import retrain_report as rr

TEAM = {"utm_source": "team"}


class Response:
    def __init__(self, text="", payload=None):
        self.text, self._payload = text, payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def test_doctests():
    assert doctest.testmod(sidewalk_api).failed == 0


def test_user_agent_names_the_running_script(monkeypatch):
    monkeypatch.delenv(sidewalk_api.SCRIPT_ENV, raising=False)
    monkeypatch.setattr("sys.argv", ["/x/analysis/type_readiness.py", "--listing", "live"])
    assert sidewalk_api.headers() == {"User-Agent": "sidewalk-validator-ai type_readiness "
                                                    "(+https://github.com/ProjectSidewalk/sidewalk-validator-ai)"}
    # stdin (data_generation.slurm's pull), -c, a package's __main__.py under -m, a Jupyter kernel: no script name
    for argv0 in ("", "-", "-c", "/x/site-packages/pkg/__main__.py", "/x/ipykernel_launcher.py"):
        monkeypatch.setattr("sys.argv", [argv0])
        assert sidewalk_api.script_name() == "python", argv0
    monkeypatch.setattr("sys.argv", [])
    assert sidewalk_api.script_name() == "python"


def test_the_environment_names_a_script_without_one(monkeypatch):
    monkeypatch.setattr("sys.argv", ["-"])
    monkeypatch.setenv(sidewalk_api.SCRIPT_ENV, "data_generation.slurm")
    assert sidewalk_api.user_agent().startswith("sidewalk-validator-ai data_generation.slurm (+")
    monkeypatch.setattr("sys.argv", ["/x/fetch_all.py"])
    assert sidewalk_api.script_name() == "data_generation.slurm"  # the environment wins over the file name


def test_get_tags_through_requests_or_a_session(monkeypatch):
    asked = []
    monkeypatch.setattr(requests, "get", lambda url, **kw: asked.append((url, kw)))
    sidewalk_api.get("https://h/v3/api/streets?filetype=csv", timeout=5)

    class Session:
        def get(self, url, **kw):
            asked.append((url, kw))
    sidewalk_api.get("https://h/v3/api/cities", timeout=7, session=Session())
    assert [(u, kw["params"], kw["timeout"]) for u, kw in asked] == [
        ("https://h/v3/api/streets?filetype=csv", TEAM, 5), ("https://h/v3/api/cities", TEAM, 7)]
    assert all(kw["headers"]["User-Agent"].startswith("sidewalk-validator-ai ") for _, kw in asked)


def test_the_listing_is_fetched_tagged_and_recorded_untagged(tmp_path, monkeypatch):
    asked = []
    listing = {"cities": [{"city_id": "sea", "visibility": "public", "url": "https://sidewalk-sea.cs.washington.edu"}]}
    monkeypatch.setattr(requests, "get", lambda url, **kw: asked.append((url, kw)) or Response(payload=listing))
    _, source = dg.load_city_listing(str(tmp_path))
    assert [(u, kw["params"]) for u, kw in asked] == [(dg.CITIES_API, TEAM)]
    assert "utm_source" not in source["url"] and "utm_source" not in (tmp_path / dg.CITIES_CACHE_FILE).read_text()


def test_fetch_all_tags_by_default(tmp_path, monkeypatch):
    asked = []
    cities = {"cities": [{"city_id": "alpha", "visibility": "public", "url": "https://sidewalk-alpha.cs.washington.edu",
                          "bounds": {"north": 1, "south": 0, "east": 1, "west": 0}}]}

    def get(url, **kw):
        asked.append((url, kw))
        return Response(payload=cities) if url == fa.CITIES_API else Response(text="label_id,label_type\n1,Signal\n")
    monkeypatch.setattr(requests, "get", get)
    fa.main([str(tmp_path)])
    assert [u for u, _ in asked] == [fa.CITIES_API,
                                     "https://sidewalk-alpha.cs.washington.edu/v3/api/rawLabels?filetype=csv"]
    assert all(kw["params"] == TEAM and "User-Agent" in kw["headers"] for _, kw in asked)
    assert json.loads((tmp_path / "cities.json").read_text())["url"] == fa.CITIES_API  # recorded untagged


def test_retrain_report_tags_the_live_listing(monkeypatch):
    asked = []

    def urlopen(request, timeout=None):
        asked.append(request)
        return io.BytesIO(json.dumps({"cities": [{"city_id": "sea", "visibility": "public"}]}).encode())
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    public, source = rr.public_cities()
    assert public == {"sea"} and source == rr.CITIES_API
    assert asked[0].full_url == rr.CITIES_API + "?utm_source=team"
    assert asked[0].get_header("User-agent").startswith("sidewalk-validator-ai ")
