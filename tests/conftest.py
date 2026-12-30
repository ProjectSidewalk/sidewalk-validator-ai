"""Shared test setup."""
import atexit
import os
import shutil
import tempfile

import pytest

REQUIRE_MLCROISSANT_ENV = "REQUIRE_MLCROISSANT"
REQUIRE_REVIEW_SHEET_ENV = "REQUIRE_REVIEW_SHEET"

# mlcroissant creates its cache (default ~/.cache/croissant) when it is first imported, which staging does when the
# package is installed; point it at a temporary directory before any test can import it.
if "CROISSANT_CACHE" not in os.environ:
    _croissant_cache = tempfile.mkdtemp(prefix="croissant-cache-")
    os.environ["CROISSANT_CACHE"] = _croissant_cache
    atexit.register(shutil.rmtree, _croissant_cache, ignore_errors=True)


@pytest.fixture(autouse=True)
def no_experts_from_the_shell(monkeypatch):
    """data_generation.main() reads EXPERTS from the environment; a developer's own value must not reach the tests."""
    monkeypatch.delenv("EXPERTS", raising=False)


def require_mlcroissant():
    """Import and return ``mlcroissant`` for a test that needs it. Without the package the test is skipped, or fails
    when ``REQUIRE_MLCROISSANT=1`` (CI sets it, so the Croissant checks cannot skip there unnoticed).

    ``CROISSANT_CACHE`` already points at a temporary directory (set when this module loads).

    Example::

        def test_something(tmp_path):
            mlc = require_mlcroissant()
            mlc.Dataset(jsonld=path)
    """
    try:
        import mlcroissant
    except ImportError:
        if os.environ.get(REQUIRE_MLCROISSANT_ENV) == "1":
            pytest.fail(f"{REQUIRE_MLCROISSANT_ENV}=1 but mlcroissant is not installed")
        pytest.skip("mlcroissant not installed")
    return mlcroissant


def require_review_sheet():
    """Import and return ``sidewalk_panorama_tools.review_sheet`` (v1.5.0 on; this repo pins v1.0.0 for its geometry).
    Without it the test is skipped, or fails when ``REQUIRE_REVIEW_SHEET=1`` (CI's second pytest step sets it).

    Example::

        def test_something():
            rs = require_review_sheet()
            rs.bind_sha("rater=r")
    """
    try:
        from sidewalk_panorama_tools import review_sheet
    except ImportError as e:
        if os.environ.get(REQUIRE_REVIEW_SHEET_ENV) == "1":
            pytest.fail(f"{REQUIRE_REVIEW_SHEET_ENV}=1 but sidewalk-panorama-tools has no review_sheet (needs >= 1.5.0): {e}")
        pytest.skip("needs sidewalk-panorama-tools >= 1.5.0")
    return review_sheet
