"""The JS port is checked against site/vectors.json; make sure that file (and the site data) is current."""

from __future__ import annotations

from pathlib import Path

from capacity_planner.vectors import build_vectors, site_files


def test_site_files_are_up_to_date(root: Path) -> None:
    for path, expected in site_files(root).items():
        assert path.exists(), f"{path} missing: run `uv run python -m capacity_planner.vectors`"
        actual = path.read_text(encoding="utf-8")
        assert actual == expected, f"{path} is stale: run `uv run python -m capacity_planner.vectors`"


def test_vectors_cover_every_bundled_model_and_quant() -> None:
    vectors = build_vectors()
    models = {c["input"]["model"] for c in vectors["plan"]}
    quants = {c["input"]["quant"] for c in vectors["plan"]}
    from capacity_planner import BUNDLED_MODELS, QUANT_SCHEMES

    assert models == set(BUNDLED_MODELS)
    assert quants == set(QUANT_SCHEMES)
    assert vectors["manifests"]
    assert vectors["fleet"]
