"""Pure-CPU unit tests for local_mi_supervisor."""

from __future__ import annotations

from pathlib import Path

from local_mi_supervisor.score_session import (
    _synthetic_clean_room_demo,
    render_html_report,
)


def test_synthetic_demo_and_html_render(tmp_path: Path) -> None:
    rep = _synthetic_clean_room_demo()
    assert rep["schema_version"] == "local_mi_supervisor.v1"
    c = rep["counts"]
    assert c["therapist_turns"] == 4
    assert c["client_turns"] == 3
    s = rep["miti_421_summary"]
    assert "soft_mi_index" in s
    assert "ref_minus_input_index" in s
    assert "rq_ratio" in s
    assert len(rep["top_supervisor_moments"]) >= 3
    html_out = render_html_report(rep)
    assert "<!doctype html>" in html_out.lower()
    assert "Righting Reflex" in html_out
    out_file = tmp_path / "demo.html"
    out_file.write_text(html_out, encoding="utf-8")
    assert out_file.stat().st_size > 2000


def test_no_private_local_paths() -> None:
    root = Path(__file__).resolve().parents[1] / "src"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8").lower()
        for bad in ("/volumes/", "davidmease", "candor", "conversation-corpus"):
            assert bad not in txt, f"Found {bad!r} in {p}"
