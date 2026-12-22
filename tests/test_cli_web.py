"""The CLI, and web search falling back across metasearch backends."""

from typer.testing import CliRunner

from ranalyst import cli
from ranalyst.sources import web


def test_web_search_rotates_backends(monkeypatch):
    tried = []

    class FakeDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results, backend):
            tried.append(backend)
            if backend in ("auto", "bing"):
                raise RuntimeError("No results found.")
            return [{"href": "https://www.youtube.com/watch?v=1", "title": "video", "body": ""},
                    {"href": "https://example.org/a", "title": "A", "body": "about a"}]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(web.time, "sleep", lambda s: None)
    monkeypatch.setattr(web._Ddgs, "_last_good", "auto")
    hits = web.WebSource(fetcher=None).search("q", 3)
    assert tried[:3] == ["auto", "bing", "yahoo"]
    assert [h.url for h in hits] == ["https://example.org/a"]          # video sites skipped
    assert web._Ddgs._last_good == "yahoo"                            # remembered for next time


def test_cli_research_demo_show_export_and_eval(cfg, monkeypatch):
    from ranalyst.service import Analyst

    monkeypatch.setattr(cli, "_analyst", lambda no_llm=False, sources="": Analyst(cfg, llm=None))
    r = CliRunner()
    res = r.invoke(cli.app, ["research", "--demo", "--no-llm",
                             "Which battery maker in Veltria is best placed to supply grid-scale storage?"])
    assert res.exit_code == 0, res.output
    assert "faithfulness 1.00" in res.output
    run_id = r.invoke(cli.app, ["runs"]).output.split()[0]
    assert r.invoke(cli.app, ["export", run_id, "-f", "pptx"]).output.strip().endswith("slides.pptx")
    assert "## Sources" in r.invoke(cli.app, ["show", run_id]).output
    out = r.invoke(cli.app, ["eval", "--scorer-only"]).output
    assert "caught 12/13" in out
    assert r.invoke(cli.app, ["research", "--demo", "hi"]).exit_code == 2  # too short
