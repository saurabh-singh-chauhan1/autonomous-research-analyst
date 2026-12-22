"""Exports: PDF report (fpdf2) and a PowerPoint deck from the slide outline (python-pptx).

Both keep the citations: the PDF has numbered references and the quoted passages; every slide bullet carries
its source numbers and the deck ends with a sources slide.
"""

from __future__ import annotations

from pathlib import Path

from .report import DISCLAIMER, View, fragment_url, source_line, view, where

_FONTS = [("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
          ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
          ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/System/Library/Fonts/Supplemental/Arial Italic.ttf")]


def _refs(v: View, s) -> str:
    nums = v.cite_nums(s)
    return f" [{', '.join(map(str, nums))}]" if nums else ""


def to_pdf(bundle: dict, path: Path) -> Path:
    from fpdf import FPDF

    v = view(bundle)
    r = v.report
    pdf = FPDF(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 16)
    family = "Helvetica"
    for reg, bold, ital in _FONTS:
        if Path(reg).exists() and Path(bold).exists():
            pdf.add_font("U", "", reg)
            pdf.add_font("U", "B", bold)
            pdf.add_font("U", "I", ital if Path(ital).exists() else reg)
            family = "U"
            break

    def t(x: str) -> str:
        if family != "U":  # core fonts are latin-1 only
            x = (x.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
                 .replace("\u2013", "-").replace("\u2014", "-").replace("\u2026", "...").replace("\u20b9", "Rs "))
            return x.encode("latin-1", "replace").decode("latin-1")
        return x

    def para(text: str, size: float = 10.5, style: str = "", color=(29, 35, 48), gap: float = 1.5, h: float = 5.2):
        pdf.set_font(family, style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(0, h, t(text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(gap)

    def heading(text: str):
        pdf.ln(2)
        para(text, 13.5, "B", gap=1)
        pdf.set_draw_color(220, 225, 232)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(2)

    pdf.add_page()
    f = r.faithfulness
    para(r.title, 19, "B", gap=2, h=8)
    para(r.question, 10, "I", color=(93, 103, 120))
    para(f"{r.created} · run {r.run_id} · {'model-written' if r.method == 'model' else 'extractive'} · faithfulness "
         f"{f.mean_score:.2f} ({f.supported}/{f.sentences} fully supported, {f.removed} removed) · citation precision "
         f"{f.citation_precision:.0%} · {r.stats.get('sources_cited', 0)} sources cited", 9, color=(93, 103, 120), gap=4)
    heading("Executive summary")
    for s in r.summary:
        para(f"•  {s.text}{_refs(v, s)}")
    for sec in r.sections:
        heading(sec.heading)
        for p in sec.paragraphs:
            para(" ".join(f"{s.text}{_refs(v, s)}" for s in p), gap=2.5)
    if r.disagreements:
        heading("Where sources disagree")
        for s in r.disagreements:
            para(f"•  {s.text}{_refs(v, s)}")
    for ch in r.charts:
        heading(ch.title + (f" ({ch.unit})" if ch.unit else ""))
        top = max(p.value for p in ch.points) or 1
        width = pdf.w - pdf.l_margin - pdf.r_margin - 70
        pdf.set_font(family, "", 9)
        for p in ch.points:
            y = pdf.get_y()
            pdf.set_text_color(29, 35, 48)
            pdf.cell(45, 6, t(p.label[:28]), align="R")
            pdf.set_fill_color(47, 95, 179)
            w = max(1.0, width * p.value / top)
            pdf.rect(pdf.l_margin + 48, y + 1, w, 4, style="F")
            pdf.set_xy(pdf.l_margin + 50 + w, y)
            n = v.numbers.get(v.claims[p.claim_id].source_id, "")
            pdf.cell(30, 6, t(f"{p.value:g} [{n}]"))
            pdf.ln(7)
    if r.limitations:
        heading("Limitations")
        for x in r.limitations:
            para(f"•  {x}", 9.5)
    heading("Sources and cited passages")
    for src in v.cited_sources:
        n = v.numbers[src.id]
        para(f"[{n}] {src.title}", 10, "B", gap=0.5)
        para(source_line(src).split(" · ", 1)[1] + (f"\n{src.url}" if not src.url.startswith("library://") else ""),
             8.5, color=(93, 103, 120), gap=0.5)
        for c in [c for c in v.claims.values() if c.source_id == src.id and c.id in set(bundle.get("cited", []))]:
            loc = where(src, c)
            para(f"“{c.quote.strip()}”" + (f" ({loc})" if loc else ""), 9, "I", color=(70, 78, 92), gap=0.8)
        pdf.ln(1.5)
    para(DISCLAIMER, 8, "I", color=(93, 103, 120))
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def to_pptx(bundle: dict, path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Pt

    v = view(bundle)
    r = v.report
    prs = Presentation()
    prs.slide_width, prs.slide_height = 12192000, 6858000  # 16:9
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = r.title
    s.placeholders[1].text = (f"{r.question}\nFaithfulness {r.faithfulness.mean_score:.2f} · "
                              f"{r.stats.get('sources_cited', 0)} sources · {r.created[:10]}")
    slides = r.slides or [type("S", (), {"title": "Summary", "bullets": r.summary})()]
    for sl in slides:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = sl.title
        body = s.placeholders[1].text_frame
        body.clear()
        for i, b in enumerate(sl.bullets):
            p = body.paragraphs[0] if i == 0 else body.add_paragraph()
            p.text = f"{b.text}{_refs(v, b)}"
            p.font.size = Pt(18)
        s.notes_slide.notes_text_frame.text = "\n".join(
            f"[{v.numbers[v.claims[c].source_id]}] \"{v.claims[c].quote.strip()}\""
            for b in sl.bullets for c in b.cites if c in v.claims)
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Sources"
    body = s.placeholders[1].text_frame
    body.clear()
    for i, src in enumerate(v.cited_sources[:14]):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = f"[{v.numbers[src.id]}] {src.title} · {src.domain} · {src.published or 'n.d.'}"
        p.font.size = Pt(12)
    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
    return path


__all__ = ["to_pdf", "to_pptx", "fragment_url"]
