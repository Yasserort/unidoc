"""Génère les PDF du corpus de démonstration à partir des fichiers Markdown de corpus_src/.

Les PDF sont déjà fournis dans data/corpus/ : ce script ne sert que si vous modifiez
les sources. Usage : python scripts/make_corpus.py
"""
from pathlib import Path

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "corpus_src"
OUT = ROOT / "data" / "corpus"

# Police avec accents : DejaVu (Linux), Arial (Windows) ou Helvetica en dernier recours.
FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
]


def register_font() -> tuple[str, str]:
    for regular, bold in FONT_CANDIDATES:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont("Body", regular))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            return "Body", "Body-Bold"
    return "Helvetica", "Helvetica-Bold"


def md_to_flowables(text: str, styles: dict) -> list:
    flow = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if line.startswith("# "):
            flow += [Paragraph(line[2:], styles["h1"]), Spacer(1, 0.3 * cm)]
        elif line.startswith("## "):
            flow += [Paragraph(line[3:], styles["h2"])]
        elif line.startswith("*") and line.endswith("*"):
            flow += [Paragraph(f"<i>{line.strip('*')}</i>", styles["note"])]
        else:
            flow += [Paragraph(line, styles["body"])]
    return flow


def main() -> None:
    regular, bold = register_font()
    base = getSampleStyleSheet()
    styles = {
        "h1": ParagraphStyle("h1", parent=base["Title"], fontName=bold, fontSize=17, leading=21),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=12.5, spaceBefore=10),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName=regular, fontSize=11, leading=15,
                               alignment=TA_JUSTIFY, spaceAfter=6),
        "note": ParagraphStyle("note", parent=base["BodyText"], fontName=regular, fontSize=9.5,
                               textColor="#7a5a00", spaceAfter=8),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        pdf_path = OUT / f"{md.stem}.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                                topMargin=2 * cm, bottomMargin=2 * cm, title=md.stem)
        doc.build(md_to_flowables(md.read_text(encoding="utf-8"), styles))
        print(f"✓ {pdf_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
