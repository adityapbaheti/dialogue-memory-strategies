"""Final paper PDF -- rewritten with personal voice, evidence-backed claims, high school level."""

import os, math
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, HRFlowable, KeepTogether,
                                PageBreak)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.utils import ImageReader

BASE = "/Users/aditya/t2-ai-final-proj-3"
OUT  = os.path.join(BASE, "Aditya_Baheti_Final_Paper.pdf")

styles = getSampleStyleSheet()
def S(name, parent="Normal", **kw):
    return ParagraphStyle(name, parent=styles[parent], **kw)

title_s   = S("T",  fontSize=16, leading=22, alignment=TA_CENTER,
              fontName="Helvetica-Bold", spaceAfter=5)
author_s  = S("A",  fontSize=11, leading=15, alignment=TA_CENTER,
              fontName="Helvetica-Bold", spaceAfter=2)
sub_s     = S("Su", fontSize=10, leading=14, alignment=TA_CENTER,
              fontName="Helvetica", spaceAfter=2)
absh_s    = S("AH", fontSize=11, leading=14, alignment=TA_CENTER,
              fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=4)
abs_s     = S("AB", fontSize=9.5, leading=14, alignment=TA_JUSTIFY,
              fontName="Helvetica",
              leftIndent=0.45*inch, rightIndent=0.45*inch, spaceAfter=6)
h1_s      = S("H1", "Heading1", fontSize=13, leading=17,
              fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4,
              textColor=colors.HexColor("#1a1a2e"))
h2_s      = S("H2", "Heading2", fontSize=11, leading=15,
              fontName="Helvetica-Bold", spaceBefore=9, spaceAfter=3,
              textColor=colors.HexColor("#16213e"))
body_s    = S("B",  fontSize=10, leading=14.5, alignment=TA_JUSTIFY,
              fontName="Helvetica", spaceAfter=6)
tight_s   = S("Bt", fontSize=10, leading=13.5, alignment=TA_JUSTIFY,
              fontName="Helvetica", spaceAfter=3)
bullet_s  = S("Bl", fontSize=10, leading=14, fontName="Helvetica",
              leftIndent=0.38*inch, bulletIndent=0.18*inch, spaceAfter=4)
caption_s = S("Ca", fontSize=9, leading=12, alignment=TA_CENTER,
              fontName="Helvetica-Oblique", spaceAfter=8, spaceBefore=2)
ref_s     = S("R",  fontSize=9, leading=13, fontName="Helvetica",
              leftIndent=0.3*inch, firstLineIndent=-0.3*inch, spaceAfter=3)
_tc = S("TC",  fontSize=8.5, leading=11.5, fontName="Helvetica", spaceAfter=0)
_th = S("TH",  fontSize=8.5, leading=11.5, fontName="Helvetica-Bold",
        textColor=colors.white, spaceAfter=0)

def P(t, s=None): return Paragraph(t, s or body_s)
def H(t, lv=1):   return Paragraph(t, [h1_s, h2_s][lv-1])
def SP(n=0.12):    return Spacer(1, n*inch)
def HR():          return HRFlowable(width="100%", thickness=0.5,
                                     color=colors.grey, spaceAfter=4)

def img(fname, w=5.8):
    p = os.path.join(BASE, fname)
    if not os.path.exists(p):
        return P(f"[Figure {fname} not found]", caption_s)
    try:
        ir = ImageReader(p)
        iw, ih = ir.getSize()
        aspect = ih / iw
        return Image(p, width=w*inch, height=w*inch*aspect)
    except Exception as e:
        return P(f"[Could not load {fname}: {e}]", caption_s)

def tbl(header, rows, widths=None):
    hdr  = [Paragraph(str(h), _th) for h in header]
    body = [[Paragraph(str(c), _tc) for c in row] for row in rows]
    data = [hdr] + body
    if widths is None:
        widths = [6.2*inch / len(header)] * len(header)
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#444444")),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("GRID",          (0,0), (-1,-1), 0.5, colors.HexColor("#999999")),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 5),
        ("RIGHTPADDING",  (0,0), (-1,-1), 5),
    ]))
    return t

# =============================================================================
story = []
# =============================================================================

# Title block
story += [
    SP(0.2),
    P("Context Retention and Coherence in Multi-Turn Dialogue Systems:<br/>"
      "A Comparative Study of Memory Management Strategies", title_s),
    SP(0.08),
    P("Aditya Baheti", author_s),
    P("Advanced AI: Models and Applications (Research Track)", sub_s),
    P("Instructor: Ms. Karmarkar | Final Report | May 2026", sub_s),
    HR(), SP(0.05),
]

