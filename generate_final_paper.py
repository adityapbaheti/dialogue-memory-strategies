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

# =============================================================================
# ABSTRACT
# =============================================================================
story.append(P("Abstract", absh_s))
story.append(P(
    "When an AI assistant has a long conversation with a user, it needs to "
    "decide which parts of the past conversation to include when generating "
    "its next response. This decision is called a memory management strategy. "
    "I ran 1,629 test evaluations on DialoGPT-small (117 million parameters [5]) "
    "using the BlendedSkillTalk dataset [19] to compare five memory strategies. "
    "Summarization scored highest, with a mean Semantic Similarity to Answer "
    "(SSA) of 0.1096 -- a 6.15% improvement over the baseline. A context window "
    "of 5 turns was optimal, scoring SSA 0.1115, which is 13.0% higher than the "
    "worst-performing window size (10 turns). I then designed a sixth strategy "
    "called an adaptive router that selects the best memory approach at each turn "
    "based on measurable properties of the conversation. On Qwen2.5-0.5B-Instruct "
    "(69 evaluations per strategy), the router achieved SSA 0.2106, an 18.6% "
    "gain over the baseline (0.1776). The most important finding of this study "
    "is that strategy rankings reversed completely between the two models: "
    "summarization dropped from rank 1 on DialoGPT-small to rank 5 on Qwen2.5. "
    "This tells us that the best memory strategy is not universal -- it depends "
    "on the type of model being used.",
    abs_s))
story.append(HR())
story.append(SP(0.05))

# =============================================================================
# 1. INTRODUCTION
# =============================================================================
story.append(H("1. Introduction"))
story.append(P(
    "Imagine you are using an AI tutor to help you study for a biology exam. "
    "You start by asking what photosynthesis is, then spend the next ten "
    "messages going through specific questions. On your eleventh message, you "
    "ask a follow-up that only makes sense if the AI still remembers you said "
    "you were studying for an exam. Does it? That depends entirely on how the "
    "AI manages its memory of your conversation."))
story.append(P(
    "Most AI language models do not have unlimited memory. They can only look "
    "at a fixed amount of text at one time -- this is called their context "
    "window. When a conversation grows longer than that window, the model has "
    "to leave something out. The question I investigated is: which information "
    "should it keep, and how should it organize what it keeps?"))
story.append(P(
    "I was drawn to this question because of a 2025 paper by Laban, Xiong, "
    "and Xiong [1], which found that when the exact same tasks were split into "
    "multi-turn conversations instead of single questions, AI performance "
    "dropped by an average of 39%. That is a large drop for something that "
    "should not matter -- the task itself has not changed, only how it is "
    "presented. I wanted to know whether a smarter memory strategy could "
    "recover that lost performance."))
story.append(P(
    "I chose to study this at the level of context construction -- changing "
    "what text the model receives as input -- rather than retraining the model "
    "itself. This is a practical approach: it costs nothing extra in compute, "
    "it does not touch the model weights, and it can be applied to any existing "
    "model."))
story.append(P(
    "This paper makes four contributions. First, it provides a controlled "
    "comparison of five memory strategies across 1,629 evaluations on "
    "DialoGPT-small, with full hyperparameter documentation. Second, it "
    "identifies window size 5 as the optimal context length for this model "
    "class, with a quantified non-monotonic performance curve. Third, it "
    "introduces and evaluates an adaptive router that dynamically selects "
    "memory strategies with no added compute cost (execution time: 63.2 "
    "seconds, identical to the simplest baseline). Fourth, it provides the "
    "first direct evidence that strategy rankings do not transfer between "
    "a dialogue-native model (DialoGPT-small) and an instruction-tuned model "
    "(Qwen2.5-0.5B-Instruct)."))
story.append(SP(0.05))

# =============================================================================
# 2. RELATED WORK
# =============================================================================
story.append(H("2. Related Work"))

story.append(H("2.1 How Dialogue Models Learned to Talk", 2))
story.append(P(
    "Early AI conversation systems worked by learning to map an input sentence "
    "to an output sentence, one at a time, using a design called "
    "sequence-to-sequence learning [2]. These models had no memory of the "
    "conversation beyond whatever was fed to them. The next major advance came "
    "from the Transformer architecture [3], which processes entire sentences "
    "at once using a mechanism called attention, allowing it to capture "
    "relationships between words regardless of how far apart they are. "
    "Radford et al. [4] showed that a Transformer trained on a large text "
    "corpus (called GPT-2) could hold basic conversations without any "
    "task-specific training."))
