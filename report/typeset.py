"""
typeset.py — Solar Pro 4 가 쓴 문장과 그림·표를 DOCX 한 편으로 조판한다.

이 파일은 **문장을 만들지 않는다.** 배치만 한다.
문장을 고치려면 skill/screening-report/SKILL.md 를 고쳐 다시 생성한다.

규칙
  - 본문 글자 크기 11pt 고정 (과제 요건). 그림·표 캡션과 각주는 보조 텍스트로 9.5pt.
  - 한글 글꼴은 맑은 고딕, 숫자·영문은 같은 글꼴로 맞춘다.
  - 그림은 figure_index.json 의 파일 경로를 그대로 쓴다. 없으면 빈 자리를 표시해 알린다.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
FIG = EXP / "figures"

BODY_PT = 11.0          # 과제 요건: 본문 11pt 고정
CAPTION_PT = 9.5
HANGUL = "맑은 고딕"
INK = RGBColor(0x11, 0x11, 0x11)
INK2 = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0x1F, 0x3B, 0x4D)


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def set_font(run, size=BODY_PT, bold=False, italic=False, color=INK, name=HANGUL):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), name)


def _no_split(table, header=False):
    """행이 쪽을 가르지 않게 하고(cantSplit), 표가 쪽을 넘기면 머리글 행을 반복한다.
    행이 8개 이하인 짧은 표는 통째로 한 쪽에 둔다(첫 행만 앞 쪽에 남는 일을 막는다)."""
    keep_all = header and len(table.rows) <= 8
    for i, row in enumerate(table.rows):
        if keep_all and i < len(table.rows) - 1:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if header and i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if not header:                      # 그림 표: 그림과 캡션을 같은 쪽에 둔다
            for c in row.cells:
                for p in c.paragraphs[:-1]:
                    p.paragraph_format.keep_with_next = True


def _strip_borders(table):
    """표 테두리를 지운다. 그림을 나란히 놓으려고 쓴 표가 표로 보이면 안 된다."""
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "none")
        e.set(qn("w:sz"), "0")
        borders.append(e)
    tblPr.append(borders)


class Builder:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = HANGUL
        st.font.size = Pt(BODY_PT)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.12
        rpr = st.element.get_or_add_rPr()
        rf = OxmlElement("w:rFonts")
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(attr), HANGUL)
        rpr.append(rf)
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Inches(0.7)
            s.top_margin = Inches(0.6)
            s.bottom_margin = Inches(0.6)
        self.fig_n = 0
        self.tab_n = 0
        self._add_page_number()

    # ---------- 쪽 번호 ----------
    def _add_page_number(self):
        footer = self.doc.sections[0].footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for instr in ["PAGE", None, "NUMPAGES"]:
            if instr is None:
                r = p.add_run(" / ")
                set_font(r, CAPTION_PT, color=INK2)
                continue
            r = p.add_run()
            set_font(r, CAPTION_PT, color=INK2)
            f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve")
            it.text = f" {instr} "
            f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
            r._r.append(f1); r._r.append(it); r._r.append(f2)

    # ---------- 글 ----------
    def title(self, text, sub=""):
        p = self.doc.add_paragraph()
        set_font(p.add_run(text), 16, bold=True, color=ACCENT)
        p.paragraph_format.space_after = Pt(2)
        if sub:
            p2 = self.doc.add_paragraph()
            set_font(p2.add_run(sub), CAPTION_PT, color=INK2)
            p2.paragraph_format.space_after = Pt(8)

    def heading(self, text, level=1):
        p = self.doc.add_paragraph()
        set_font(p.add_run(text), 12.5 if level == 1 else 11.5, bold=True, color=ACCENT)
        p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True

    def body(self, text):
        for block in [b.strip() for b in str(text).split("\n") if b.strip()]:
            if block.startswith(("- ", "• ")):
                p = self.doc.add_paragraph(style="List Bullet")
                set_font(p.add_run(block[2:].strip()), BODY_PT)
                p.paragraph_format.space_after = Pt(2)
            else:
                p = self.doc.add_paragraph()
                set_font(p.add_run(block), BODY_PT)
                p.paragraph_format.space_after = Pt(4)

    def note(self, text):
        p = self.doc.add_paragraph()
        set_font(p.add_run(text), CAPTION_PT, italic=True, color=INK2)
        p.paragraph_format.space_after = Pt(6)

    # ---------- 그림 ----------
    def figure(self, filename, caption, width=5.4):  # 폭을 줄이면 9장의 세로 공간이 함께 줄어 쪽수가 준다
        path = ROOT / filename if (ROOT / filename).exists() else FIG / filename
        self.fig_n += 1
        if not path.exists():
            self.note(f"[그림 없음: {filename}]")
            return
        self.doc.add_picture(str(path), width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True   # 그림과 캡션이 쪽을 가르지 않게
        p = self.doc.add_paragraph()
        set_font(p.add_run(f"그림 {self.fig_n}. {caption}"), CAPTION_PT, color=INK2)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)

    # 세로로 쌓으면 그림 한 장이 반 쪽씩 먹는다. 나란히 놓을 수 있는 그림은 2장씩
    # 한 줄에 넣어 쪽수를 줄인다. 표 테두리는 지워 표처럼 보이지 않게 한다.
    WIDE = {"fig1_funnel.png", "fig7_docking.png", "fig8_final_structures.png"}

    def figure_row(self, items, width=2.95):
        """items: [(filename, caption), ...] 2장을 한 줄에 나란히 놓는다."""
        avail = [(f, c) for f, c in items
                 if (ROOT / f).exists() or (FIG / f).exists()]
        if not avail:
            return
        if len(avail) == 1:
            self.figure(*avail[0])
            return
        t = self.doc.add_table(rows=1, cols=len(avail))
        t.autofit = True
        for cell, (fn, cap) in zip(t.rows[0].cells, avail):
            path = ROOT / fn if (ROOT / fn).exists() else FIG / fn
            self.fig_n += 1
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(2)
            para.add_run().add_picture(str(path), width=Inches(width))
            cp = cell.add_paragraph()
            set_font(cp.add_run(f"그림 {self.fig_n}. {cap}"), CAPTION_PT - 0.5, color=INK2)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_after = Pt(2)
        _strip_borders(t)
        _no_split(t)
        tail = self.doc.add_paragraph()
        tail.paragraph_format.space_after = Pt(6)

    def figures(self, items):
        """그림 목록을 받아 넓은 그림은 한 줄로, 나머지는 2장씩 묶어 배치한다."""
        buf = []
        for fn, cap in items:
            if fn in self.WIDE:
                if buf:
                    self.figure_row(buf)
                    buf = []
                self.figure(fn, cap)
            else:
                buf.append((fn, cap))
                if len(buf) == 2:
                    self.figure_row(buf)
                    buf = []
        if buf:
            self.figure_row(buf)

    # ---------- 표 ----------
    def table(self, rows, cols, caption, limit=14, note=None, widths=None, small=()):
        """rows: list[dict], cols: list[(key, 표시이름)]"""
        if not rows:
            self.note(f"[표 자료 없음: {caption}]")
            return
        self.tab_n += 1
        p = self.doc.add_paragraph()
        set_font(p.add_run(f"표 {self.tab_n}. {caption}"), CAPTION_PT, color=INK2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True

        keys = [k for k, _ in cols if k in rows[0]]
        heads = [h for k, h in cols if k in rows[0]]
        t = self.doc.add_table(rows=1, cols=len(keys))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for c, h in zip(t.rows[0].cells, heads):
            c.text = ""
            set_font(c.paragraphs[0].add_run(h), 9.5, bold=True)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraphs[0].paragraph_format.keep_with_next = True   # 머리글 행이 쪽 끝에 혼자 남지 않게
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "EDF1F4")
            c._tc.get_or_add_tcPr().append(shd)
        for r in rows[:limit]:
            cells = t.add_row().cells
            for c, k in zip(cells, keys):
                c.text = ""
                set_font(c.paragraphs[0].add_run(str(r.get(k, ""))), 8 if k in small else 9.5)
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if widths:
            t.autofit = False
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = Inches(w)
        _no_split(t, header=True)
        for row in t.rows:
            for c in row.cells:
                c.paragraphs[0].paragraph_format.space_after = Pt(1)
                c.paragraphs[0].paragraph_format.space_before = Pt(1)
        if len(rows) > limit:
            self.note(f"({len(rows) - limit}행 더 있음 — 원자료 CSV 참조)")
        if note:
            self.note(note)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # ---------- 참고문헌 ----------
    def references(self, items):
        """items: [(번호, 서지 정보, URL), ...]  분량에 포함되므로 작은 글자로 촘촘히 싣는다."""
        self.heading("참고문헌")
        for n, text, url in items:
            p = self.doc.add_paragraph()
            set_font(p.add_run(f"[{n}] {text}" + ("" if url in text else f" {url}")), 8.5, color=INK2)
            p.paragraph_format.left_indent = Pt(16)
            p.paragraph_format.first_line_indent = Pt(-16)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.0

    def save(self, path):
        self.doc.save(str(path))
        return path
