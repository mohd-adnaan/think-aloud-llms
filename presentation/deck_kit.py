"""Small python-pptx toolkit for the group deck: text boxes, shapes, arrows, tables and pictures in one
palette (the teal and orange of the team's dataset charts on the McGill template).
Every helper takes positions in inches."""
import copy

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

FONT, MONO = "Calibri", "Courier New"
INK, INK2, MUTED = RGBColor(0x1F, 0x23, 0x28), RGBColor(0x4B, 0x52, 0x59), RGBColor(0x7F, 0x89, 0x94)
LINE, PANEL, WHITE = RGBColor(0xC4, 0xCA, 0xD0), RGBColor(0xF3, 0xF5, 0xF7), RGBColor(0xFF, 0xFF, 0xFF)
TEAL, TEAL_L, TEAL_M = RGBColor(0x16, 0x7D, 0x9A), RGBColor(0xDC, 0xEB, 0xF0), RGBColor(0x9C, 0xC8, 0xD6)
ORANGE, ORANGE_L = RGBColor(0xB2, 0x6C, 0x24), RGBColor(0xF4, 0xE6, 0xD8)
RED, RED_L, GREY_L = RGBColor(0xD7, 0x26, 0x3D), RGBColor(0xF7, 0xD4, 0xD8), RGBColor(0xE6, 0xE9, 0xEC)
LEFT, CENTER, RIGHT = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT
TOP, MIDDLE, BOTTOM = MSO_ANCHOR.TOP, MSO_ANCHOR.MIDDLE, MSO_ANCHOR.BOTTOM


def _bullet(p, color=TEAL, indent=0.2):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(indent)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buClr", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": str(color)})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def fill_text(tf, paras, size=16, color=INK, bold=False, align=LEFT, bullets=False, spacing=4, font=FONT,
              italic=False, line_spacing=None):
    """paras: strings, or lists of (text, options) runs; options: bold, italic, color, size, font."""
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        if line_spacing:
            p.line_spacing = line_spacing
        if bullets:
            _bullet(p)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)


def text(slide, x, y, w, h, paras, anchor=TOP, name=None, **kw):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    fill_text(tf, paras, **kw)
    return box


def shape(slide, x, y, w, h, fill=None, line=None, lw=0.75, radius=None, kind=None, name=None):
    kind = kind or (MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE)
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
    s.shadow.inherit = False
    _drop_style(s)
    if name:
        s.name = name
    return s


def _drop_style(sh):
    """No theme style reference: fill, line and text colours are all explicit, and no theme shadow sneaks in."""
    st = sh._element.find(qn("p:style"))
    if st is not None:
        sh._element.remove(st)


def box(slide, x, y, w, h, paras, fill=None, line=None, lw=0.75, radius=None, anchor=MIDDLE, margin=0.08,
        kind=None, name=None, **kw):
    """A shape that carries its own text (labels inside diagrams)."""
    s = shape(slide, x, y, w, h, fill=fill, line=line, lw=lw, radius=radius, kind=kind, name=name)
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin * 0.6)
    tf.vertical_anchor = anchor
    kw.setdefault("align", CENTER)
    fill_text(tf, paras, **kw)
    return s


def badge(slide, x, y, d, label, fill=TEAL, color=WHITE, size=12):
    return box(slide, x, y, d, d, [[(label, {"bold": True})]], fill=fill, kind=MSO_SHAPE.OVAL, margin=0, size=size,
               color=color)


def arrow(slide, x1, y1, x2, y2, color=MUTED, w=1.25):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(w)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    _drop_style(c)
    return c


def line(slide, x1, y1, x2, y2, color=LINE, w=0.75, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(w)
    _drop_style(c)
    if dash:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
    return c


def picture(slide, path, x, y, w=None, h=None, name=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    if name:
        pic.name = name
    return pic


def _cell_lines(cell, bottom=None, top=None, width=0.75):
    """Horizontal rules only; borders go before the fill inside a:tcPr."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for el in tcPr.findall(qn(tag)):
            tcPr.remove(el)
    pos = 0
    for tag, col in (("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)):
        ln = tcPr.makeelement(qn(tag), {"w": str(int(Pt(width))) if col else "0"})
        if col:
            sf = ln.makeelement(qn("a:solidFill"), {})
            sf.append(sf.makeelement(qn("a:srgbClr"), {"val": str(col)}))
            ln.append(sf)
        else:
            ln.append(ln.makeelement(qn("a:noFill"), {}))
        tcPr.insert(pos, ln)
        pos += 1


def table(slide, x, y, col_w, rows, row_h=0.42, size=13, header=True, fills=None, colors=None, bold_cols=(0,),
          valign=MIDDLE, aligns=None, rule=LINE, name=None, header_fill=None):
    """rows: lists of cell contents (string or list of runs). Light horizontal rules, no vertical lines."""
    shp = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                 Inches(row_h * len(rows)))
    if name:
        shp.name = name
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(sid)
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid"
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = valign
            f = (fills or {}).get((i, j)) or (header_fill if (header and i == 0) else None)
            if f is None:
                c.fill.background()
            else:
                c.fill.solid()
                c.fill.fore_color.rgb = f
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            is_head = header and i == 0
            fill_text(tf, [val], size=size - (1 if is_head else 0),
                      color=(colors or {}).get((i, j), MUTED if is_head else INK),
                      bold=is_head or j in bold_cols, align=(aligns or {}).get(j, LEFT), spacing=0)
            _cell_lines(c, bottom=rule if i < len(rows) - 1 or not header else rule,
                        top=None, width=1.0 if is_head else 0.5)
    return shp


def remove(shape_):
    el = shape_._element
    el.getparent().remove(el)


def set_title(slide, title_text):
    """Replace the title text but keep the template's run formatting."""
    tf = slide.shapes.title.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    if runs:
        runs[0].text = title_text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p.text = title_text
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


def style_title(slide, size=28):
    """One title size on every content slide; autofit stays on but without a stored shrink factor."""
    tf = slide.shapes.title.text_frame
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)
    bodyPr = tf._txBody.find(qn("a:bodyPr"))
    for fit in list(bodyPr):
        bodyPr.remove(fit)
    bodyPr.append(bodyPr.makeelement(qn("a:normAutofit"), {}))


def copy_slide_number(slide):
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type == 13:     # SLIDE_NUMBER
            slide.shapes._spTree.append(copy.deepcopy(ph._element))


def notes(slide, speaker, timing, body, background=None):
    txt = f"[{speaker}, about {timing}]\n" + " ".join(body.split())
    if background:
        txt += "\n\nBackground notes (Cher & Manuel):\n" + background.strip()
    slide.notes_slide.notes_text_frame.text = txt
