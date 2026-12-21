"""Build paper_en.docx or paper_vi.docx from the Markdown text.

Body text, lists and references are justified on both sides; table cells stay left-aligned so that narrow columns
read well. Each DOI in the reference list starts on its own line, so that justification does not stretch the line above it.
Pages are numbered. Styles come from an existing .docx (by default the paper_en.docx beside this script), so no other tool is needed.

    python paper/build_docx.py paper/paper_en.md paper/paper_en.docx
    python paper/build_docx.py paper/paper_vi.md paper/paper_vi.docx --lang vi-VN
"""
import argparse
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

HERE = Path(__file__).resolve().parent
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
BULLET_NUM, DECIMAL_NUM = 1001, 1004          # list definitions already present in numbering.xml
TEXT_WIDTH = 9360                             # twips: US Letter with 1-inch margins
IMAGE_WIDTH = 5334000                         # EMU, as in the earlier versions
LINE_BREAK = "\u2028"
KEEP_TOGETHER = 13                            # tables up to this many rows stay on one page

EXTRA_STYLES = """
<w:style w:type="paragraph" w:customStyle="1" w:styleId="ListText"><w:name w:val="List Text" /><w:basedOn w:val="BodyText" />
<w:pPr><w:spacing w:before="60" w:after="60" /></w:pPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text" /><w:basedOn w:val="Compact" />
<w:pPr><w:jc w:val="left" /></w:pPr><w:rPr><w:sz w:val="18" /><w:szCs w:val="18" /></w:rPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="FigureText"><w:name w:val="Figure Text" /><w:basedOn w:val="BodyText" />
<w:pPr><w:keepNext /><w:jc w:val="center" /></w:pPr></w:style>"""


def smart(text):
    """Straight quotes to typographic ones, as in the earlier versions."""
    text = re.sub(r'(^|[\s(\[/–—-])"', "\\1\u201c", text)
    text = text.replace('"', "\u201d")
    text = re.sub(r"(^|[\s(\[\u201c])'(?=\w)", "\\1\u2018", text)
    return text.replace("'", "\u2019")


def run(text, bold=False, italic=False, code=False):
    if not text:
        return ""
    if not code:                              # keep short expressions such as "n = 5" on one line
        text = re.sub(r"(?<![\w])([nkwptrK\u03bb]) = (?=[\d.\u2212])", "\\1\u00a0=\u00a0", text)
        text = text.replace("\u0394 \u00d7 1000", "\u0394\u00a0\u00d7\u00a01000")
        text = re.sub(r"(\[\u2212?[\d.]+,) (?=\u2212?[\d.]+\])", "\\1\u00a0", text)
    props = ""
    if code:
        props += '<w:rStyle w:val="VerbatimChar" />'
    if bold:
        props += "<w:b /><w:bCs />"
    if italic:
        props += "<w:i /><w:iCs />"
    props = f"<w:rPr>{props}</w:rPr>" if props else ""
    pieces = [f'<w:t xml:space="preserve">{escape(p)}</w:t>' for p in text.split(LINE_BREAK)]
    return f'<w:r>{props}{"<w:br />".join(pieces)}</w:r>'


def inline(text, bold=False, italic=False):
    # Quotes are converted on the whole string first, so that a quote next to a style mark is seen in its context.
    parts = re.split(r"(`[^`]+`)", text)
    text = "".join(p if p.startswith("`") else smart(p) for p in parts)
    out = []
    for piece in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`)", text):
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            out.append(inline_plain(piece[2:-2], True, italic))
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            out.append(run(piece[1:-1], bold, True))
        elif piece.startswith("`") and piece.endswith("`") and len(piece) > 2:
            out.append(run(piece[1:-1], bold, italic, code=True))
        else:
            out.append(run(piece, bold, italic))
    return "".join(out)


def inline_plain(text, bold, italic):
    out = []
    for piece in re.split(r"(\*[^*]+?\*)", text):
        if piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            out.append(run(piece[1:-1], bold, True))
        else:
            out.append(run(piece, bold, italic))
    return "".join(out)


def para(content, style, extra=""):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}" />{extra}</w:pPr>{content}</w:p>'


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def text_width(word, bold):
    """Rough width in twips of a word at the 9 pt table size."""
    em = {c: 0.32 for c in "ijlt.,:;'()[]|/!†–- "} | {c: 0.88 for c in "mwMW%"}
    return (1.08 if bold else 1.0) * sum(180 * em.get(c, 0.68 if c.isupper() else 0.56) for c in word)


def column_widths(rows):
    """Share the text width by content: the longest word must fit, longer text gets more room."""
    need, want = [], []
    for c in range(len(rows[0])):
        cells = [(re.sub(r"[*`]", "", r[c]), i == 0 or "**" in r[c]) for i, r in enumerate(rows)]
        need.append(170 + max(text_width(w, b) for cell, b in cells for w in re.split(r"[\s-]", cell)))
        want.append(max(len(cell) for cell, _ in cells) ** 0.75)
    spare = max(TEXT_WIDTH - sum(need), 0)
    widths = [a + spare * b / sum(want) for a, b in zip(need, want)]
    return [int(w * TEXT_WIDTH / sum(widths)) for w in widths]


def table(lines):
    rows = [split_row(l) for l in lines]
    assert set("".join(rows[1])) <= set("-: "), f"no header rule: {lines[1]}"
    rows = [rows[0]] + rows[2:]
    assert len({len(r) for r in rows}) == 1, f"uneven table: {lines[0]}"
    widths = column_widths(rows)
    line = '<w:{0} w:val="single" w:sz="{1}" w:space="0" w:color="{2}" />'
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="Table" />'
           f'<w:tblW w:w="{sum(widths)}" w:type="dxa" /><w:tblBorders>'
           + line.format("top", 8, "000000") + line.format("bottom", 8, "000000") + line.format("insideH", 4, "D0D0D0")
           + '</w:tblBorders><w:tblLayout w:type="fixed" />'
           '<w:tblCellMar><w:left w:w="70" w:type="dxa" /><w:right w:w="70" w:type="dxa" /></w:tblCellMar>'
           '<w:tblLook w:val="0020" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0" />'
           '</w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}" />' for w in widths) + "</w:tblGrid>"]
    for i, row in enumerate(rows):
        head = i == 0
        out.append("<w:tr><w:trPr><w:cantSplit />" + ("<w:tblHeader />" if head else "") + "</w:trPr>")
        for w, cell in zip(widths, row):
            borders = "<w:tcBorders>" + line.format("bottom", 8, "000000") + "</w:tcBorders>" if head else ""
            keep = "<w:keepNext />" if i < (len(rows) - 1 if len(rows) <= KEEP_TOGETHER else 2) else ""
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa" />{borders}</w:tcPr>'
                       + para(inline(cell, bold=head), "TableText", keep) + "</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def png_size(path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def picture(rid, number, path, alt):
    w, h = png_size(path)
    cx, cy = IMAGE_WIDTH, int(IMAGE_WIDTH * h / w)
    return ('<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}" /><wp:docPr id="{number}" name="Figure {number}" descr={quoteattr(alt)} />'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1" /></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{number}" name="{path.name}" /><pic:cNvPicPr /></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}" /><a:stretch><a:fillRect /></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0" /><a:ext cx="{cx}" cy="{cy}" /></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst /></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            '</wp:inline></w:drawing></w:r>')


def body(md, base):
    lines = md.replace("\r\n", "\n").split("\n")
    out, images, i, first, references = [], [], 0, True, False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue
        heading = re.match(r"(#{1,3}) (.*)", line)
        image = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        bullet = re.match(r"\* (.*)", line)
        number = re.match(r"\d+\. (.*)", line)
        if heading:
            following = next((l for l in lines[i + 1:] if l.strip()), "")
            gap = '<w:spacing w:before="240" w:after="120" />' if following.startswith("|") else ""
            out.append(para(inline(heading.group(2)), f"Heading{len(heading.group(1))}", gap))
            references = heading.group(2) in ("References", "Tài liệu tham khảo")
            first = True
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
            first = False
            continue
        elif image:
            path = base / image.group(2)
            caption = lines[i + 1].strip()
            assert caption.startswith("*") and caption.endswith("*"), f"no caption after {line}"
            images.append(path)
            rid = f"rIdFig{len(images)}"
            out.append(para(picture(rid, len(images), path, caption.strip("*")), "FigureText"))
            out.append(para(inline(caption), "BodyText"))
            i += 1
            first = False
        elif bullet or number:
            num = BULLET_NUM if bullet else DECIMAL_NUM
            out.append(para(inline((bullet or number).group(1)), "ListText",
                            f'<w:numPr><w:ilvl w:val="0" /><w:numId w:val="{num}" /></w:numPr>'))
            first = False
        else:
            title = re.fullmatch(r"\*\*(Table|Bảng) [^*]+\*\*", line)
            if references:
                line = line.replace(" https://doi.org/", LINE_BREAK + "https://doi.org/")
            out.append(para(inline(line), "FirstParagraph" if first else "BodyText", "<w:keepNext />" if title else ""))
            first = False
        i += 1
    return "".join(out), images


def build(md_path, out_path, template, lang):
    with zipfile.ZipFile(template) as z:
        parts = {n: z.read(n) for n in z.namelist() if not n.startswith("word/media/")}
    content, images = body(md_path.read_text(encoding="utf-8"), md_path.parent)
    section = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter" /><w:pgSz w:w="12240" w:h="15840" /><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
               'w:header="720" w:footer="720" w:gutter="0" /></w:sectPr>')
    parts["word/document.xml"] = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>'
                                  f"{content}{section}</w:body></w:document>").encode("utf-8")

    text = md_path.read_text(encoding="utf-8")
    title = text.split("\n", 1)[0].lstrip("# ").strip()
    author = re.search(r"^(\S[^\n·]*?) · ", text, re.M).group(1)
    core = parts["docProps/core.xml"].decode("utf-8")
    core = re.sub(r"<dc:title>.*?</dc:title>", lambda _: f"<dc:title>{escape(title)}</dc:title>", core)
    parts["docProps/core.xml"] = re.sub(r"<dc:creator>.*?</dc:creator>",
                                        lambda _: f"<dc:creator>{escape(author)}</dc:creator>", core).encode("utf-8")

    field = '<w:r><w:fldChar w:fldCharType="{}" /></w:r>'
    number = (field.format("begin") + '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
              + field.format("separate") + "<w:r><w:t>1</w:t></w:r>" + field.format("end"))
    parts["word/footer1.xml"] = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr {NS}><w:p><w:pPr><w:jc w:val="center" />'
                                 f"</w:pPr>{number}</w:p></w:ftr>").encode("utf-8")
    settings = parts["word/settings.xml"].decode("utf-8")
    if "<w:compat>" not in settings:           # a line that ends with a manual break is not stretched
        compat = ('<w:compat><w:doNotExpandShiftReturn /><w:compatSetting w:name="compatibilityMode" '
                  'w:uri="http://schemas.microsoft.com/office/word" w:val="15" /></w:compat>')
        assert settings.count("</w:footnotePr>") == 1
        parts["word/settings.xml"] = settings.replace("</w:footnotePr>", "</w:footnotePr>" + compat).encode("utf-8")

    styles = parts["word/styles.xml"].decode("utf-8")
    block = re.search(r'<w:style [^>]*w:styleId="BodyText".*?</w:style>', styles, re.S).group(0)
    if '<w:jc w:val="both"' not in block:
        fixed = re.sub(r"(<w:spacing [^>]*/>)", r'\1<w:jc w:val="both" />', block, count=1)
        assert fixed != block, "BodyText has no spacing element"
        styles = styles.replace(block, fixed)
    if 'w:styleId="TableText"' not in styles:
        styles = styles.replace("</w:styles>", EXTRA_STYLES + "</w:styles>")
    styles = re.sub(r'(<w:lang [^>]*w:val=")[^"]+(")', rf"\g<1>{lang}\2", styles)
    parts["word/styles.xml"] = styles.encode("utf-8")

    rels = parts["word/_rels/document.xml.rels"].decode("utf-8")
    rels = re.sub(r'<Relationship [^>]*relationships/image"[^>]*/>', "", rels)
    new = "".join(f'<Relationship Id="rIdFig{k}" Type="{REL}/image" Target="media/figure{k}.png" />'
                  for k in range(1, len(images) + 1))
    rels = re.sub(r'<Relationship [^>]*Id="rIdFooter"[^>]*/>', "", rels)
    new += f'<Relationship Id="rIdFooter" Type="{REL}/footer" Target="footer1.xml" />'
    parts["word/_rels/document.xml.rels"] = rels.replace("</Relationships>", new + "</Relationships>").encode("utf-8")
    types = parts["[Content_Types].xml"].decode("utf-8")
    types = re.sub(r'<Override PartName="/word/media/[^>]*/>', "", types)
    if 'Extension="png"' not in types:
        types = re.sub(r"(<Types [^>]*>)", r'\1<Default Extension="png" ContentType="image/png" />', types, count=1)
    if "/word/footer1.xml" not in types:
        types = types.replace("</Types>", '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-'
                              'officedocument.wordprocessingml.footer+xml" /></Types>')
    parts["[Content_Types].xml"] = types.encode("utf-8")

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", parts.pop("[Content_Types].xml"))
        for name, data in parts.items():
            z.writestr(name, data)
        for k, path in enumerate(images, 1):
            z.write(path, f"word/media/figure{k}.png")
    print(f"{out_path}: {len(images)} figures, {content.count('<w:tbl>')} tables, {content.count('<w:p>')} paragraphs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("markdown", type=Path)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--template", type=Path, default=HERE / "paper_en.docx")
    ap.add_argument("--lang", default="en-US")
    a = ap.parse_args()
    build(a.markdown, a.docx, a.template, a.lang)
