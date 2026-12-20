"""Turn an arXiv HTML page into the text the model reads.

Tables keep their layout: one line per row, " | " between cells, "[]" for an empty cell, and spanning cells repeated
over every row and column they cover, so that a header and its values line up by counting. Each formula is written once,
as TeX. The reference list is removed.
"""
import re
from html.parser import HTMLParser

SKIPPED = {"script", "style", "nav", "footer", "head", "noscript", "math"}
BLOCKS = {"tr", "p", "h1", "h2", "h3", "h4", "li"}
BIBLIOGRAPHY_REMOVED = "[Bibliography omitted]"


def _span(attrs: dict, name: str) -> int:
    """A colspan / rowspan value; malformed or absurd values count as 1."""
    try:
        n = int(str(attrs.get(name, 1)).strip())
    except ValueError:
        return 1
    return n if 1 <= n <= 64 else 1


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.tables = 0
        self._skip = 0                          # depth inside skipped tags
        self._bibliography = 0                  # <section> depth inside the bibliography
        self._table = 0                         # depth of open tables
        self._nested = 0                        # depth of tables inside a cell
        self._row: list[str] = []
        self._cell: list[str] | None = None     # text of the open cell
        self._colspan = self._rowspan = 1
        self._carried: list[dict] = []          # rowspan cells owed to later rows

    def _place_carried(self):
        """Insert the rowspan cells whose column has been reached."""
        moved = True
        while moved:
            moved = False
            for c in self._carried:
                if c["rows_left"] > 0 and c["column"] == len(self._row):
                    self._row += [c["text"]] * c["width"]
                    moved = True

    def _end_row(self):
        # Called on both <tr> and </tr>, since pages omit either; an empty row must not use up the carried cells.
        if not self._row:
            return
        self._place_carried()
        self.parts.append(" | ".join(self._row) + " |\n")
        self._row = []
        for c in self._carried:
            c["rows_left"] -= 1
        self._carried = [c for c in self._carried if c["rows_left"] > 0]

    def handle_starttag(self, tag, attrs):
        if self._bibliography:
            self._bibliography += tag == "section"
            return
        attrs = dict(reversed(attrs)) if tag in ("td", "th") else dict(attrs)
        if tag == "section" and "ltx_bibliography" in (attrs.get("class") or "").split():
            self._bibliography = 1
            self.parts.append(f"\n{BIBLIOGRAPHY_REMOVED}\n")
            return
        if tag == "math" and not self._skip:
            # A formula appears as MathML and as TeX; `alttext` holds the TeX. A TikZ picture has its drawing
            # program there instead, which is not text.
            alt = attrs.get("alttext")
            if alt and "\\lxSVG" not in alt and "\\pgfsys" not in alt:
                self.handle_data(alt)
        if tag in SKIPPED:
            self._skip += 1
        if self._skip:
            return
        if tag == "table":
            self.tables += 1
            # arXiv renders a two-line header as a table inside a cell: that is cell text, not a new table.
            if self._cell is not None or self._nested:
                self._nested += 1
                return
            self._table += 1
            self._carried = []
            self.parts.append("\n")
        elif self._nested:
            return
        elif tag == "tr" and self._table:
            self._end_row()
        elif tag in ("td", "th") and self._table:
            self._place_carried()
            self._cell = []
            self._colspan, self._rowspan = _span(attrs, "colspan"), _span(attrs, "rowspan")

    def handle_endtag(self, tag):
        if self._bibliography:
            self._bibliography -= tag == "section"
            return
        if tag in SKIPPED and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if self._nested:
            self._nested -= tag == "table"
            return
        if tag in ("td", "th") and self._cell is not None:
            text = " ".join("".join(self._cell).split()) or "[]"
            if self._rowspan > 1:
                self._carried.append({"column": len(self._row), "text": text, "width": self._colspan,
                                      "rows_left": self._rowspan})
            self._row += [text] * self._colspan
            self._cell = None
        elif tag == "tr" and self._table:
            self._end_row()
        elif tag == "table" and self._table:
            self._end_row()
            self._table -= 1
            self._carried = []
        elif tag in BLOCKS and self._cell is None:
            self.parts.append("\n")

    def handle_data(self, data):
        text = data.strip()
        if self._skip or self._bibliography or not text:
            return
        (self.parts if self._cell is None else self._cell).append(text + " ")


def clean_html(html: str) -> str | None:
    """The text of a paper, or None when the page has no text to read (tables published as images)."""
    parser = _TextExtractor()
    parser.feed(html)
    text = re.sub(r"[ \t]{2,}", " ", "".join(parser.parts))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if parser.tables < 3 and len(text.split()) < 500:
        return None
    return text


# Pages with no marked bibliography section (under 1% of papers) still hold their reference list. They are cut at the
# first of these headings, and only the windows around table and figure captions are kept after it.
_BACK_MATTER = re.compile(r"\n(References|Related Work|Acknowledgements?|Acknowledgments?"
                          r"|Broader Impact|Author Contributions?|Ethics Statement)[^\n]*\n.*", re.I | re.S)
_CAPTION = re.compile(r"\b(?:Table|Figure)\s+\d+\s*[.:]", re.I)


def _caption_windows(text: str, width: int = 2500) -> str:
    spans: list[list[int]] = []
    for m in _CAPTION.finditer(text):
        start, end = m.start(), min(len(text), m.end() + width)
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return "\n\n".join(text[s:e] for s, e in spans)


def paper_body(text: str) -> str:
    """The part of the stored text that is sent to the model."""
    if BIBLIOGRAPHY_REMOVED in text:
        return text
    m = _BACK_MATTER.search(text)
    if not m:
        return text
    tables = _caption_windows(text[m.start():])
    return text[:m.start()] + ("\n\n[Appendix tables]\n" + tables if tables else "")
