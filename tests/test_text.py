from baselinedb.text import BIBLIOGRAPHY_REMOVED, clean_html, paper_body

FILLER = "<p>" + "word " * 600 + "</p>"


def lines(table: str) -> list[str]:
    text = clean_html(f"<table>{table}</table>{FILLER}")
    return [line for line in text.splitlines() if line.endswith("|")]


def test_empty_cells_keep_their_column():
    assert lines("<tr><td>Qwen</td><td></td><td>71.3</td></tr>") == ["Qwen | [] | 71.3 |"]


def test_spanning_cells_are_repeated():
    assert lines("<tr><td rowspan=2>Model</td><td colspan=2>MATH</td></tr><tr><td>a</td><td>b</td></tr>") == [
        "Model | MATH | MATH |", "Model | a | b |"]


def test_table_inside_a_cell_is_cell_text():
    assert lines("<tr><td><table><tr><td>AIME24</td></tr><tr><td>avg@64</td></tr></table></td><td>1</td></tr>") == [
        "AIME24 avg@64 | 1 |"]


def test_formula_is_written_once():
    text = clean_html(f'<p><math alttext="39.96"><mn>39.96</mn><annotation>39.96</annotation></math></p>{FILLER}')
    assert text.count("39.96") == 1


def test_bibliography_is_removed_and_the_appendix_kept():
    html = f'{FILLER}<section class="ltx_bibliography"><section>[1] Someone</section></section><p>Appendix A</p>'
    text = clean_html(html)
    assert "Someone" not in text and "Appendix A" in text and BIBLIOGRAPHY_REMOVED in text
    assert paper_body(text) == text


def test_page_without_text():
    assert clean_html("<p>See the PDF.</p>") is None
