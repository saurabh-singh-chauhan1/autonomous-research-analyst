from ranalyst.text import (content_words, locate_quote, number_matches, numbers, split_sentences, unsupported_numbers)


def test_numbers_scale_and_formats():
    assert numbers("revenue of $640 million") == [640e6]
    assert numbers("₹4,500 crore") == [4.5e10]
    assert numbers("1.2 billion users and 12%") == [1.2e9, 12]
    assert numbers("6,000 cycles in 2026", keep_years=False) == [6000]
    assert numbers("about 5 m deep") == [5]  # a detached 'm' is not 'million'


def test_number_matches_rounding_percent_and_exact_integers():
    assert number_matches(4.9, [4.88])
    assert number_matches(38, [37.6])
    assert number_matches(12, [0.12])
    assert not number_matches(2035, [2030])     # years must match exactly
    assert not number_matches(4, [4.2])
    assert unsupported_numbers("won 1.4 GWh at $118", "won 1.2 GWh at a bid price of $118 per kWh") == [1.4]


def test_locate_quote_exact_fuzzy_ellipsis_and_missing():
    p = "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh. Brightcell won 0.8 GWh."
    s, e, sim = locate_quote("halden cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh", p)
    assert p[s:e].startswith("Halden") and sim == 1.0
    fuzzy = locate_quote("Halden Cells won the largest share 1.2 GWh at a bid price of $118 per kWh.", p)
    assert fuzzy and fuzzy[2] >= 0.9
    assert locate_quote("Halden Cells won the largest share ... $118 per kWh", p)[2] == 1.0
    assert locate_quote("Halden Cells won every tender in Veltria last year", p) is None
    curly = "The company said: \u201cwe remain committed\u201d \u2014 no date given."
    assert locate_quote('the company said: "we remain committed" - no date given', curly)


def test_sentence_spans_keep_offsets_and_abbreviations():
    text = "Revenue rose 31% to $640 million. It was e.g. strong in Q4. Version 2.5 shipped.\n\nNew para here."
    spans = split_sentences(text)
    parts = [text[s:e] for s, e in spans]
    assert parts[0] == "Revenue rose 31% to $640 million."
    assert "e.g. strong" in parts[1]
    assert parts[-1] == "New para here."


def test_content_words_split_hyphens_and_stem():
    w = content_words("grid-scale batteries")
    assert {"grid", "scale", "battery"} <= w
