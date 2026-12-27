import pytest
from evidroute.vietnamese import compact_notes


def test_comparison_adds_new_terms_in_rank_order():
    docs = ["Cam đỏ. Giá bán là 10.", "Cam đỏ.", "Xoài chín. Giá bán là 20."]
    spans = compact_notes("Giá bán cam và xoài?", docs)
    assert [s.source for s in spans] == [0, 2]
    assert [docs[s.source][s.start : s.end] for s in spans] == [docs[0], docs[2]]


def test_original_offsets_and_no_unnecessary_sources():
    docs = ["Bối cảnh. Màu vàng đậm. Chi tiết.", "Màu vàng nhạt."]
    (s,) = compact_notes("Màu vàng?", docs)
    assert docs[0][s.start : s.end] == "Màu vàng đậm."
    assert len(compact_notes("Màu và vàng?", docs)) == 1


@pytest.mark.parametrize("docs", [[], [""], [None], ["a"] * 6, ["a" * 16385], "text"])
def test_reject_bad_notes(docs):
    with pytest.raises(ValueError):
        compact_notes("Gì?", docs)
