import math

import pytest
from evidroute import PassageIndex
from evidroute.passages import split_passages


def test_long_document_can_be_rescued_and_previous_sentence_retained():
    docs = ["Giá vé không đổi."] * 6 + [
        "Tin cũ. Vé tháng 20 đồng. Giá này áp dụng năm nay. Mở thứ hai. Thêm thông báo. Bán ở ga."
    ]
    index = PassageIndex(docs)
    scores = [0.6] * 6 + [0.55]
    sentences = [0.1] * len(index.spans)
    sentences[8] = 0.99
    result = index.rank("Giá này áp dụng năm nay", scores, sentences)
    snippets = index.extract(result, [12] * 6 + [300])
    texts = [docs[s.source][s.start : s.end] for s in snippets]
    assert all(v.source == 6 for v in snippets)
    assert "Vé tháng 20 đồng." in texts
    assert "Giá này áp dụng năm nay." in texts
    assert len(texts) <= 4
    assert result.support([1, 6]) == result.support([6, 1])


def test_preserves_exact_offsets():
    text = "  Ga St. Johns.\nMở lúc 8 giờ.  "
    assert [text[s.start : s.end] for s in split_passages([text])] == [
        "Ga St. Johns.",
        "Mở lúc 8 giờ.",
    ]


def test_ties_and_invalid_inputs():
    p = PassageIndex(["A", "B"])
    r = p.rank("C", [0.4, 0.4], [0.3, 0.3])
    assert [s.source for s in p.extract(r, [1, 1])] == [0, 1]
    for ids in [[], [1], [0, 0], [0, -1], [0, 2], [True, 0]]:
        with pytest.raises(ValueError):
            r.support(ids)
    for d in [[math.nan, 0.0], [2.0, 0.0], [1.0]]:
        with pytest.raises(ValueError):
            p.rank("C", d, [0.0, 0.0])
    with pytest.raises(ValueError):
        p.extract(r, [2, 0])
    with pytest.raises(ValueError):
        PassageIndex([" "])


def test_equal_shape_does_not_imply_matching_index():
    first = PassageIndex(["Price", "Date"])
    second = PassageIndex(["Date", "Price"])
    rank = first.rank("Price", [1, 0], [1, 0])
    with pytest.raises(ValueError, match="index mismatch"):
        second.extract(rank, [1, 1])


def test_ranking_cannot_be_reused_on_rebuilt_corpus():
    corpus = ["A", "B"]
    original = PassageIndex(corpus)
    result = original.rank("A", [1, 0], [1, 0])
    corpus.reverse()
    with pytest.raises(AttributeError):
        original.passages = tuple(corpus)
    assert original.passages == ("A", "B")
    with pytest.raises(ValueError, match="index mismatch"):
        PassageIndex(["A", "B"]).extract(result, [1, 1])
