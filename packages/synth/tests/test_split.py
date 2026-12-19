from collections import Counter, defaultdict

import pytest
from ktavik_synth.corpus import Verse, verses
from ktavik_synth.split import TEST_BOOKS, assign_splits

CORPUS = list(verses())


def test_test_books_are_test_and_nothing_else_is() -> None:
    splits = assign_splits(CORPUS)
    for verse in CORPUS:
        assert (splits[verse.id] == "test") == (verse.book in TEST_BOOKS), verse.id


def test_no_text_sits_in_two_sets() -> None:
    # 462 verses share their text with another verse; each such group must stay together.
    splits = assign_splits(CORPUS)
    sets_of = defaultdict(set)
    for verse in CORPUS:
        sets_of[verse.text].add(splits[verse.id])
    assert all(len(sets) == 1 for sets in sets_of.values())


def test_validation_takes_about_its_share() -> None:
    counts = Counter(assign_splits(CORPUS).values())
    share = counts["validation"] / (counts["train"] + counts["validation"])
    assert 0.04 < share < 0.06
    assert counts["test"] == 660


def test_assignment_does_not_depend_on_order() -> None:
    assert assign_splits(CORPUS) == assign_splits(list(reversed(CORPUS)))


def test_a_text_in_a_test_book_is_test_everywhere() -> None:
    shared = ("ויהי", "בימי")
    texts = [Verse("esther", 1, 1, shared), Verse("ruth", 1, 1, shared)]
    splits = assign_splits(texts, test_books=["esther"])
    assert splits == {"esther 1:1": "test", "ruth 1:1": "test"}


def test_unknown_test_book_is_refused() -> None:
    with pytest.raises(ValueError, match="maccabees"):
        assign_splits(CORPUS, test_books=["maccabees"])
