import pytest
import torch
from ktavik_models.scores import accuracy, confusion_matrix, f1_per_letter, macro_f1, score_table

TET, YOD = 8, 9


def test_rows_are_the_truth_and_columns_the_answers() -> None:
    confusion = confusion_matrix(torch.tensor([TET, TET, YOD]), torch.tensor([TET, YOD, YOD]))
    assert confusion.shape == (22, 22)
    assert confusion[TET, TET] == 1
    assert confusion[TET, YOD] == 1
    assert confusion[YOD, TET] == 0
    assert confusion.sum() == 3


def test_f1_weighs_precision_and_recall() -> None:
    # Of 4 tets, 2 are read as tet and 2 as yod; all 6 yods are read right. Every answer "tet" is
    # right but half the tets are missed: precision 1, recall 1/2. For yod it is 6/8 and 1.
    truth = torch.tensor([TET] * 4 + [YOD] * 6)
    predicted = torch.tensor([TET] * 2 + [YOD] * 8)
    f1 = f1_per_letter(confusion_matrix(truth, predicted))
    assert f1[TET].item() == pytest.approx(2 / 3)
    assert f1[YOD].item() == pytest.approx(6 / 7)


def test_a_letter_that_never_comes_up_scores_zero_rather_than_nan() -> None:
    f1 = f1_per_letter(confusion_matrix(torch.tensor([YOD]), torch.tensor([YOD])))
    assert f1[TET] == 0


def test_macro_f1_leaves_out_letters_that_have_no_crops() -> None:
    truth = torch.tensor([TET, YOD])
    assert macro_f1(confusion_matrix(truth, truth)) == 1


def test_macro_f1_sees_the_rare_letter_that_accuracy_hides() -> None:
    # Every letter once and yod 1,000 times more, with tet always read as yod.
    truth = torch.cat([torch.arange(22), torch.full((1000,), YOD)])
    predicted = torch.where(truth == TET, YOD, truth)
    confusion = confusion_matrix(truth, predicted)
    assert accuracy(confusion) > 0.999
    assert macro_f1(confusion) < 0.96


def test_the_table_names_the_commonest_mistake() -> None:
    truth = torch.tensor([TET, TET, TET, YOD])
    predicted = torch.tensor([YOD, YOD, 0, YOD])
    lines = score_table(confusion_matrix(truth, predicted)).splitlines()
    assert lines[1].split() == ["tet", "3", "0.000", "yod", "(2)"]
    assert lines[2].endswith("-")


def test_the_table_leaves_out_letters_that_have_no_crops() -> None:
    lines = score_table(confusion_matrix(torch.tensor([YOD]), torch.tensor([TET]))).splitlines()
    assert [line.split()[0] for line in lines[1:-1]] == ["yod"]
