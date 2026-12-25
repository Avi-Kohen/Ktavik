"""Score a classifier letter by letter.

Accuracy alone hides the rare letters: yod is one crop in nine and tet one in 180, so a network
that never once says "tet" still reads 99.4% of the crops right. F1 is computed for each letter
from the confusion matrix, and their plain average, macro F1, counts tet as much as yod.
"""

import torch
from ktavik_synth.glyphs import LETTERS, letter_name
from torch import Tensor


def confusion_matrix(truth: Tensor, predicted: Tensor) -> Tensor:
    """Row t, column p: how many crops of letter t the network read as letter p."""
    n = len(LETTERS)
    return torch.bincount(truth * n + predicted, minlength=n * n).reshape(n, n)


def f1_per_letter(confusion: Tensor) -> Tensor:
    """For each letter, one number from 0 to 1 for the two ways to fail it.

    Precision falls when other letters are read as this one, recall when this one is read as
    others, and F1, their harmonic mean, is high only when both are. A letter that is neither
    there nor ever answered scores 0.
    """
    right = confusion.diagonal()
    # 2 * right / (crops of the letter + answers of the letter) is that mean, simplified.
    return 2 * right / (confusion.sum(dim=1) + confusion.sum(dim=0)).clamp(min=1)


def accuracy(confusion: Tensor) -> float:
    return float(confusion.diagonal().sum() / confusion.sum())


def macro_f1(confusion: Tensor) -> float:
    """The average F1 of the letters that have crops, each letter counting the same."""
    return float(f1_per_letter(confusion)[confusion.sum(dim=1) > 0].mean())


def score_table(confusion: Tensor) -> str:
    """Each letter's crops, its F1, and the letter it is most often mistaken for.

    Letters that have no crops are left out: nothing was asked about them.
    """
    lines = [f"{'letter':<8}{'crops':>8}{'F1':>8}  mistaken for"]
    f1 = f1_per_letter(confusion).tolist()
    for i, letter in enumerate(LETTERS):
        crops = int(confusion[i].sum())
        if crops == 0:
            continue
        mistakes = confusion[i].clone()
        mistakes[i] = 0
        count, worst = (int(n) for n in mistakes.max(dim=0))
        mistaken = f"{letter_name(LETTERS[worst])} ({count})" if count else "-"
        lines.append(f"{letter_name(letter):<8}{crops:>8}{f1[i]:>8.3f}  {mistaken}")
    lines.append(f"macro F1 {macro_f1(confusion):.3f}, accuracy {accuracy(confusion):.3f}")
    return "\n".join(lines)
