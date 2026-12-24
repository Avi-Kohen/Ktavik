# ADR-0011: Judge the classifier on fonts it never saw

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

The glyph classifier of ADR-0009 reaches a macro F1 of 0.994 on its test crops, balanced or not.
That test holds out whole books (ADR-0006), so its text is new, but its eight fonts are the eight
fonts of training. It asks whether the network still knows shapes it has already seen, and the
answer is so close to perfect that it cannot tell a better network from a worse one.

A real inscription is written by a hand that no font copies exactly. The truth set of photographed
inscriptions will measure that directly, but it has to be collected and labelled by hand, and
nothing yet said what to expect from it.

## Decision

`ktavik_models.held_out` repeats a training once for each font of the run. The font is left out of
the training crops and of the validation crops that choose the epoch, and the network is tested on
that font alone. The eight confusion matrices are added together, so the final score covers exactly
the 4,224 crops of the plain test, each read by a network that never saw its font.

**From here on, a change to the training data or to the network is judged by this score**, and the
plain test only checks that nothing broke.

## Alternatives considered

### Hold out one font

The honest case for it: one training of ten minutes instead of eight, short enough to repeat after
every change.

Rejected because the answer depends on which font is chosen: accuracy runs from 0.46 to 0.92
between them.

### Go straight to the truth set

The honest case for it: it is the number that matters, and a font is still a clean drawing.

Put second, not rejected. Labelling hundreds of crops by hand is the longest work of Phase 2, and
it is better spent on a network whose known weakness has been dealt with first.

## Measured (2026-12-24)

`configs/classifier-balanced.toml`, about an hour on an RTX 5070:

| test | macro F1 | accuracy |
|---|---:|---:|
| fonts seen in training | 0.994 | 0.996 |
| fonts never seen | **0.688** | **0.731** |

The hardest are the two hands written in ink with a pen, the Qumran scroll (accuracy 0.461) and the
Lachish letters (0.610). The easiest is the Gezer calendar (0.923). Validation, on the seven known
fonts, stayed at 0.99 in all eight trainings: nothing inside a training warns of the fall.

## Consequences

- There is now a score with room to improve, and a way to prove that a change helped.
- One answer costs eight trainings, about an hour.
- Eight fonts are few. A font that resembles another is easier than any real hand, and a score per
  font rests on 360 to 656 crops.
- A score that is used again and again to choose between networks slowly stops being a test.
  The truth set stays out of those choices, for the final number.
