# ADR-0012: Bend the training letters, as if other hands had written them

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The classifier reads 99.6% of the letters in fonts it trained on, and 73.1% in a font it never saw
(ADR-0011). A run holds some 150,000 training crops but only eight shapes of each letter, one for
each font: the generator turns a glyph by up to 4 degrees and scales it by up to 10%, and changes
nothing else about its shape. A real inscription is always a new hand.

## Decision

**Bend every training crop at random, differently in every epoch.** `ktavik_models.hands` leans the
letter, stretches its width and its height, and lets its strokes wobble smoothly. `bend` in a
training's config is the strength: at 1 a letter leans by up to 17 degrees and is stretched by up
to 25%, and the other strengths multiply those limits.

- **Only training crops are bent.** Validation and test stay as they were, so scores before and
  after can be compared.
- **Nothing is mirrored.** The rule is to bend a letter only as a hand could have written it.
- **The strength is 1.5**, `configs/classifier-bend-1.5.toml`.

## Alternatives considered

### Add fonts

The honest case for it: a new font is a real new shape, and bending only varies the old ones.

Rejected for now because there is almost nothing to add. Of the twenty-five fonts evaluated for
ADR-0004, one more draws the target script, and the evidence for its licence is doubtful.

### Bend in the generator, before the ink

The honest case for it: it is what really happens. A hand shapes the letter, and only then does the
ink spread or the chisel chip. Bending a finished crop bends the clay along with the letter.

Rejected for the classifier because each picture would be bent once and for all, and every change
of strength would mean making the whole run again. In training, one crop gives a new shape in every
epoch and the strength is one number. It is worth another look in Phase 3, where whole lines are
read and the letters of one line share one hand.

### Go straight to photographs

The honest case for it: they are the test that counts, and no bending replaces them.

Put second, as in ADR-0011: this costs a night of the graphics card, and labelling costs days.

## Measured (2026-12-25)

Each font held out in turn, the same 4,224 test crops for every strength, one training for each
font and strength:

| strength | macro F1 | accuracy | mistakes |
|---:|---:|---:|---:|
| 0 | 0.688 | 0.731 | 1,138 |
| 0.5 | 0.730 | 0.761 | 1,009 |
| 1 | 0.784 | 0.808 | 810 |
| **1.5** | **0.812** | **0.832** | **708** |
| 2 | 0.803 | 0.830 | 719 |

Strengths 0.5, 1 and 1.5 were tried first, and the best was the last of them. So 2 was run too, with
a rule set beforehand: it would replace 1.5 only by beating it by three points of accuracy, since a
smaller lead could be luck. It did not lead at all.

The gain is uneven. The Abjad font rose from 0.671 to 0.907, the Qumran scroll from 0.461 to 0.617
and Noto Sans from 0.817 to 0.932. The Lachish letters stayed where they were, 0.610 and 0.621:
their mem is built differently from the other seven, and at strength 1.5 none of its 40 crops was
read correctly. **Bending varies the proportions of a shape. It does not invent a new one.**

Trained on all eight fonts, the bent network reads those same fonts with macro F1 0.989 and accuracy
0.993, against 0.994 and 0.996 without bending: about 30 mistakes instead of 17.

## Consequences

- The network misreads 38% fewer letters in a hand that is new to it, and no new data had to be made.
- The price is about 13 more mistakes in 4,224 on fonts it knows. No real inscription is written in
  one of those, so it is worth paying.
- The network that reads the photographs is `classifier-bend-1.5`, trained on all eight fonts.
- What is left to gain is in shapes that no font has: real hands, or more fonts.
- The strength was chosen by the score it is reported with, so 0.832 flatters it a little. The truth
  set of photographs has had no part in any choice, and gives the final number.
- One training for each font and strength is a noisy measure. The Mesha font scored 0.895, 0.851
  and 0.891 at strengths 0.5, 1 and 1.5. Bending against not bending is a clear difference; 1.5
  against 1 or 2 is not.
- The crop is bent with everything in it: the clay, the noise and the edges of the letters next to
  it.
