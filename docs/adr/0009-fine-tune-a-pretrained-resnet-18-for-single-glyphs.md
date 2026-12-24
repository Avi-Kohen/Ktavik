# ADR-0009: Fine-tune a pretrained ResNet-18 for single glyphs

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Phase 2 needs a small but real model: one that takes a 64×64 crop of a single letter and says
which of the 22 it is. It is the first model of the project, the one the vertical skeleton wraps,
and the first place where a number says how well synthetic training carries over to real
inscriptions.

What it learns from is `glyphs-002`: 165,963 crops cut from 10,000 synthetic lines. Letters are as
unequal there as in the Bible, 17,545 yods to train on and 838 tets. The blueprint, *Deep Aramaic*,
trained a ResNet-50 pretrained on ImageNet at 224×224, on 250,000 images, moving only its top 30
layers.

## Decision

- **The network is torchvision's ResNet-18, pretrained on ImageNet**, reading crops at 64×64. Its
  last layer, which answered with 1,000 kinds of object, is replaced by one that answers with 22
  letters.
- **Every layer is trained**, with a small learning rate, 1e-4. The pretrained weights are where
  training starts, and none of them is frozen.
- **The epoch kept is the one with the best macro F1 on validation**: the plain average of each
  letter's F1, in which tet counts as much as yod. The test crops are read once, by that epoch.
- **Balancing the letters is measured, not assumed.** Two configs differ in nothing but the
  sampler's switch, and are trained on the same crops with the same seed.

## Alternatives considered

### ResNet-50 at 224×224, as in Deep Aramaic

The honest case for it: it is the published recipe, and its result on real inscriptions is known.

Rejected because a 64×64 crop holds no more detail when it is stretched to 224×224, and the
stretching alone costs twelve times the computation, before the larger network is counted. A phone
has to run this kind of network later.

### ResNet-18 from random weights

The honest case for it: 165,963 crops may be enough, and nothing about dogs and cars would be
carried along.

Rejected because edges, strokes and curves are what the first pretrained layers already find, and
starting from them costs one 45 MB download. It stays the obvious comparison if anyone asks what
pretraining is worth.

### Training only the last layer, or only the top layers

The honest case for it: with a few hundred crops it would be the right choice, since eleven
million free weights would memorise them.

Rejected because there are 153,457 crops to train on, and a scratched letter in stone looks little
like a photograph of an object. Freezing also adds a number to choose, where to cut.

## Consequences

- The network has 11.2 million weights, about 45 MB. Whether that is small enough for the phone is
  decided when it is exported, not here.
- A small learning rate is part of the decision. A large one would destroy the pretrained weights
  in the first few hundred steps, and the training would still run and look merely mediocre.
- Scores on the test crops say how well the network reads **synthetic** letters from books it never
  saw. They say nothing yet about photographs of real inscriptions, which is what the truth set of
  Phase 2 is for.
- The rarest letter, tet, has 28 test crops. One mistake moves its recall by 3.6 points, so small
  differences between two trainings on one letter mean little.

## Measured (2026-12-24)

One training of each config, five epochs: macro F1 on the test crops is 0.994 balanced and 0.992
unbalanced. That is a distance of about eight crops in 4,224, too small to credit to balancing. Both
are so close to perfect that this test can no longer tell two networks apart: it holds out books,
but its eight fonts are the eight fonts of training. Balancing stays on, since it costs nothing,
and the question is open again on the first test the network can fail.
