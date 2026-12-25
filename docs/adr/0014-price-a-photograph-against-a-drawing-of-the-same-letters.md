# ADR-0014: Price a photograph against a drawing of the same letters

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The classifier reads 90.0% of 720 letters that people wrote (ADR-0013), but those were clean shapes
in our own ink. A photograph brings damage and light as well, and it is what the app will be given.
No labelled set of photographs of Paleo-Hebrew letters was found, so the truth set has to be made.

A score on a photograph alone would not say what it measures. If the network reads half of an
ostracon, that could be the scribe's hand, the faded ink or the museum's lamp.

[A paper on Arad ostracon 16](https://doi.org/10.1371/journal.pone.0178400), published under CC BY
4.0, shows the same sherd three times at one scale: an ordinary photograph, one in near infrared,
where carbon ink stays black, and the researchers' drawing of what they read.

## Decision

**Cut every letter out of all three, and compare the readings letter by letter.**

- **The labels are the researchers', not ours.** The drawing says where each letter stands, and the
  [published transcription](https://doi.org/10.5615/bullamerschoorie.378.0113) says which letter it
  is. Letters that the drawing leaves hollow, as conjecture, are left out, and so are two pairs of
  letters drawn as one shape. 118 letters remain, of 19 of the 22 classes.
- **The drawn letters are written in our ink on our clay**, as in ADR-0013, with their neighbours
  around them. The hand is then the same in all three views, so what a photograph costs beyond the
  drawing is damage and light.
- **A crop of a real photograph does not go through our camera.** The synthetic camera belongs to
  training; a photograph has already been through one.
- **The comparison is paired.** `ktavik_models.price` counts the letters read in the drawing and lost
  in the photograph, and those gained. One letter lost and one gained leave the accuracy unchanged,
  and are two things that happened.
- **What would count as much was fixed before the network had read one of these letters:**
  - The drawing should be read about as well as a font the network never saw. Weighted by how often
    each letter comes up here, that is **0.836**. Well below it, the fault is in how these letters
    were cut, and the photographs say nothing yet.
  - **A loss of 10 points or more from the drawing to the infrared photograph is a large gap**: the
    generator's damage is then too mild, and is rebuilt before Phase 3 reads whole lines. With 118
    letters, a smaller loss could be chance.
  - Always answering lamed, the most common letter here, is right **11%** of the time. A photograph
    read no better than that is not being read.
- **These letters judge and never steer**, as in ADR-0013.

## Alternatives considered

### Begin with a broad set of inscriptions

The honest case for it: one sherd has one scribe and one history of damage, and says little about
others.

Put second. Hundreds of letters have to be boxed by hand first, and a mistake in how that is done
would be found only after all of it.

### Box the letters by hand in a labelling tool

The honest case for it: it works for any photograph, with or without a drawing.

Kept for the inscriptions that have no open drawing, Arad 18 first. Here it would replace the
researchers' marks with our own.

### Use the USC archive

The honest case for it: the best photographs there are. They can be studied but not shown (ADR-0007),
so nobody could check these results by looking.

## Measured (2026-12-25)

The network of `classifier-bend-1.5`, trained on all eight fonts, read each of the 118 letters three
times:

| view | accuracy | what was fixed beforehand |
|---|---:|---|
| the drawing, in our ink on our clay | 0.653 | about 0.836 |
| infrared photograph | 0.093 | at most 10 points below the drawing |
| colour photograph | 0.034 | above 0.11, always answering lamed |

| from the drawing to | read in both | lost | gained | read in neither | change |
|---|---:|---:|---:|---:|---|
| infrared | 8 | 69 | 3 | 38 | 56 points down, give or take 10 |
| colour | 4 | 73 | 0 | 41 | 62 points down, give or take 9 |

**The network does not read photographs yet.** To most letters of both it answers samekh. A few
single experiments with the same network, each changing one thing, say why:

- **In infrared it is the sherd more than the ink.** The drawing's strokes, laid on a bare part of the
  real sherd and half as bright as it, are easy for a person to read. The network reads 0.169 of
  them, against 0.653 on our clay. Shown the bare sherd with no letter on it, it answers samekh 115
  times in 118. The sherd's fine grain varies by 7.7% of its brightness, and that of our clay by
  2.2%.
- **In colour it is the ink.** The same strokes on the bare sherd in colour are read as well as on our
  clay, 0.653. But the real ink is only 8% darker than the sherd around it, against 25% in infrared
  and 47% in the generator.
- **Grey is a small part of it.** The drawn letters turned grey are read at 0.627.

**The drawing missed its mark too, and the rule for that case was too narrow.** It said that the
fault would be in how the letters were cut. The boxes are where they should be. With the strokes of
their neighbours taken away the same letters are read at 0.737, so part of it is crowding: the boxes
of neighbouring letters overlap in 41% of the pairs here, and in 4% of the generator's. The rest is
probably the hand itself. Neither comes near explaining a loss of 56 points.

These experiments were run once, outside the repository. The step that changes the generator brings
them in, to measure the change with.

## Consequences

- **The generator's surface is rebuilt before Phase 3**, as was fixed beforehand: rougher clay, fainter
  ink, letters closer together. Arad 16 judges the result and is not what it is tuned on.
- The run can be made again from the repository alone: the three pictures are vendored, with
  checksums of their pixels.
- **One sherd, one scribe.** A score here is about Arad 16 and not about photographs in general.
- The drawing was made from the infrared photograph, by people who knew the language and guessed at
  words. No photograph should be expected to reach the drawing's score.
- The colour photograph hides most of the letters from people too. A low score there is about the
  photograph as much as the network.
- The figure is small: a letter is about 30 pixels high, where the network was trained on letters of
  about 36.
