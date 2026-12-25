# ADR-0015: Steer the generator by known letters on real sherds

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

The classifier reads almost nothing in the first real photographs, and in infrared the main cause is
the sherd: a real surface is several times as grainy as the clay the generator draws (ADR-0014). So
the clay is to be made rougher. How rough, and with what kind of roughness, will take several tries,
and each try needs a score.

Arad 16 cannot give it. It is a test, and a test that is looked at after every try is soon being
tuned to. Its score would then say how well the generator was fitted to one sherd, and nothing would
be left to say how the network reads a sherd that nobody fitted it to.

## Decision

**Roughness is drawn in code, over a wide range. Real sherds are kept for measuring it.** From clay as
smooth as today's to clay rougher than any we have measured, so that a real sherd falls somewhere
inside what the network has seen. This is known as domain randomization.

**The measure is letters that the network already knows, written on real sherds.**

- **Three bare parts of real ostraca**: Samaria 14 and 18, in black and white, and Arad 40, in
  colour. All three come from figures published under CC BY 4.0, and are vendored with their source,
  licence and checksum (`sherds.toml`). They hold no writing.
- **The 22 letters of the eight fonts the network trains on**, 176 in all, written on our clay and on
  each sherd. The letters and the ink are the same on all four, so what a sherd costs beyond our
  clay is the price of its surface. `ktavik_models.price` counts it letter by letter.
- **The ink darkens the sherd by half and lets it show through**, so the grain goes on under the
  letter as it does in a photograph. Half is close to what the generator's own ink does, 47%.
- **What counts as success is fixed now, before the generator is touched: on each of the three
  sherds, at most 10 points below our clay.** The same line that ADR-0014 drew for the photograph.
- **Then, and only then, Arad 16 is read again**, once.

A sherd that steers the work can no longer judge it. These three are not to be used as a final test,
and Arad 16 and Arad 18 are not to be added here.

## Alternatives considered

### Put patches of real sherds into the training images

The honest case for it: the roughness would be real, and not our idea of it.

Kept for later. Openly licensed photographs of ostraca are few, and a sherd that was trained on cannot
measure anything. If drawn roughness does not reach the line, patches can be added as a step of
their own, from sherds that are not among these three.

### Measure on the letters that are written on these sherds

The honest case for it: it is the real task.

It mixes the hand, the faded ink and the surface, so a better score would not say what improved.
The letters would also have to be boxed and labelled by hand first. Arad 16 already asks that
question, as the test.

### No development set: change the generator and read Arad 16

The honest case for it: the fastest, and it is the number we care about.

It spends the only test there is. After a few rounds its score would be the best of several tries.

## Measured (2026-12-26)

The network of `classifier-bend-1.5`, before any change to the generator:

| surface | read, of 176 | lost against our clay | change |
|---|---:|---:|---|
| our clay | 176 | | |
| Samaria 14 | 156 | 20 | 11 points down, give or take 5 |
| Samaria 18 | 93 | 83 | 47 points down, give or take 7 |
| Arad 40, in colour | 69 | 107 | 61 points down, give or take 7 |

All three miss the line, one of them barely. The fault found on Arad 16 is therefore not that
sherd's alone, and not only infrared's: the hardest surface here is an ordinary colour photograph.

## Consequences

- Every change to the generator's clay can be scored without touching a test.
- **It measures the surface and nothing else.** The letters are clean, whole and known, and the ink is
  darker than most real ink. Reaching the line will not mean that photographs can be read: faint ink
  and crowded letters come after, one at a time.
- **Three sherds are few.** Each picture has room for only about ten patches that do not overlap,
  so 176 letters on one sherd are not 176 independent looks at a surface. The margins above count
  letters, and are too narrow for a claim about sherds in general.
- The Samaria photographs are scans of an expedition's old negatives, so part of their grain may be
  the film's. A photograph brings its film or its sensor with it, so this is part of what the network
  has to read through, but it is not all clay.
- Fitting the generator to these three is possible too, only slower. That is what Arad 16 is kept for.
