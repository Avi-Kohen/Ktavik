# ADR-0016: Draw the clay as grainy as real sherds

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

The classifier reads every letter it knows on the generator's clay, and as few as 69 of 176 on a real
sherd (ADR-0015). That ADR settled that roughness is drawn in code over a wide range, and fixed the
line to reach. It left open what kind of roughness, and how much.

The three sherds show three kinds: a dense grain of light and dark, brighter and darker specks, and
scratches with pits. Each was sketched on our clay by itself, and the network of `classifier-bend-1.5`
read the same 176 letters:

| added to our clay | read, of 176 |
|---|---:|
| nothing | 176 |
| specks only | 175 |
| scratches and pits only | 170 |
| grain of 10% | 171 |
| grain of 15% | 138 |
| grain of 20% | 50 |
| grain of 30% | 12 |

Strong grain alone brings the failure of the real sherds, down to the same mistake: nearly every
letter is read as samekh. Grain here is how far a pixel typically strays from the brightness around
it. Measured the same way, our clay has 3%, Samaria 14 has 11%, Arad 40 17% and Samaria 18 20%, and
the roughest patches of Samaria 18 about 26%.

## Decision

**Only grain is added, from none up to 30%, and each image draws its own strength.**

- **One kind at a time.** Whatever the next training gains is then the grain's doing. Specks and
  scratches wait until a sherd misses the line without them.
- **The top is above the roughest patch measured**, and the letters can still be read by a person. At
  45% they hardly can, and a label that nobody could have read teaches the network to guess.
- **The strength is drawn once for an image, not for every pixel.** Drawn for every pixel it would
  average out, and every image would come out at about 17%: no smooth sherds and no rough ones.
- **The grain has lumps of four widths**, 1, 2, 4 and 8 pixels, equally strong. That falls between the
  three sherds in how the grain is shared between fine and coarse.
- **It is a setting of the run, `roughest`, and 0 unless a run asks for it.** Earlier runs are drawn as
  before. The clay that our letters are measured on stays smooth too, so the line does not move with
  the generator.
- **The grain draws from an RNG of its own.** `glyphs-003` therefore holds the letters, the ink and the
  damage of `glyphs-002`, crop for crop, and differs in the clay alone.

## Alternatives considered

### Grain and specks, or a mix of all three

The honest case for it: it looks more like a real sherd.

A better score would not say which of them helped, and the measurements above give the others little
to explain.

### Up to 20%, the average of the roughest sherd

The honest case for it: every image stays easy to read. But the rougher patches of Samaria 18 would
fall outside the training, and so would any sherd rougher than these three.

### One fixed strength

The honest case for it: simpler, and easy to set to the sherds' average. The network would learn that
one surface, and a smoother or rougher sherd would be new to it again.

## Measured (2026-12-29)

`classifier-rough-0.3` differs from `classifier-bend-1.5` in the clay of its training crops alone.

On the development set, of 176 letters:

| surface | trained on smooth clay | on rough clay | the line |
|---|---:|---:|---:|
| our clay | 176 | 176 | |
| Samaria 14 | 156 | 176 | 159 |
| Samaria 18 | 93 | 168 | 159 |
| Arad 40, in colour | 69 | 174 | 159 |

**All three pass, and not by luck.** Both trainings were repeated twice with another seed, which draws
other starting weights and another order of the letters. The three networks of each kind read:

| surface | trained on smooth clay | on rough clay |
|---|---:|---:|
| our clay | 176, 176, 176 | 176, 176, 176 |
| Samaria 14 | 156, 158, 162 | 176, 175, 176 |
| Samaria 18 | 93, 93, 106 | 168, 167, 173 |
| Arad 40, in colour | 69, 53, 94 | 174, 173, 175 |

The worst network trained on rough clay beats the best one trained on smooth clay on every sherd, by
13, 61 and 79 letters. It is also steadier: on Arad 40 the smooth ones are 41 letters apart, and the
rough ones 2. A network that never met grain reads it by accident.

Then Arad 16 was read, once, by the first network of each kind:

| view | trained on smooth clay | on rough clay |
|---|---:|---:|
| the drawing, in our ink on our clay | 0.653 | 0.669 |
| infrared photograph | 0.093 | 0.220 |
| colour photograph | 0.034 | 0.195 |

| from the drawing to | read in both | lost | gained | read in neither | change |
|---|---:|---:|---:|---:|---|
| infrared | 21 | 58 | 5 | 34 | 45 points down, give or take 10 |
| colour | 15 | 64 | 8 | 31 | 47 points down, give or take 11 |

- **The photographs are read better, and still badly.** Always answering lamed, the most common letter
  here, would score 0.110. Both were below that, and are now at about twice it. The line of ADR-0014,
  at most 10 points below the drawing, is far off.
- **The colour photograph gained more than ADR-0014 leads one to expect.** It found that the surface
  was no obstacle there, and only the faint ink was. Training on grain may help with faint strokes
  too. That is a guess, and nothing here tests it.
- **It no longer answers samekh to nearly everything**: 14 times in the 118 infrared letters.
- **Real hands on our clay are read as before**: 0.893 of the 720 letters, against 0.900. That is five
  letters, well inside the margin of ADR-0013.

## Consequences

- **Under dark ink, the surface no longer stops the network. Ink is next, then crowding**, one at a
  time, as ADR-0014 lists them. In Arad 16 the ink is 25% darker than the sherd in infrared and 8%
  in colour, and 47% in the generator.
- **The development set has little left to say about surfaces.** Its letters are clean, whole and
  known, in dark ink. Faint ink needs a measure of its own, with its line fixed before the work.
- The widths of the lumps and the top of the range were set by looking at the same three sherds that
  the score is taken on. The score on them is therefore on the kind side; Arad 16 was not looked at.
- **Arad 16 has now been read by two networks.** Every reading spends a little of it, so it is read
  once for each change to the generator, and never to choose between settings.
- **On Arad 16 and on the real hands there is still one network of each kind**, so their scores carry
  a chance that was not measured. The sherds show that it can be large.
- A network's seed is not chosen by its score. `classifier-rough-0.3`, the first one trained, stays the
  one that goes on.
