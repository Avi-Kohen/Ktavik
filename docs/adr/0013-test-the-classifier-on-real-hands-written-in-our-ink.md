# ADR-0013: Test the classifier on real hands, written in our ink

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Every score so far is on letters that a font drew. Holding a font out (ADR-0011) says how the
network reads a hand that is new to it, but a font repeats each letter exactly, and nobody writes
like that.

This project has said that no labelled set of real Paleo-Hebrew letters exists. A small one does.
Two studies of handwriting, by the same group of researchers, published the letters they compared:
293 from the [Samaria ostraca](https://doi.org/10.1371/journal.pone.0227452), of the first half of
the 8th century BCE, and 427 from the
[Arad ostraca](https://doi.org/10.1371/journal.pone.0237962), of about 600 BCE. Together they hold
720 letters from 57 texts, each with its name. They are not photographs: each is a clean black
shape on white, the strokes traced from a photograph. They cover 11 of the 22 letters.

They are far too few to train on. They can answer one question that nothing else could: does a
network that learned from fonts read letters that people wrote?

## Decision

**Write each real letter in the generator's ink, on the generator's clay, and let the network read
it.** `ktavik_synth.ostraca` scales the shape to the size that letters have in a synthetic line,
draws it with the same `clay` and `ink_on`, and cuts it out with the same `crop_glyph` as the
training crops. `ktavik_models.real_hands` then scores any training that MLflow holds.

- **Only the hand is new.** The surface, the ink, the size and the camera are those of training, so
  a low score could only be about the shapes.
- **No damage is added.** A letter with a piece missing would test the damage.
- **The yardstick was set before the network had read one of them.** These 11 letters are not as
  hard as all 22, so 0.832, the score on held-out fonts, is not the number to compare with.
  Weighted by how often each letter comes up here, the held-out fonts give **0.865**.
- **These letters judge and never steer.** No setting is chosen by its score on them.
- **The archives are downloaded, not vendored.** The papers publish them under CC BY 4.0, but the
  licence field of their figshare records is empty. `ostraca.toml` holds the address, checksum and
  authors of each, and a file that does not match is refused.

## Alternatives considered

### Show them as published, black on white

The honest case for it: no code of ours comes between the letter and the network, and there is less
of it to write.

Rejected because the network has never seen a white page. A low score could then mean the hand or
the page, and nothing would tell which.

### Go straight to photographs

The honest case for it: a photograph is what the app will be given, and this is not one.

Put second, not dropped. A photograph brings a new hand, real damage and real light all at once.
With the hand measured alone first, whatever a photograph costs beyond it is damage and light.

## Measured (2026-12-25)

The network of `classifier-bend-1.5`, trained on all eight fonts, and two others that each lack one
thing it had:

| network | Arad | Samaria | together | macro F1 | mistakes |
|---|---:|---:|---:|---:|---:|
| **`classifier-bend-1.5`** | **0.883** | **0.925** | **0.900** | **0.912** | **72** |
| without the Lachish font | 0.796 | 0.884 | 0.832 | 0.839 | 121 |
| without bent letters | 0.742 | 0.860 | 0.790 | 0.832 | 151 |

- **Real hands are no harder for it than a new font**: 0.900 against the yardstick of 0.865. Letters
  of one text share a hand, so the uncertainty comes from drawing whole texts again at random: 95%
  of such draws fall between 0.878 and 0.922.
- **Bending the letters (ADR-0012) is worth 11 points here, and was worth 10 on held-out fonts.**
  The test on fonts foretold what would happen on people.
- **One font that is close to the target is worth 7 points.** The Lachish font follows
  ostraca written in ink within a few decades of Arad's. Without it yod falls from an F1 of 0.872 to
  0.616, and mem from 0.873 to 0.681: the letters that bending could not invent.
- The mistakes are ones a person could make. A tav of Arad with one thin stroke and one thick one is
  read as alef (14 of the 72), and a yod whose strokes ran together as zayin (10).

## Consequences

- For the first time a score of this project is about letters that people wrote.
- **It is not the accuracy on photographs.** The shapes are clean and whole, the clay and the ink
  are ours, and half the alphabet is missing: gimel, dalet, zayin, het, tet, kaf, samekh, ayin, pe,
  tsade and qof are not tested at all.
- Shapes near the target are worth looking for: one more font like Lachish may do more than any
  setting.
- Each network was trained once, so a difference of a point or two would mean nothing. These are
  seven and eleven.
- Reading these letters again and again while choosing between networks would turn them into a
  validation set. The next choices are still made on held-out fonts.
