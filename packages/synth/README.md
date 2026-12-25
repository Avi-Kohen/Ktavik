# ktavik-synth

Synthetic training-data generation for Paleo-Hebrew OCR.

No labelled corpus of Paleo-Hebrew inscriptions exists at the scale supervised
training requires — the entire known corpus is a few thousand items, most of them
a handful of words each. This package builds a corpus instead: it renders
public-domain Hebrew text in ancient scripts, jitters each glyph to imitate a
human hand, and applies a photorealistic degradation pipeline (ceramic, stone and
papyrus substrates, ink fading, erosion, cracks, lighting) so the output resembles
a field photograph of a real inscription rather than a clean render.

Every image is generated from a known string, so labels are exact and free.
Generation is fully seeded and reproducible.

## Real letters

`ktavik_synth.ostraca` writes real letters in the same ink on the same clay, to test a network on
hands that no font drew
([ADR-0013](../../docs/adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md)):

```
uv run python -m ktavik_synth.ostraca data/runs/ostraca-001
```

The shapes are not ours. They were traced and published, under CC BY 4.0, by

- Faigenbaum-Golovin, Shaus, Sober, Turkel, Piasetzky and Finkelstein,
  [Algorithmic handwriting analysis of the Samaria inscriptions illuminates bureaucratic apparatus
  in biblical Israel](https://doi.org/10.1371/journal.pone.0227452), PLOS ONE, 2020;
- Shaus, Gerber, Faigenbaum-Golovin, Sober, Piasetzky and Finkelstein,
  [Forensic document examination and algorithmic handwriting analysis of Judahite biblical period
  inscriptions reveal significant literacy level](https://doi.org/10.1371/journal.pone.0237962),
  PLOS ONE, 2020.

The archives are downloaded when the command runs, and checked against
`src/ktavik_synth/ostraca.toml`.
