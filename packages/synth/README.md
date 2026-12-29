# ktavik-synth

Synthetic training-data generation for Paleo-Hebrew OCR.

No labelled corpus of Paleo-Hebrew inscriptions exists at the scale supervised
training requires — the entire known corpus is a few thousand items, most of them
a handful of words each. This package builds a corpus instead: it renders
public-domain Hebrew text in ancient scripts, jitters each glyph to imitate a
human hand, and applies a photorealistic degradation pipeline (ink on clay, letters
carved in stone, fading, erosion, cracks, lighting) so the output resembles a field
photograph of a real inscription rather than a clean render.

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

`ktavik_synth.photographs` cuts the letters of a real inscription out of photographs of it, and out of
its researchers' drawing, so that a network can be asked about the same letter with the damage and
without
([ADR-0014](../../docs/adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md)):

```
uv run python -m ktavik_synth.photographs data/runs/arad-16-001
```

The pictures are vendored in `src/ktavik_synth/photographs/`, cut from a figure of

- Faigenbaum-Golovin, Mendel-Geberovich, Shaus, Sober, Cordonsky, Levin, Moinester, Sass, Turkel,
  Piasetzky and Finkelstein, [Multispectral imaging reveals biblical-period inscription unnoticed for
  half a century](https://doi.org/10.1371/journal.pone.0178400), PLOS ONE, 2017, CC BY 4.0.

## Rough clay

A run's config can set `roughest`, the strongest grain its clay may have. Each line then draws a
strength of its own, from smooth up to it
([ADR-0016](../../docs/adr/0016-draw-the-clay-as-grainy-as-real-sherds.md)):

```
uv run python -m ktavik_synth.glyphs configs/glyphs-003.toml
```

## Real sherds

`ktavik_synth.sherds` writes the letters of our fonts on bare parts of real sherds, to measure how
rough a surface a network can read on
([ADR-0015](../../docs/adr/0015-steer-the-generator-by-known-letters-on-real-sherds.md)):

```
uv run python -m ktavik_synth.sherds data/runs/sherds-001
```

The pictures are vendored in `src/ktavik_synth/sherds/`. Samaria 14 and 18 are cut from a figure of
the first paper under *Real letters*, and Arad 40 from a figure of the second, where the image is by
courtesy of Yana Gerber and the Israel Antiquities Authority. Both papers are CC BY 4.0.
