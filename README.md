# Ktavik

Reading Paleo-Hebrew inscriptions from photographs — an OCR system for the ancient
Hebrew script, and the Android application that puts it in your hand at the dig site.

**Documentation:** <https://avi-kohen.github.io/Ktavik/>

> **Status:** Phase 2 of 6 is in progress. A first model, trained only on synthetic images,
> reads single letters: **90.0% of 720 letters that people wrote on ostraca 2,600 to 2,800
> years ago**, traced by researchers and shown to it in synthetic ink. It does not read
> photographs yet: on the first one, 9%. See [Status](#status) for exactly what runs today.

---

## The problem

Paleo-Hebrew is the script the Hebrew Bible was originally written in — the alphabet of
the Siloam inscription, the Arad ostraca and the Lachish letters, in use until roughly
the sixth century BCE. It is not a different language. It is the same Hebrew in a
different alphabet, and modern readers cannot read it because they cannot read the
letterforms.

Recognising it from a photograph is hard for reasons that have nothing to do with
language:

- Inscriptions survive on broken pottery, worn stone and faded papyrus. Strokes are
  eroded, cracked, or lost entirely.
- Spacing is irregular and glyph boundaries are frequently absent, so the line cannot
  simply be cut into letters and classified one at a time.
- **There is almost no labelled data.** The entire known corpus is a few thousand items,
  most of them a handful of words, and the only labelled set of letters found so far holds
  720, of 11 of the 22 kinds. Ordinary supervised training is not an option.

## What is actually hard here — and what is not

The pipeline splits into three stages of wildly different difficulty. Being precise
about this matters, because the project is easy to oversell:

| Stage | Difficulty | How it is solved |
|---|---|---|
| **Recognition** — image to glyph sequence | **Very hard** | Computer vision, deep learning |
| Transliteration — Paleo to modern square script | Trivial | A 22-to-22 lookup table |
| Translation — Hebrew to English | Largely solved | Existing NMT / LLM APIs |

Roughly ninety percent of the engineering lives in the first row. Ktavik is a computer
vision project that ends in a translation, not a translation system.

## The approach

Since there is no labelled corpus to train on, **the synthetic data generator is the centre of the
project**, not a preprocessing step. It renders public-domain Hebrew text in ancient
scripts, perturbs every glyph to imitate a human hand, and applies a photorealistic
degradation pipeline — ceramic and stone substrates, ink fading, erosion, cracks,
lighting — so that the output resembles a field photograph rather than a clean render.
Every image is generated from a known string, so labels are exact and free.

The methodological blueprint is
[Deep Aramaic](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0299297)
(PLOS One, 2024), which reached 95% on real eighth-century BCE inscriptions using
250k synthetic glyph images. Ktavik extends it in four directions:

- **line-level** end-to-end recognition rather than isolated glyph classification
- **real field photographs** rather than clean white-on-black renders
- **a diverse evaluation set** across multiple inscriptions rather than one
- **on-device deployment with a continuous improvement loop** rather than a model in a lab

That last point is the one that matters most. Accuracy is a number; the system around
the model — data versioning, experiment tracking, an evaluation gate in CI, retraining
driven by user corrections — is the engineering.

## Status

Honest accounting of what exists today.

| | |
|---|---|
| ✅ **Phase 0 — foundations** | Reproducible environment, quality gates, CI, branch protection, first ADRs |
| ✅ **Phase 1 — synthetic data generator** | Fonts and text corpus verified on load; lines rendered with per-glyph jitter, each image reproducible from its seed; ink on clay and letters carved in stone, with damage that marks a lost letter as unreadable; a camera for training-time augmentation; runs generated in parallel with a train, validation and test split; samples set beside photographs of real inscriptions |
| 🔄 **Phase 2 — glyph classifier + real evaluation set** | A ResNet-18 that reads single letters, tested on fonts it never saw, on 720 real letters and on the first photographs; every training recorded in MLflow. Still to come: a generator whose clay is as rough as a real sherd, more photographs, and Tesseract and Google Vision on the same letters |
| ⬜ Phase 2.5 — vertical skeleton, first end-to-end demo | |
| ⬜ Phase 3 — line-level detection and recognition | |
| ⬜ Phase 4 — inference service and MLOps | |
| ⬜ Phase 5 — Android application | |
| ⬜ Phase 6 — active learning loop and release | |

**What runs today:** a generator of synthetic inscriptions, and a classifier of single
letters trained on what it draws. Around them are a reproducible environment pinned by
`uv.lock`, ruff and mypy in strict mode, pytest, pre-commit hooks across three git stages,
and a CI workflow that gates every pull request.

### What the model reads

Below are letters from the Arad and Samaria ostraca, in a column for each, alef on the right.
Under each is the network's answer: green where it is right, red where it is not. The letters
are drawn at random, not chosen.

![Eleven columns of six real Paleo-Hebrew letters in ink on clay, each with the network's answer under it in the modern Hebrew script, most of them right](docs/assets/real-hands.png)

It learned from eight fonts and has never seen a letter that a person wrote. What helped most
was bending every training letter, as if another hand had written it:

| tested on | without bending | with bending |
|---|---:|---:|
| fonts it trained on | 99.6% | 99.3% |
| fonts it never saw | 73.1% | 83.2% |
| **720 real letters** | **79.0%** | **90.0%** |

What this is not: the accuracy on photographs. Researchers traced these letters clean and
whole, the ink and the clay are synthetic, and only 11 of the 22 letters are among them.

**On photographs it still fails, and one reason is out of the way.** One ostracon, Arad 16, was
published as a drawing, an infrared photograph and a colour photograph of the same letters. Real
sherds are several times as grainy as the clay the network learned on, and it answered "samekh" even
where there was no letter at all. So the generator now draws clay as grainy as theirs:

| of the same letters, read right | trained on smooth clay | on rough clay |
|---|---:|---:|
| known letters on three real sherds | 89%, 53%, 39% | 100%, 95%, 99% |
| Arad 16, infrared photograph | 9% | 22% |
| Arad 16, colour photograph | 3% | 19% |
| Arad 16, the researchers' drawing | 65% | 67% |

Under dark ink the surface no longer stops it. Real ink is far fainter, and that comes next.

The [models package](packages/models/README.md) has the full results,
[ADR-0013](docs/adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md),
[ADR-0014](docs/adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md) and
[ADR-0016](docs/adr/0016-draw-the-clay-as-grainy-as-real-sherds.md) the reasoning.

### What the generator draws

The generator's first module loads its fonts through a
[manifest](packages/synth/src/ktavik_synth/fonts.toml) and refuses any font whose checksum,
or whose coverage of the 22 letters, does not match what the manifest records. These are the
ten fonts it accepts, alef to tav, right to left:

![The ten fonts in use, one row each, with the 22 letters from alef on the right to tav on the left](docs/assets/font-specimen.png)

The text comes from the [Unicode/XML Leningrad Codex](packages/synth/src/ktavik_synth/corpus/README.md),
loaded the same way: every book checked against a manifest, and its 23,213 verses reduced to
the 22 consonants. The renderer cuts lines of one to eight words from them and draws each glyph
on its own, right to left. Below is Numbers 6:24, the priestly blessing, which survives in
Paleo-Hebrew script on the Ketef Hinnom silver amulets. It is set in the eight core fonts, with
the three word dividers the generator draws in turn: a dot, a short stroke, and a plain gap.

![Numbers 6:24 in the eight core fonts, one row each, right to left, with a dot, a stroke or a gap between words](docs/assets/line-sample.png)

Degradation starts with ink on clay, the way the ostraca of Lachish, Arad and Samaria were
written. The clay is procedural, generated from each image's seed: uneven firing, fine grain
and grit. The ink bleeds at its edges and thins in patches. The same verse, with per-glyph
jitter, in four fonts:

![Numbers 6:24 in four fonts as dark ink on procedurally generated clay, with jittered glyphs](docs/assets/ostracon-sample.png)

Carved letters have no colour of their own, as on the Siloam inscription or the Gezer calendar:
they show only as light and shadow in their grooves. The renderer turns each line into a height
map, lights it by Lambert's law from a direction drawn for each image, and lays it on
procedural limestone. A raking light picks out every groove; a high one nearly hides them.

![Numbers 6:24 in four fonts carved into procedurally generated stone, each row lit from a different direction](docs/assets/carved-sample.png)

The test of all of it is a real inscription. Below, each row sets a photograph of one beside a
sample from `run-001` written the same way: ink with ink, carving with carving. The photographs
are openly licensed, cropped to one line of writing, and
[listed with their sources and checksums](docs/figures/real/photos.toml); the samples are drawn
again from the run's seed and their index (ADR-0007). The gap is plain to see. Real ink is
fainter and patchier than ours, and runs into the grain of the clay; real carving is shallow and
uneven, crossed by scratches and wear, where ours is deep, even and lit like a relief. That gap
is what comes next in Phase 2, on letters cut from photographs.

![Four rows, each a photograph of a Paleo-Hebrew inscription on the left and a synthetic sample written the same way on the right: two in ink on pottery, two carved in limestone](docs/assets/synthetic-vs-real.png)

## Architecture

```
Android app (Kotlin · Compose · CameraX)
  ├── fast path:     on-device LiteRT, detector + small CRNN, works offline
  ├── accurate path: cloud, full model + LLM translation
  └── user correction UI ──┐
                           ▼
Inference service (FastAPI · ONNX Runtime · Docker)
  detection → recognition → transliteration → translation
                           │ corrections + uncertainty samples
                           ▼
Active learning loop
  labeling queue → retrain → eval gate → canary → deploy
                           │
                           ▼
Training pipeline (PyTorch) ← synthetic data generator
  MLflow · DVC · model registry
```

### Repository layout

```
packages/synth/      synthetic data generator
packages/models/     training, evaluation, ONNX export
packages/api/        inference service                      (Phase 4)
packages/pipeline/   active-learning orchestration          (Phase 6)
packages/android/    the application                        (Phase 5)
docs/adr/            architecture decision records
```

## Running it

Requires [uv](https://docs.astral.sh/uv/). Python is installed and pinned automatically.

```bash
git clone https://github.com/Avi-Kohen/Ktavik.git
cd Ktavik
uv sync
```

That is the whole setup. To run the checks:

```bash
uv run ruff check .
uv run mypy
uv run pytest
```

To regenerate the font specimen above:

```bash
uv run python -m ktavik_synth.specimen docs/assets/font-specimen.png
```

To regenerate the line sample above:

```bash
uv run python -m ktavik_synth.render docs/assets/line-sample.png
```

To regenerate the ink-on-clay and carved samples:

```bash
uv run python -m ktavik_synth.degrade docs/assets/ostracon-sample.png
uv run python -m ktavik_synth.degrade --technique carving docs/assets/carved-sample.png
```

To crop the photographs from their originals on Wikimedia Commons, once, and then draw the
comparison figure above:

```bash
uv run python -m ktavik_synth.figure vendor
uv run python -m ktavik_synth.figure draw
```

`vendor --check` confirms, pixel for pixel, that the crops in the repository are the crops of
the originals the manifest names.

To generate a run of samples, from a clean checkout so that its `run.json` can name the commit:

```bash
uv run python -m ktavik_synth.generate configs/run-001.toml
```

It writes `data/runs/run-001/`: the images, a `labels.jsonl` manifest with each sample's label,
verse, set, font and seed, and a `run.json` recording the commit, library versions and manifest
checksums. Runs are versioned with [DVC](https://dvc.org), not git; each clone points DVC at
its own storage, then fetches with `uv run dvc pull`. A run can also be drawn again from its
commit and config: on the same platform byte for byte, on another pixel for pixel (two zlib
builds can compress the same PNG differently). DVC's store is a cache, not the only copy.

The first run, `run-001`, holds 10,000 samples: 9,230 train, 499 validation and 271 test,
736 MB in all. 1.4% of its letters are marked unreadable. Two of its images, drawn again on
Linux from their seed and index, match the Windows originals pixel for pixel.

To train the classifier, test it on real letters and draw the picture of what it reads:

```bash
uv run python -m ktavik_synth.glyphs configs/glyphs-002.toml
uv run python -m ktavik_models.train configs/classifier-bend-1.5.toml
uv run python -m ktavik_synth.ostraca data/runs/ostraca-001
uv run python -m ktavik_models.real_hands classifier-bend-1.5 data/runs/ostraca-001
uv run python -m ktavik_models.readings classifier-bend-1.5 data/runs/ostraca-001 docs/assets/real-hands.png
```

To read the same letters in a drawing and in photographs, and count what each photograph cost:

```bash
uv run python -m ktavik_synth.photographs data/runs/arad-16-001
uv run python -m ktavik_models.price classifier-bend-1.5 data/runs/arad-16-001
```

To install the git hooks, once per clone:

```bash
uv run pre-commit install
```

## Decisions

Significant decisions are recorded as ADRs — context, decision, alternatives considered,
and consequences including the costs.

- [ADR-0001 — Monorepo with a uv workspace](docs/adr/0001-monorepo-with-uv-workspace.md)
- [ADR-0002 — CRNN + CTC for recognition, before TrOCR](docs/adr/0002-crnn-ctc-before-trocr.md)
- [ADR-0003 — Zensical for the documentation site](docs/adr/0003-zensical-for-the-documentation-site.md)
- [ADR-0004 — Vendor the fonts in the repository](docs/adr/0004-vendor-the-fonts-in-the-repository.md)
- [ADR-0005 — Vendor the UXLC text corpus](docs/adr/0005-vendor-the-uxlc-text-corpus.md)
- [ADR-0006 — Split by verse groups, and hold out whole books](docs/adr/0006-split-by-verse-groups-and-held-out-books.md)
- [ADR-0007 — Publish openly licensed photographs, evaluate on the USC archive](docs/adr/0007-publish-openly-licensed-photographs-evaluate-on-the-usc-archive.md)
- [ADR-0008 — PyTorch with CUDA on Windows, and for the CPU elsewhere](docs/adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md)
- [ADR-0009 — Fine-tune a pretrained ResNet-18 for single glyphs](docs/adr/0009-fine-tune-a-pretrained-resnet-18-for-single-glyphs.md)
- [ADR-0010 — Track experiments with a local MLflow](docs/adr/0010-track-experiments-with-a-local-mlflow.md)
- [ADR-0011 — Judge the classifier on fonts it never saw](docs/adr/0011-judge-the-classifier-on-fonts-it-never-saw.md)
- [ADR-0012 — Bend the training letters, as if other hands had written them](docs/adr/0012-bend-the-training-letters-as-if-other-hands-had-written-them.md)
- [ADR-0013 — Test the classifier on real hands, written in our ink](docs/adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md)
- [ADR-0014 — Price a photograph against a drawing of the same letters](docs/adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md)
- [ADR-0015 — Steer the generator by known letters on real sherds](docs/adr/0015-steer-the-generator-by-known-letters-on-real-sherds.md)
- [ADR-0016 — Draw the clay as grainy as real sherds](docs/adr/0016-draw-the-clay-as-grainy-as-real-sherds.md)

## Roadmap

Next is the rest of Phase 2. The first letters cut from photographs showed that the generator's
clay is too smooth, so it is made rougher first. The real evaluation set then grows from one
ostracon to several inscriptions.

Phase 2 also measures the incumbents: Tesseract and Google Vision are run against the
same evaluation set and their error rates recorded. No off-the-shelf Paleo-Hebrew model
exists — available Hebrew models target the modern square script, a different sign
system — and quantifying that gap is what turns this from an exercise into a
demonstrated need.

The first thing you will be able to run end to end is the
[vertical skeleton](#status) at Phase 2.5: photograph a glyph, get a transliteration and
a translation, on a real device.

## References

- [Deep Aramaic — PLOS One, 2024](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0299297) · [arXiv](https://arxiv.org/abs/2310.07310)
- [A Review of Computational Approaches to Epigraphy](https://arxiv.org/pdf/2406.06570)
- [InscriptiFact, in the USC Digital Library](https://digitallibrary.usc.edu/Archive/InscriptiFact----an-image-database-of-inscriptions-and-artifacts-2A3BF1OL6PW) — image archive, study use only
- [Wikimedia Commons — Ancient Hebrew inscriptions](https://commons.wikimedia.org/wiki/Category:Ancient_Hebrew_inscriptions) — openly licensed photographs
- [Culmus Ancient Semitic fonts](https://culmus.sourceforge.io/ancient/index.html)

## Third-party fonts

The synthetic data generator renders with ten third-party fonts, vendored in
[`packages/synth/src/ktavik_synth/fonts/`](packages/synth/src/ktavik_synth/fonts/). They are
not covered by this project's licence; each keeps its own, next to the files:

- **Culmus Ancient Semitic Scripts** (eight fonts, with their FontForge sources) — GPL-2.0
  with the font exception
- **Noto Sans Phoenician** — SIL Open Font License 1.1
- **Paleo-Hebrew Abjad** — SIL Open Font License 1.1

Images rendered with these fonts are not covered by either font licence. The source,
checksum and licence of every font, and the reason for each of the fifteen that were
evaluated and left out, are in
[`fonts.toml`](packages/synth/src/ktavik_synth/fonts.toml). Why the fonts are vendored at all
is [ADR-0004](docs/adr/0004-vendor-the-fonts-in-the-repository.md).

## Third-party text

The generator's text corpus is the Unicode/XML Leningrad Codex (UXLC) 2.6, published by
Tanach.us Inc. and vendored in
[`packages/synth/src/ktavik_synth/corpus/`](packages/synth/src/ktavik_synth/corpus/). It is not
covered by this project's licence. Its own licence lets the biblical Hebrew text be viewed or
copied without restriction, and asks that it not be presented as the Westminster Leningrad
Codex, from which it is derived. The checksum of every file is in
[`corpus.toml`](packages/synth/src/ktavik_synth/corpus.toml); why the text is vendored, and why
the UXLC was chosen, is [ADR-0005](docs/adr/0005-vendor-the-uxlc-text-corpus.md).

## Third-party photographs

The comparison figure uses four photographs from Wikimedia Commons, taken at the Israel Museum
by Gary Todd and dedicated to the public domain under CC0. Only a crop of one line from each is
vendored, in [`docs/figures/real/photos/`](docs/figures/real/). The source, licence, checksum
and crop box of each are in [`photos.toml`](docs/figures/real/photos.toml); why only openly
licensed photographs are published is
[ADR-0007](docs/adr/0007-publish-openly-licensed-photographs-evaluate-on-the-usc-archive.md).

## How it is built

Ktavik is built with an AI pair programmer, Claude: it writes much of the code and the tests, and
commits it wrote say so in a `Co-Authored-By` trailer. The design decisions, and the reasoning
recorded in the [ADRs](docs/adr/), are Avi's.

## License

Apache 2.0 for everything except the third-party fonts and text above. See [LICENSE](LICENSE).
