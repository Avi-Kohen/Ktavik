# Ktavik

An open-source OCR/HTR system for **Paleo-Hebrew** — the alphabet of the Siloam
inscription, the Arad ostraca and the Lachish letters — and the Android application
that reads one from a photograph at the dig site.

This site is the engineering record: the decisions, the alternatives that were
rejected, and the costs each choice carries. The
[README](https://github.com/Avi-Kohen/Ktavik#readme) is the short version.

## What is hard here, and what is not

The pipeline splits into three stages of wildly different difficulty. Being precise
about this matters, because the project is easy to oversell.

| Stage | Difficulty | How it is solved |
|---|---|---|
| **Recognition** — image to glyph sequence | **Very hard** | Computer vision, deep learning |
| Transliteration — Paleo to modern square script | Trivial | A 22-to-22 lookup table |
| Translation — Hebrew to English | Largely solved | Existing NMT / LLM APIs |

Roughly ninety percent of the engineering lives in the first row. Ktavik is a
computer vision project that ends in a translation, not a translation system.

## What exists today

**Phase 2 of 6 is in progress: a classifier of single letters.** It learned only from
synthetic images of eight fonts, and reads 90.0% of 720 letters that people wrote on the Arad
and Samaria ostraca 2,600 to 2,800 years ago. Researchers traced those letters clean and whole,
so this is not the accuracy on photographs
([ADR-0013](adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md)). On the first
photographs, of one ostracon, it reads 9% in infrared and 3% in colour, because a real sherd is
far rougher than the clay it learned on
([ADR-0014](adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md)). Under each
letter below is the network's answer, green where it is right:

![Eleven columns of six real Paleo-Hebrew letters in ink on clay, each with the network's answer under it in the modern Hebrew script, most of them right](assets/real-hands.png)

**Phase 0 is complete: the engineering foundation.** A reproducible `uv` workspace, strict
linting and type checking, tests, pre-commit hooks across three git stages, CI that
gates every pull request, and this documentation site.

**Phase 1 is complete: the synthetic data generator.** It is the centre of the
project rather than a preprocessing step: no labelled corpus of Paleo-Hebrew exists
at the scale supervised training requires — the entire known corpus is a few thousand
items, most of them a handful of words — so the training data has to be manufactured
and the labels derived from what was rendered.

Its fonts are chosen and verified. Each one is loaded through a manifest that records its
source, licence and checksum, and is refused if the file or its coverage of the 22 letters
does not match ([ADR-0004](adr/0004-vendor-the-fonts-in-the-repository.md)):

![The ten fonts in use, one row each, with the 22 letters from alef on the right to tav on the left](assets/font-specimen.png)

## Decisions

Every significant choice is recorded as an ADR: context, decision, alternatives
considered, and consequences including what the decision costs.

- [ADR-0001 — Monorepo with a uv workspace](adr/0001-monorepo-with-uv-workspace.md)
- [ADR-0002 — CRNN + CTC for recognition, before TrOCR](adr/0002-crnn-ctc-before-trocr.md)
- [ADR-0003 — Zensical for the documentation site](adr/0003-zensical-for-the-documentation-site.md)
- [ADR-0004 — Vendor the fonts in the repository](adr/0004-vendor-the-fonts-in-the-repository.md)
- [ADR-0005 — Vendor the UXLC text corpus](adr/0005-vendor-the-uxlc-text-corpus.md)
- [ADR-0006 — Split by verse groups, and hold out whole books](adr/0006-split-by-verse-groups-and-held-out-books.md)
- [ADR-0007 — Publish openly licensed photographs, evaluate on the USC archive](adr/0007-publish-openly-licensed-photographs-evaluate-on-the-usc-archive.md)
- [ADR-0008 — PyTorch with CUDA on Windows, and for the CPU elsewhere](adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md)
- [ADR-0009 — Fine-tune a pretrained ResNet-18 for single glyphs](adr/0009-fine-tune-a-pretrained-resnet-18-for-single-glyphs.md)
- [ADR-0010 — Track experiments with a local MLflow](adr/0010-track-experiments-with-a-local-mlflow.md)
- [ADR-0011 — Judge the classifier on fonts it never saw](adr/0011-judge-the-classifier-on-fonts-it-never-saw.md)
- [ADR-0012 — Bend the training letters, as if other hands had written them](adr/0012-bend-the-training-letters-as-if-other-hands-had-written-them.md)
- [ADR-0013 — Test the classifier on real hands, written in our ink](adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md)
- [ADR-0014 — Price a photograph against a drawing of the same letters](adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md)
- [ADR-0015 — Steer the generator by known letters on real sherds](adr/0015-steer-the-generator-by-known-letters-on-real-sherds.md)
- [ADR-0016 — Draw the clay as grainy as real sherds](adr/0016-draw-the-clay-as-grainy-as-real-sherds.md)
