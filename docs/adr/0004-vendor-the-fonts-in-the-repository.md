# ADR-0004: Vendor the fonts in the repository

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

The synthetic data generator renders Paleo-Hebrew text with real fonts. Every training image
it produces is only as trustworthy as the font that drew it, so the fonts are an input to
the dataset in the same sense that a corpus is: if they change, the data changes.

Twenty-five fonts were evaluated from four sources. Each was checked three ways: its licence,
whether it encodes all 22 letters (in the Phoenician block or the Hebrew block), and, by
eye, whether its letterforms are Paleo-Hebrew at all. A font can map every Hebrew code point
and still draw the modern square script; only the rendered specimen shows it. Ten fonts
survived: eight form the core training set and two are kept for a with-and-without
experiment in Phase 2. Every decision, including the fifteen rejections, is recorded with
its reason in `packages/synth/src/ktavik_synth/fonts.toml`.

The question this ADR settles is where the ten font files themselves live. Three facts shape
the answer:

- **The sources are fragile.** The Culmus Ancient Semitic package, which supplies eight of
  the ten, was last released in March 2010; its author has died and its page is no longer
  maintained. Noto Sans Phoenician was fetched from the main branch of `google/fonts`, which
  is not a pinned release.
- **The files are small.** The ten fonts, their licence texts and the FontForge sources of
  the Culmus fonts come to under 700 KB. The largest single file is 70 KB.
- **The licences differ from the project's.** Ktavik is Apache 2.0. The Culmus fonts are
  GPL-2.0 with the font exception; Noto Sans Phoenician and Paleo-Hebrew Abjad are under the
  SIL Open Font License 1.1. Both licences permit redistribution alongside other software,
  provided the licence text travels with the font; the GPL additionally requires that the
  source be available.

## Decision

**Vendor the ten core and experiment fonts in the repository**, under
`packages/synth/src/ktavik_synth/fonts/`, one subdirectory per source. Each subdirectory
carries the licence it was distributed under, and the Culmus subdirectory carries the
FontForge `.sfd` source of every font it vendors.

The manifest records, for every file, the source, the archive it came from, the retrieval
date, the SPDX licence expression and a SHA-256 checksum. The generator will load fonts only
through the manifest and will refuse a file whose checksum or encoding does not match it.

The files are kept exactly as distributed. They are excluded from the `trailing-whitespace`
and `end-of-file-fixer` hooks, which would otherwise rewrite third-party licence texts and
sources on the first commit.

**Robo-PaleoHeb is not vendored.** Its repository declares Apache 2.0, but the only evidence
that the original designer agreed to that licence is one sentence in its README. Every other
vendored font carries a licence written by its own author. It stays in the manifest as
excluded, with that reason, and returns if the original author confirms the licence.

## Alternatives considered

### A download script driven by the manifest

The repository would hold only the manifest. A script would fetch each font and verify its
checksum.

Rejected because the sources will not last as long as the project. A checksum can detect
that a file has changed or vanished, but it cannot bring it back, and the main source here
is already unmaintained. It would also make CI depend on the network, and on SourceForge in
particular, for any test that renders text.

Its one real advantage is that the repository would contain only Apache 2.0 material. That
is cheaper to achieve with a clear notice than with a fragile build.

### DVC with a remote

The fonts would be versioned by DVC, as the generated datasets will be, with a pointer file
in git and the bytes in remote storage.

Rejected for now because it costs a remote, credentials and a new tool in CI to protect
under a megabyte of input that git handles without strain. DVC is the right tool for the
generated datasets, which will be several orders of magnitude larger; it is the wrong tool
for ten small files that change about once a decade.

### Vendor all ten, including Robo-PaleoHeb

Rejected on the asymmetry of the decision. Adding a file to the repository later costs one
commit. Removing a file from public git history is, for practical purposes, impossible. Where
the licence evidence is weakest, the reversible choice wins. The cost is small: in the
specimen, Robo-PaleoHeb's letterforms are close to the Gezer and Siloam fonts, which are
vendored.

## Consequences

### What this buys

- A fresh clone can generate data with no download step and no network.
- CI can run tests that render real glyphs.
- The dataset is reproducible from the repository alone: same commit, same fonts, same
  checksums.

### What this costs

- The repository is no longer single-licence. Every font directory keeps its own licence
  file, `fonts/README.md` explains which applies where, and the project README carries a
  "Third-party fonts" section. Images rendered with the fonts are not covered by either font
  licence.
- The vendored files must never be edited in place. A modified font would need a new
  manifest entry, and a modified OFL font may not keep a Reserved Font Name; Paleo-Hebrew
  Abjad has one.
- About 700 KB of binary and source files enters history permanently.

### Reversibility

Moderate. Moving to a download script or to DVC later is a mechanical change behind the
manifest, which already records everything a script would need. Removing a vendored file
from history is not practical, which is why the one font with doubtful licence evidence was
kept out.

The decision should be revisited if the vendored fonts grow past roughly 10 MB, if a font
needs to be fetched at a pinned upstream version rather than copied, or if the licence of a
vendored font is ever questioned.
