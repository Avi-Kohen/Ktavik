# ADR-0005: Vendor the UXLC 2.6 text corpus

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

The synthetic data generator needs text to render: lines of real Hebrew, reduced to the 22
consonants, that become both the content of each training image and its label. The project
plan named the Westminster Leningrad Codex (WLC) as the source.

Four facts were established before choosing:

- **The WLC itself stopped at version 4.20, of 25 January 2016.** Two maintained descendants
  exist. The Open Scriptures Hebrew Bible (OSHB) distributes WLC 4.20 as OSIS XML, with lemma
  and morphology data on its words; its last release, v.2.2, is from December 2021.
  The Unicode/XML Leningrad Codex (UXLC), published by Tanach.us Inc., is a fork of WLC 4.20
  that has been corrected twice a year since 2020; version 2.6, build 27.7, was released on
  19 October 2026.
- **The licences cover different things.** In the OSHB, the WLC text is in the public domain,
  but the lemma and morphology, which sit on the same XML element as each word, are under
  CC BY 4.0. The UXLC licence lets all biblical Hebrew text be viewed or copied without
  restriction, asks that it not be presented as the WLC, and keeps every other file on the
  site under copyright.
- **The distribution is fragile.** The UXLC is served as one archive, `Tanach.xml.zip`, at a
  fixed URL that is replaced at every release, so the URL alone does not identify a version.
- **The text is small.** The 39 book files come to 12.2 MB; the downloaded archive is 2.4 MB.

The generator strips vowel points and cantillation marks, so most of the UXLC's corrections
do not change what it renders. The choice therefore turns on licence clarity and provenance,
not on textual accuracy.

## Decision

**Use the UXLC 2.6 as the text corpus, and vendor its 39 book files** under
`packages/synth/src/ktavik_synth/corpus/uxlc-2.6/`, byte for byte as distributed.

The manifest, `packages/synth/src/ktavik_synth/corpus.toml`, records the edition (version,
build and release date), the publisher and the lineage, the archive URL, the retrieval date,
the SHA-256 of the archive, the licence statement relied on, and a SHA-256 for every vendored
file. The generator will read the text only through the manifest and will refuse a file
whose checksum does not match it.

Left out of the archive:

- the five `.DH.xml` files, which repeat the Torah with Documentary Hypothesis markup and
  would put it in the corpus twice;
- `TanachHeader.xml` and `TanachIndex.xml`, which are metadata; every book file carries its
  own header with the version;
- the site's own files, which the licence does not cover.

The text is called the UXLC throughout the project, never the WLC. The files are excluded
from the `trailing-whitespace` and `end-of-file-fixer` hooks, as the fonts are.

## Alternatives considered

### The OSHB v.2.2

Rejected on licence clarity, not on quality. The words in the OSHB files carry CC BY 4.0
lemma and morphology data that Ktavik does not use. Vendoring the files would redistribute
that layer, with its attribution obligation, for nothing; stripping it first would mean the
repository no longer holds the files as distributed, which breaks the checksum chain back to
the source. The OSHB's one real advantage, a pinned release on GitHub, is recovered by
vendoring the UXLC.

### A download script driven by the manifest

Rejected for the reason given in ADR-0004, with more force here: the archive URL is replaced
at every release, so a script pinned to UXLC 2.6 would stop working at the next one. A
checksum would detect that; it could not repair it.

### DVC with a remote

Rejected for now. Twelve megabytes of text that changes at most twice a year, and only when
the project chooses to upgrade, does not justify a remote, credentials and a new dependency
in CI. DVC remains the plan for the generated datasets, which will be several orders of
magnitude larger.

### Vendor the whole archive

Rejected because the archive includes the site's own files, which the licence does not
cover, and the `.DH.xml` duplicates. Vendoring it whole would have kept its checksum directly
verifiable; recording that checksum in the manifest keeps the link to the download without
redistributing files the project may not.

## Consequences

### What this buys

- A fresh clone has the corpus with no download step and no network, and CI can test the
  loader against the real text.
- The edition is pinned three ways: the folder name, the header inside every book file, and
  the checksums in the manifest.
- The licence is the simplest available: one statement and one condition.

### What this costs

- 12.2 MB of text enters git history permanently, and every upgrade adds the changed files
  again.
- The repository carries a second third-party licence beside the fonts.
  `corpus/README.md` and the project README say which applies where.
- Every document that names the WLC as the project's corpus is now inaccurate and has to say
  the UXLC.

### What this does not settle

The corpus is biblical prose and poetry. Inscriptions are mostly names, numbers and short
letters. Whether a model trained on biblical lines learns to read letters or to complete
biblical words is a training-distribution question, decided when lines are sampled from the
corpus, not here.

### Reversibility

High for the choice of source: moving to the OSHB or to a later UXLC release is a new folder
and a new manifest. Removing the files from history is not practical, which is acceptable
because the licence allows them to be copied without restriction.

The decision should be revisited when upgrading to a later UXLC release, if the vendored text
grows past roughly 50 MB, or if the UXLC licence statement changes.
