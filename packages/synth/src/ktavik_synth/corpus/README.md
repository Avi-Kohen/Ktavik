# Third-party text corpus

The Hebrew text in this directory is **not** covered by Ktavik's Apache 2.0 licence.

`uxlc-2.6/` holds the 39 book files of the Unicode/XML Leningrad Codex (UXLC), version 2.6,
build 27.7, released by Tanach.us Inc. on 19 October 2026. The UXLC is a fork of the
Westminster Leningrad Codex (WLC) 4.20 of 25 January 2016, corrected twice a year since 2020
from readers' suggestions. It is **not** the WLC, and its licence asks that it not be presented
as such.

## Licence

The licence published with the text, at <https://tanach.us/License.html>, reads:

> All biblical Hebrew text, in any format, may be viewed or copied without restriction.

Citing the source is appreciated, not required. Tanach.us suggests:

> Unicode/XML Leningrad Codex: UXLC 2.6 (27.7), Tanach.us Inc., West Redding, CT, USA, Oct 2026.

The licence covers the Hebrew text only. Every other file on the site is copyrighted by
Tanach.us Inc. and needs written permission, which is why only the book files are kept here.

## What was left out of the archive

`Tanach.xml.zip` holds 46 XML files and some of the site's own files. Only the 39 book files
are kept:

| Left out | Why |
|---|---|
| `Genesis.DH.xml` and the four other `.DH.xml` files | The same Torah text again, with Documentary Hypothesis markup. Keeping both would put the Torah in the corpus twice. |
| `TanachHeader.xml`, `TanachIndex.xml` | Metadata, not text. Every book file carries its own header with the version, so nothing is lost. |
| `License.html`, `Images/`, `Pages/` | The site's own files, under Tanach.us copyright. The licence statement is quoted above instead. |

Where the archive came from, its SHA-256, and the checksum of every book file are recorded in
[`../corpus.toml`](../corpus.toml). Why the text lives in the repository, and why the UXLC was
chosen over the Open Scriptures Hebrew Bible, is recorded in
[ADR-0005](../../../../../docs/adr/0005-vendor-the-uxlc-text-corpus.md).

The files are kept exactly as distributed. They are excluded from the whitespace-fixing
pre-commit hooks so that no hook ever rewrites them.
