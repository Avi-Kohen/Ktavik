# Third-party fonts

The fonts in this directory are **not** covered by Ktavik's Apache 2.0 licence. Each
subdirectory keeps the licence it was distributed under, next to the font files:

| Directory | Fonts | Licence |
|---|---|---|
| `culmus-ancient-0.06-1/` | 8 fonts from the Culmus Ancient Semitic Scripts package, with their FontForge sources in `src/` | GPL-2.0 with the font exception (`LICENSE`, `GNU-GPL`) |
| `noto-sans-phoenician/` | Noto Sans Phoenician | SIL Open Font License 1.1 (`OFL.txt`) |
| `paleo-hebrew-abjad/` | Paleo-Hebrew Abjad | SIL Open Font License 1.1 (`OFL`) |

Images rendered with these fonts are not covered by either licence: the GPL font exception
and the OFL both exclude documents created with a font from the font's own terms.

Where each file came from, its SHA-256 checksum, and the reason for every font that was
evaluated and left out are recorded in [`../fonts.toml`](../fonts.toml). Why the files live
in the repository at all is recorded in
[ADR-0004](../../../../../docs/adr/0004-vendor-the-fonts-in-the-repository.md).

The files are kept exactly as distributed. They are excluded from the whitespace-fixing
pre-commit hooks so that no hook ever rewrites them.
