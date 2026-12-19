# ADR-0007: Publish openly licensed photographs, evaluate on the USC archive

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Phase 1 closes with a figure that sets synthetic samples beside real inscriptions, and Phase 2
builds a truth set from real photographs. Both need real images. The plan named InscriptiFact,
the inscription archive of USC's West Semitic Research project, as the main source, with free
registration for researchers.

Checked on 2026-12-19, that is no longer how it works. The InscriptiFact application is closed.
Its images, and more, are now in the USC Digital Library, where anyone can browse and view them
without an account. They are what epigraphy needs: the Lachish incised ostracon IAA 05-786, for
one, has 25 photographs at 5616 × 3744 pixels.

The terms are narrow. West Semitic Research gives its images for study only, and publishing one
needs written permission from WSR and the institution that holds the object, possibly for a fee.
The record of that ostracon says the same: educational use only, with requests to publish made
in writing to the Israel Antiquities Authority and the photographers.

The comparison figure is meant for the README, the documentation site and a paper. That is
publishing.

Openly licensed photographs exist, fewer and of uneven quality. Wikimedia Commons files ancient
Hebrew inscriptions under 25 subcategories, the Arad letters and the Gezer Calendar among them.
Each file carries its own licence, declared by whoever uploaded it.

## Decision

Two sources, each with one role.

- **To publish: openly licensed photographs only.** Anything shown in the README, on the
  documentation site or in a paper, the comparison figure first, uses photographs in the public
  domain or under CC0, CC BY or CC BY-SA, from Wikimedia Commons or a museum's open-access
  collection. Licences with NC or ND terms are left out: Ktavik is Apache 2.0, and a crop is an
  adaptation. The few photographs used are vendored with a manifest that records each one's
  source, author, licence and checksum, as the fonts are (ADR-0004), so the figure can be redrawn
  from the repository.
- **To evaluate: the USC archive, kept private.** The Phase 2 truth set, and any comparison that
  is measured rather than shown, may use USC Digital Library images for study. They live in the
  local data store only: never committed, never pushed to a shared remote, never shown. What is
  published is the numbers, and a list of record identifiers with Ktavik's own labels, so anyone
  can rebuild the set from the archive under the same terms.
- **A USC photograph that should be shown waits for written permission** from the Israel
  Antiquities Authority and the photographers, asked case by case.

## Alternatives considered

- **Register for InscriptiFact, as planned.** No longer possible: the application is closed.
- **USC only, and ask permission to publish.** The best photographs, but the figure would wait on
  a reply that may take months, may not come, and may cost money.
- **Wikimedia Commons only.** Free to publish, but too few photographs, of too uneven a quality,
  for a truth set of several hundred letters.
- **Photographs from papers and excavation reports.** Under the publishers' copyright: neither
  publishable nor clearly usable.
- **Photograph inscriptions in museums.** Depends on each museum's photography policy, which has
  not been checked. Not needed for Phase 1.

## Consequences

### What this buys

- A published figure that is legal, and that can be redrawn from the repository.
- An evaluation set at archival quality, now, without waiting for permission.
- Evaluation numbers that others can check: the archive is open to browse, and the identifiers
  and labels are published.

### What it costs

- Two sets of real photographs, kept apart under different rules.
- The published figure will not use the best photographs there are.
- Every open photograph needs its licence checked one by one, and an uploader's declared licence
  can be wrong.
- A CC BY-SA photograph makes a figure built from it CC BY-SA too, with attribution. Public
  domain, CC0 and CC BY are preferred where there is a choice.
- The truth set's pixels never ship with Ktavik. Rerunning the evaluation means downloading them
  from USC.

### Revisit when

- The Israel Antiquities Authority grants permission to publish USC photographs.
- The USC Digital Library changes its access or its terms.
- A museum that holds Paleo-Hebrew inscriptions opens its photographs under an open licence.
- Phase 2 needs more real photographs than these two sources provide.
