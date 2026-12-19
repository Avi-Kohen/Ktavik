# ADR-0006: Split by verse groups, and hold out whole books for test

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Every synthetic sample is a run of words from one verse of the UXLC, so the train, validation
and test sets are decided by which verses go where. Two facts about the corpus shape that choice.

First, 462 verses share their text, letter for letter, with at least one other verse: 138 texts
in all, such as the repeated offerings of Numbers 7. Split by verse id alone, the same line
would land on both sides of the split, and the test score would measure memory.

Second, the model reads a whole line at once, so it can learn the language as well as the
letters. ADR-0002 rejected TrOCR for exactly that prior: a model that completes biblical words
instead of reading. Most real inscriptions are not biblical, so a reader that leans on the Bible
will fail on them. A synthetic test drawn from the same books as training cannot show this.

The real measure of accuracy is neither: it is the truth set of photographed inscriptions built
in Phase 2. The synthetic sets exist to steer training and to catch memorisation.

## Decision

Three sets, each answering one question:

- **test:** four whole books the model never sees: Esther, Song of Songs, Lamentations and
  Ecclesiastes. 660 verses, 2.8% of the corpus, covering narrative, two kinds of poetry and
  wisdom. None of their verses appears in any other book, and only 3 of their 5,485 six-word
  sequences do. Any text found in a test book is test wherever else it appears.
- **validation:** 5% of the remaining verses, from the same books as train. It watches
  training: when to stop, which model to keep.
- **train:** everything else.

Verses with identical text share a set. The assignment hashes the text, not a run's seed, so a
verse keeps its set in every run, and a model trained on one run is never validated on verses
another run trained on. The split lives in `ktavik_synth.split`; each sample's set is written
to the run's manifest.

## Alternatives considered

- **Random split by verse id.** Simplest, and wrong: identical texts on both sides.
- **Verse groups only, no held-out books.** Validation and test would share books, vocabulary
  and style with train, and could not tell reading from recitation.
- **Whole books only.** A held-out book is a harder test, but too coarse to watch training with,
  and the Bible's parallel passages (Samuel and Kings against Chronicles, Isaiah 36–39 against
  2 Kings 18–20, Psalm 18 against 2 Samuel 22) rule out many books as test books.
- **A split keyed to the run's seed.** Each run would hold out different verses, so models
  from different runs could not be compared on the same validation set.

## Consequences

### What this buys

- A test that measures whether the model reads or recites, on text it has never seen.
- Sets that stay fixed across runs, so experiments are comparable.
- No leak through repeated verses, guarded by a test over the whole corpus.

### What it costs

- The test books are never trained on: 660 verses of text the generator does not use.
- Near-duplicates are not grouped, only exact ones. Parallel passages between Samuel, Kings and
  Chronicles still share long runs of words across train and validation. Validation may read a
  little optimistic; the held-out books, chosen for having no such parallels, do not.

### Revisit when

- The Phase 2 truth set shows the synthetic test score failing to predict the real one.
- The corpus changes edition, which can change which texts are identical.
