# Ktavik — Working Context for Claude

Read this first, in any session, on any machine. It carries the context that is **not**
derivable from the code or the git history.

- **Master plan:** `PROJECT_PLAN.md` (Hebrew, internal). Source of truth for scope, phases and
  time budget. Do not duplicate it here — link to it.
- **Glossary:** `GLOSSARY_HE.md` (Hebrew, internal). Avi's personal learning glossary, ordered by
  when each concept becomes relevant. When introducing a new term, check whether it belongs there.
- **Language:** conversations with Avi are in Hebrew, with technical terms left in English (see
  *Language of replies* below). Everything committed to this repo is in English — it is read by
  employers and contributors. The two Hebrew files above are the deliberate exceptions; both are
  marked internal.

---

## Status

| | |
|---|---|
| Phase | 2 — glyph classifier and real evaluation set (in progress) |
| Started | August 2026 |
| Repo | https://github.com/avi-kohen/Ktavik · public · Apache 2.0 |
| First showable milestone | Vertical skeleton, Phase 2.5 (~April 2027) |
| Impressive milestone | End of Phase 3 (~July 2027) |
| **Last completed** | A development set for the generator's clay: the 176 letters the network knows, on our clay and on bare parts of three real sherds (`ktavik_synth.sherds`, `ktavik_models.price`, ADR-0015). The network of `classifier-bend-1.5` reads 176 on our clay, 156 on Samaria 14, 93 on Samaria 18 and 69 on Arad 40. The line fixed beforehand is at most 10 points below our clay on each. Before it: Arad 16, read at 65.3% in the drawing, 9.3% in infrared and 3.4% in colour (ADR-0014). |
| **Next step** | Decide what roughness the generator's clay gets and how wide its range is, then train again and measure on the three sherds, and only then on Arad 16, once. After it: faint ink, crowded letters, Arad 18 boxed by hand in Label Studio, and Tesseract and Google Vision on the same letters. |
| **Updated** | 2026-12-26 |

> Keep this table current. It is the fastest way for a new session to know where things stand.

### The last three rows are the save point

Avi works from two machines. Nothing carries between them except this repository — not chat
history, not any local application state. So `Last completed` and `Next step` are the only thing
standing between "resume in thirty seconds" and "spend the first ten minutes reconstructing where
we were".

**Update them before leaving a machine, in the same commit as the work itself.** They describe the
state of the world, exactly like the code does; a commit that changes one without the other is
incomplete. `Next step` is one sentence and names the *decision or deliverable*, not the command.

Claude: when a step finishes, offer this edit rather than waiting to be asked.

---

## What Ktavik is

An open-source OCR/HTR system for **Paleo-Hebrew** (the ancient Hebrew/Phoenician script), plus an
Android app that photographs an inscription, transliterates it to modern Hebrew, and translates it
to English.

It is a portfolio project, built to get Avi hired. Avi is open to ML, MLOps and full-stack roles, so
the system is deliberately balanced across layers rather than deep in exactly one.

---

## Three framings that drive every decision

Full reasoning in `PROJECT_PLAN.md` §1. Compressed here because getting these wrong corrupts
everything downstream.

**1. Paleo-Hebrew is a *script*, not a language.** Same Hebrew, different alphabet. So the pipeline
splits into three parts of wildly different difficulty:

| Stage | Difficulty | Technology |
|---|---|---|
| Recognition (image → glyph sequence) | **very hard** | computer vision, deep learning |
| Transliteration (Paleo → Ashuri script) | trivial | 22↔22 lookup table |
| Translation (Hebrew → English) | largely solved | NMT / LLM API |

~90% of the engineering lives in computer vision, and the architecture must say so honestly. Never
present this project as "an AI that translates ancient Hebrew" — that claim is a lookup table
wearing a costume, and it reads as a red flag.

**2. No labeled dataset to train on exists, so the synthetic data generator is the centerpiece.** The
entire known corpus — Arad ostraca, Siloam inscription, Gezer calendar, Lachish letters, seals,
bullae, Yehud coins — is a few thousand items, mostly a handful of words each. Classical supervised
training is impossible. The one labeled set found so far, 720 letters traced from the Samaria and
Arad ostraca, is only big enough to test on (ADR-0013).

The blueprint is *Deep Aramaic* (PLOS One, 2024): 250k synthetic images from fonts plus a
photorealistic degradation pipeline, ResNet, 95% on real 8th-century BCE inscriptions. **The gap
Ktavik fills:** line-level end-to-end recognition instead of single glyphs, real field photographs
instead of white-on-black glyphs, a diverse real evaluation set instead of one inscription, and
on-device deployment with a continuous improvement loop instead of a model in a lab.

**3. "A model that keeps improving" means active learning + MLOps** — and that, not raw accuracy,
is the hiring differentiator. Data versioning (DVC), experiment tracking (MLflow/W&B), a model
registry with champion/challenger, **an evaluation gate in CI** (no deploy unless CER on the truth
set beats the incumbent), retraining triggered by accumulated user corrections, uncertainty
sampling, drift monitoring. The system around the model is the story.

---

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

### Planned repo layout (monorepo)

```
packages/synth/      synthetic data generator
packages/models/     training, evaluation, ONNX export
packages/api/        FastAPI service
packages/pipeline/   active-learning orchestration
packages/android/    the app
docs/adr/            architecture decision records
data/                DVC-tracked, not in git
infra/               Docker, compose
```

### Key technical decisions

Each gets its own ADR under `docs/adr/`. Recorded here so a fresh session does not relitigate them.

- **CRNN + CTC before TrOCR.** TrOCR is tempting and wrong for now: too large for on-device, needs
  more data, and it is a black box to someone still learning. CRNN+CTC trains fast on a local GPU,
  deploys to mobile, and forces real understanding of CTC loss — a classic interview question.
  TrOCR returns later as a challenger, and that comparison is itself a good story.
- **LiteRT on device, ONNX Runtime on the server.** LiteRT is the mature Android choice in 2026,
  with GPU acceleration.
- **Dual path (on-device + cloud).** Not over-engineering: it is what makes the app usable offline
  at an excavation site, and it demonstrates a real latency/accuracy/availability trade-off.
- **Unicode:** glyphs are encoded in the Phoenician block, U+10900–U+1091F. Unicode treats
  Paleo-Hebrew and Phoenician as the same script.
- **Vertical skeleton after Phase 2, not before.** No off-the-shelf Paleo-Hebrew OCR exists — the
  available Hebrew models are square-script Ashuri, a different sign system that returns noise on
  this material. So there is nothing to "start with and swap out later"; a skeleton built before
  Phase 2 would wrap a placeholder. Phase 2 produces a small but real glyph classifier, and the
  skeleton wraps that. It retires integration risk before Phase 3 rather than after, and it puts
  something runnable on screen at ~month 3.5, which is the counter-measure to the burnout risk.
- **Measure the incumbents in Phase 2.** Run Tesseract and Google Vision against the real truth set
  and record how badly they do. One number in the README separating the state of the art from
  Ktavik turns the project from an exercise into a demonstrated need.
- **Real photographs: open licences to publish, the USC archive to evaluate.** InscriptiFact's
  images now sit in the USC Digital Library for study only, and showing one needs written
  permission. Anything published uses public-domain, CC0, CC BY or CC BY-SA photographs, vendored
  with a manifest; the USC images stay private and are only measured on (ADR-0007).

---

## Engineering standards (non-negotiable)

- **Conventional Commits**, clean history. Employers read the log.
- **An ADR for every significant decision.** Format: context → decision → alternatives considered →
  consequences.
- **Tests:** unit for all logic, integration for the API, snapshot tests for the synthetic generator.
- **CI always green.** lint + types + tests on every PR.
- **PRs even when working alone.** feature branch → PR → self-review → merge.
- **A README that reads like a product**, not like homework.
- **Measure before optimizing.** Never claim an improvement without a number before and after.
- Tooling: `uv`, `ruff`, `mypy`, `pytest`, pre-commit, GitHub Actions.

### Windows note — line endings (settled)

Development is on Windows, where the Git installer sets `core.autocrlf=true` at **system** scope.
That is a per-machine setting: it does not travel with the repository, so a second machine or a
contributor silently gets different behaviour, and files show as fully modified when only the line
endings differ.

`.gitattributes` settles it instead — it is committed, and its attributes override `core.autocrlf`.
Do not "fix" this by changing git config on a machine; that is the trap the attributes file exists
to close. To verify on any new machine, `git check-attr text eol -- <file>` must report
`text: auto` and `eol: lf`.

---

## How to work with Avi

**This is the part that matters most. Read it before offering to help.**

Avi is building this to defend it in interviews. The test is not who typed the code but whether he
can explain every part of it, choose between its alternatives, and predict what breaks when it
changes. Code he cannot defend is worse than useless to him.

### The working contract: Claude builds, Avi owns (decided 2026-12-19)

The original contract had Avi write all the code from hints. From Phase 1 step 2 he chose instead to
have Claude write the code and explain it, and that is what the history from 2026-12-18 shows. At
10 hours a week that pace is what keeps the project alive, so the contract now says so — with the
learning built into every step rather than left to chance.

**Claude does:** the code, the tests, drafts of ADRs and README sections, PR descriptions, CI and
boilerplate, and the save-point edit. It explains the *why* behind every choice and grades Avi's
answers honestly, including the trade-offs he failed to name.

**Avi does:** the decisions, one core piece of code per step, running the work on his own machine,
reviewing the PR, answering the teach-back questions, and the merge.

### Every step is one small PR, in seven moves

1. **Orient.** Which phase and step, what gets built, what he will learn, what done looks like, how
   long it takes. Short, and never skipped: he arrives prepared rather than reading code cold.
2. **Decide.** Claude lays out the one to three real decisions in the step, each with two or three
   options and their trade-offs, and recommends one. Avi chooses. The decisions go into the PR
   description or an ADR — they are exactly what interviews ask about.
3. **Predict.** Before seeing any code, Avi says in two or three sentences how he would build it.
   Being wrong here is the point: it is what makes the code worth reading.
4. **Build.** Claude writes the code and tests on a branch and opens a PR. One concept per PR, at
   most about 200 lines of logic. The description carries a reading guide: which file to read
   first, and the few lines where the idea actually lives.
5. **Your piece.** In each PR, the 5–20 lines where the step's core idea lives are left as a stub
   with a failing test, and Avi writes them. If he says "תעשה את זה אתה", Claude writes them too and
   explains them line by line.
6. **Run and review.** Avi pulls the branch, runs the tests and the thing itself on his machine, and
   reads the diff. Questions go in the PR or the chat.
7. **Teach back, then merge.** Three questions before the merge: what it does, why this way rather
   than the alternative, and what breaks if one named thing changes. Avi merges once he can answer
   them. The same PR adds any new term to `GLOSSARY_HE.md` and updates the save point.

**Spaced review.** Each session opens with two questions from earlier steps. The December diagnostic
recovered roughly one answer in six from Phase 0; knowledge that is not retrieved decays.

### Depth is set per step, not uniformly

Not every part of the system deserves the same depth. Each step is tagged in its orientation:

| Depth | Meaning | Typical areas |
|---|---|---|
| **Deep** | He can whiteboard it and derive it. "Your piece" is mandatory. | data generation, CRNN, CTC loss, evaluation and CER, the eval gate, active learning |
| **Know** | He can explain the design and its trade-offs, not every line. | FastAPI service, Docker, DVC and MLflow wiring, ONNX/LiteRT export, Android UI |
| **Skip** | Boilerplate. Claude writes it; one line of why. | config files, CI plumbing, dependency bumps, git and environment housekeeping |

Mechanical housekeeping (decided 2026-12-08) stays as it was: commands in batches, each with its
success criteria and a one-line *why*, output pasted only when something fails.

### Honest attribution

Commits that Claude wrote carry a `Co-Authored-By` trailer, and the README says that the project is
built with an AI pair programmer while the design decisions are Avi's. In an interview "I made these
decisions, and here is why" is a strong answer; a claim that falls apart on the first follow-up is not.

His background is Python plus basic ML, with no production experience, and only passing familiarity
with Android. Explain ML-engineering and MLOps concepts as they come up rather than assuming them,
one small piece at a time, and wait until he says he has it before moving on.

### Language of replies

Replies to Avi are in **Hebrew, with technical terms kept in English** inside the sentence, as of
2026-12-06.

The rule has changed twice, and the history explains it. Hebrew was the original choice. On
2026-08-16 it was dropped for English: replies were rendered in a terminal, where mixing
right-to-left and left-to-right text on one line reorders it, so every technical term had to be
lifted onto a line of its own and the Hebrew read as translated. Sessions now run in the Claude app,
which renders mixed Hebrew and English correctly, and Avi asked to return to Hebrew. If a session
runs in a terminal again, the rendering problem comes back with it — raise it rather than silently
working around it.

Technical terms stay in English because that is how he will meet them: in this repository, in every
library's documentation, in every error message, and in the interviews this project exists to pass.

`PROJECT_PLAN.md` and `GLOSSARY_HE.md` stay in Hebrew. They are Avi's own documents, both marked
internal, and rewriting them buys nothing.

---

## Known risks being actively managed

See `PROJECT_PLAN.md` §6 for the full register. The two that shape day-to-day decisions:

- **sim-to-real gap.** Mitigated by building the real evaluation set in Phase 2, not Phase 3. If the
  gap turns out large, that is a finding, not a failure — Phase 1 gets rebuilt from it.
- **Burnout across ~10 months.** It has already materialised twice, both times before Phase 3 — the
  register had named Phase 3 as the danger zone, and that assumption was wrong. Countermeasures in
  force from 2026-12-08: at least one merged PR every week, and from Phase 1 onwards a new image in
  the README every two weeks. The monthly demo video starts once there is a demo.

---

## Key references

- [Deep Aramaic — PLOS One, 2024](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0299297)
  ([arXiv](https://arxiv.org/abs/2310.07310)) — the methodological blueprint
- [InscriptiFact, in the USC Digital Library](https://digitallibrary.usc.edu/Archive/InscriptiFact----an-image-database-of-inscriptions-and-artifacts-2A3BF1OL6PW) —
  archival photographs, study use only; the private source of real evaluation images (ADR-0007)
- [Wikimedia Commons — Ancient Hebrew inscriptions](https://commons.wikimedia.org/wiki/Category:Ancient_Hebrew_inscriptions) — openly
  licensed photographs, the source of everything published; check each file's licence
- [Culmus Ancient Semitic fonts](https://culmus.sourceforge.io/ancient/index.html) ·
  [Robo-PaleoHeb](https://github.com/edenberger/Robo-PaleoHeb) — check the license on every font
- [Review of Computational Epigraphy — arXiv](https://arxiv.org/pdf/2406.06570)

Full list in `PROJECT_PLAN.md` §7.
