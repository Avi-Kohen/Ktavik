# ADR-0010: Track experiments with a local MLflow

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

From here on the project trains models again and again: with balancing and without, on more data,
later with another architecture. The question that always follows is which training was best and
how to repeat it. Answering it needs the config, the commit, the data, the scores and the weights
of every training, recorded without anyone having to remember to.

Phase 4 also needs a model registry, a place that says which model is the current champion, for the
gate in CI that compares a challenger with it.

## Decision

MLflow, running locally. Its database is one SQLite file, `data/mlflow/mlflow.db`, and the weights
of each training are files next to it. `ktavik_models.train` records every training there, and
refuses to start with uncommitted changes, so that the commit it names is the code that ran.

MLflow's usage reporting is switched off when `ktavik_models` is imported.

## Alternatives considered

### Weights & Biases

The honest case for it: a link anyone can open, better charts, and the same history on both of the
machines this project is developed on. Its free plan would cover the project for a long time.

Rejected because it needs an account and keeps the records with another company, and because the
system around the model is what this project is meant to show. Running the tracking and the
registry is part of that; the few charts worth sharing go in the README.

### A file per training

The honest case for it: no dependency at all, and `ktavik_synth` already records its runs that way.

Rejected because comparing twenty trainings would mean writing the comparison, the charts and
later a registry by hand.

## Consequences

- 46 more packages in the lock file, about 114 MB on Windows. CI installs them too.
- **The records stay on the machine that trained.** They are in neither git nor DVC, and nothing
  backs them up. A result that matters is written into the README or an ADR, with the commit it
  came from.
- The browser interface is a separate program. It reports its usage unless
  `MLFLOW_DISABLE_TELEMETRY` is set where it is started.
- Moving to a shared server later changes one address, `mlflow.set_tracking_uri`.
