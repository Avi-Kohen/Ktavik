# ADR-0008: PyTorch with CUDA on Windows, and for the CPU elsewhere

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Phase 2 trains the first model, and `packages/models` needs PyTorch. PyTorch is not one package:
each release is built once for the CPU and once for each supported version of CUDA, NVIDIA's
way of running computations on a graphics card. The builds share a name and a version number,
and most of them live on PyTorch's own package index rather than on PyPI.

Two kinds of machine install this repository, from the one `uv.lock` of ADR-0001.

- **The development machine** runs Windows, with an NVIDIA GeForce RTX 5070. Models are trained
  there. Cards of that generation need CUDA 12.8 or newer. On Windows, PyPI's build of PyTorch is
  for the CPU only, so a plain dependency would leave the card idle.
- **CI** runs Linux without a graphics card. On Linux, PyPI's build is the CUDA one, so the same
  plain dependency would download gigabytes of NVIDIA libraries that no test can use.

The default is wrong on both.

## Decision

`torch` and `torchvision` come from PyTorch's indexes, chosen by operating system in
`[tool.uv.sources]`: the CUDA 13.2 build on Windows, the CPU build everywhere else. CUDA 13.2 is
the default of PyTorch 2.16. Both indexes are marked `explicit`, so no other package is ever
looked up on them. The command is `uv sync` on every machine.

## Alternatives considered

### An extra for each build: `uv sync --extra cu132`, `uv sync --extra cpu`

The honest case for it: it names the thing that matters, the hardware, where the operating system
only stands in for it. A Linux machine with a graphics card, or a Windows laptop without one,
would each get the right build.

Rejected because every command must repeat the choice. `uv run` syncs the environment first, so
one `uv run pytest` without the flag would swap the build under the next training run, and
nothing would say so.

### The CPU build everywhere

The honest case for it: the simplest file, and the glyph classifier is small enough to train on a
processor.

Rejected because Phase 3 trains on whole lines, where the card is no longer optional. The
decision would only be put off, and the code would be written without ever meeting a device.

## Consequences

- One lock file serves both machines, and `uv sync --locked` still guarantees that CI tests the
  versions that were developed against.
- Windows downloads about 2.3 GB once. CI downloads a CPU build a fraction of that size.
- **CI never runs on CUDA.** A bug that shows only on the graphics card passes CI, and is caught
  only by training on the development machine.
- The operating system is a stand-in for the hardware. A Windows machine without an NVIDIA card
  still works, since the CUDA build also runs on the CPU, after a needlessly large download. A
  Linux machine with a card would silently get the CPU build: renting one for training means
  returning to this decision.
- Moving to a newer CUDA means changing the index's address and locking again.
