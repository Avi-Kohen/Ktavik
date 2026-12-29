"""Generate a run: many samples written to disk, with a manifest of their labels and origin.

    uv run python -m ktavik_synth.generate configs/run-001.toml

writes, under data/runs/<name>/,

- images/000000.png and onwards, one per sample;
- labels.jsonl, one JSON object per sample: its file, label, verse, split, font, divider,
  technique and seed;
- run.json, the run's provenance: its config, the git commit it was generated from, the
  versions of the libraries that drew it, and checksums of the font and corpus manifests.

Samples are drawn in parallel. Each depends only on the run's seed and its own index, so the
output is the same on one worker or on twenty. The folder is then versioned with DVC, not git.
"""

import argparse
import hashlib
import json
import multiprocessing
import platform
import subprocess
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ktavik_synth.corpus import MANIFEST as CORPUS_MANIFEST
from ktavik_synth.corpus import Verse, verses
from ktavik_synth.fonts import MANIFEST as FONTS_MANIFEST
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.sample import make_sample
from ktavik_synth.split import TEST_BOOKS, Split, assign_splits

RUNS_DIR = Path("data") / "runs"
FONT_GROUPS = ("core", "all")


@dataclass(frozen=True)
class RunConfig:
    """What a run draws. Two runs with the same config and code draw the same files."""

    name: str
    seed: int
    count: int
    fonts: str  # "core", or "all" for the core and experiment fonts
    validation: float
    test_books: tuple[str, ...]
    roughest: float = 0.0  # the strongest grain that clay is drawn with; see degrade.clay


def load_config(path: Path) -> RunConfig:
    """Read a run's TOML config, refusing values the generator cannot honour."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    run = data["run"]
    config = RunConfig(
        name=run["name"],
        seed=run["seed"],
        count=run["count"],
        fonts=run.get("fonts", "core"),
        validation=run.get("validation", 0.05),
        test_books=tuple(data.get("test", {}).get("books", TEST_BOOKS)),
        roughest=run.get("roughest", 0.0),
    )
    if config.fonts not in FONT_GROUPS:
        raise ValueError(f"fonts must be one of {', '.join(FONT_GROUPS)}, not {config.fonts!r}")
    if config.count < 1:
        raise ValueError(f"count must be at least 1, not {config.count}")
    if not 0 <= config.roughest < 1:
        raise ValueError(f"roughest is a share, from 0 to 1, not {config.roughest}")
    return config


def generate(config: RunConfig, runs_dir: Path = RUNS_DIR, workers: int | None = None) -> Path:
    """Draw every sample of the run into its own folder, and return that folder."""
    out = new_run_dir(runs_dir, config.name)
    rows = draw_in_parallel(config, out, _draw, workers)
    write_jsonl(out / "labels.jsonl", rows)
    record = provenance(config, Counter(row["split"] for row in rows))
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out


def new_run_dir(runs_dir: Path, name: str) -> Path:
    """Make the run's folder and its images/ folder, refusing one that already exists."""
    out = runs_dir / name
    if out.exists():
        raise FileExistsError(f"{out} already exists; a run is written once, under a new name")
    (out / "images").mkdir(parents=True)
    return out


def draw_in_parallel[Row](
    config: RunConfig,
    out: Path,
    draw: Callable[[tuple[RunConfig, int, str]], Row],
    workers: int | None = None,
) -> list[Row]:
    """draw((config, index, out)) for every index of the run, in index order, on a pool.

    Each worker loads the inputs once; draw reads them with inputs(). draw must be a
    module-level function, so that a worker process can import it.
    """
    jobs = [(config, index, str(out)) for index in range(config.count)]
    with multiprocessing.Pool(workers, initializer=_load_inputs, initargs=(config,)) as pool:
        return pool.map(draw, jobs, chunksize=64)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """One JSON object per line, letters written as themselves rather than escaped."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# Each worker loads the corpus and the fonts once, not once per sample.
_TEXTS: list[Verse] = []
_SPECS: list[FontSpec] = []
_SPLITS: dict[str, Split] = {}


def _load_inputs(config: RunConfig) -> None:
    global _TEXTS, _SPECS, _SPLITS
    _TEXTS = list(verses())
    _SPECS = [spec for spec in fonts_in_use() if config.fonts == "all" or spec.group == "core"]
    _SPLITS = assign_splits(_TEXTS, config.test_books, config.validation)


def inputs() -> tuple[list[Verse], list[FontSpec], dict[str, Split]]:
    """The corpus, the fonts and the splits this worker loaded for the run."""
    return _TEXTS, _SPECS, _SPLITS


def _draw(job: tuple[RunConfig, int, str]) -> dict[str, Any]:
    config, index, out = job
    sample = make_sample(config.seed, index, _TEXTS, _SPECS, roughest=config.roughest)
    file = f"images/{index:06d}.png"
    sample.image.save(Path(out) / file)
    return {
        "index": index,
        "file": file,
        "label": sample.label,
        "verse": sample.verse_id,
        "split": _SPLITS[sample.verse_id],
        "font": sample.font_id,
        "divider": sample.divider,
        "technique": sample.technique,
        "seed": sample.seed,
    }


def provenance(config: RunConfig, splits: Counter[str]) -> dict[str, Any]:
    """What a run was drawn from: its config, the code, the libraries and the manifests."""
    return {
        "config": asdict(config),
        **code_version(),
        "manifests": {
            "fonts.toml": hashlib.sha256(FONTS_MANIFEST.read_bytes()).hexdigest(),
            "corpus.toml": hashlib.sha256(CORPUS_MANIFEST.read_bytes()).hexdigest(),
        },
        "samples": dict(sorted(splits.items())),
    }


def code_version() -> dict[str, Any]:
    """The commit the code ran from, and the libraries that draw."""
    return {
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "versions": {
            "python": platform.python_version(),
            "ktavik-synth": version("ktavik-synth"),
            "numpy": version("numpy"),
            "pillow": version("pillow"),
        },
    }


def git(*args: str) -> str | None:
    """The output of a git command, or None outside a git checkout."""
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a run of synthetic samples.")
    parser.add_argument("config", type=Path, help="the run's TOML config")
    parser.add_argument("--workers", type=int, default=None, help="default: one per CPU")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="generate even with uncommitted changes, which run.json then records",
    )
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so run.json can name the code.")
    out = generate(load_config(args.config), workers=args.workers)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
