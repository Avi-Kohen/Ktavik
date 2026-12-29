import json
from pathlib import Path

import pytest
from ktavik_synth.generate import RunConfig, generate, load_config

CONFIG = Path(__file__).parents[3] / "configs" / "run-001.toml"


def _small(name: str) -> RunConfig:
    return RunConfig(
        name=name,
        seed=5,
        count=12,
        fonts="core",
        validation=0.05,
        test_books=("esther", "song-of-songs", "lamentations", "ecclesiastes"),
    )


def test_the_first_run_config_loads() -> None:
    config = load_config(CONFIG)
    assert (config.name, config.count, config.fonts) == ("run-001", 10000, "core")


def test_bad_font_group_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[run]\nname = "x"\nseed = 1\ncount = 5\nfonts = "some"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="fonts"):
        load_config(path)


def test_a_run_is_drawn_on_smooth_clay_unless_its_config_says_otherwise() -> None:
    assert load_config(CONFIG).roughest == 0
    assert load_config(CONFIG.with_name("glyphs-003.toml")).roughest == 0.3


def test_roughness_given_in_percent_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[run]\nname = "x"\nseed = 1\ncount = 5\nroughest = 30\n', encoding="utf-8")
    with pytest.raises(ValueError, match="roughest"):
        load_config(path)


def test_a_run_writes_its_images_labels_and_provenance(tmp_path: Path) -> None:
    out = generate(_small("run"), runs_dir=tmp_path, workers=2)
    rows = [json.loads(line) for line in (out / "labels.jsonl").read_text("utf-8").splitlines()]
    assert [row["index"] for row in rows] == list(range(12))
    assert all((out / row["file"]).is_file() for row in rows)
    provenance = json.loads((out / "run.json").read_text("utf-8"))
    assert provenance["config"]["seed"] == 5
    assert sum(provenance["samples"].values()) == 12
    assert set(provenance["manifests"]) == {"fonts.toml", "corpus.toml"}


def test_one_worker_and_three_draw_the_same_run(tmp_path: Path) -> None:
    one = generate(_small("one"), runs_dir=tmp_path, workers=1)
    three = generate(_small("three"), runs_dir=tmp_path, workers=3)
    assert (one / "labels.jsonl").read_bytes() == (three / "labels.jsonl").read_bytes()
    for image in sorted((one / "images").iterdir()):
        assert image.read_bytes() == (three / "images" / image.name).read_bytes()


def test_a_run_is_never_written_over(tmp_path: Path) -> None:
    generate(_small("run"), runs_dir=tmp_path, workers=1)
    with pytest.raises(FileExistsError):
        generate(_small("run"), runs_dir=tmp_path, workers=1)
