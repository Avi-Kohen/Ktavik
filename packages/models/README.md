# ktavik-models

Training and evaluation of the models that read Paleo-Hebrew.

The first is a classifier of single glyphs: a 64×64 crop in, one of 22 letters out. It trains on
the crops that `ktavik-synth` cuts out of synthetic lines.

- `ktavik_models.crops` feeds those crops to the network: which crop comes next, how it is
  photographed, and the tensor it becomes.
- `ktavik_models.train` trains a ResNet-18 pretrained on ImageNet on them
  ([ADR-0009](../../docs/adr/0009-fine-tune-a-pretrained-resnet-18-for-single-glyphs.md)) and
  records every training in a local MLflow
  ([ADR-0010](../../docs/adr/0010-track-experiments-with-a-local-mlflow.md)).
- `ktavik_models.scores` scores it letter by letter: the confusion matrix, F1 and macro F1.
- `ktavik_models.held_out` repeats a training with each font held out in turn, to test the network
  on hands it never saw
  ([ADR-0011](../../docs/adr/0011-judge-the-classifier-on-fonts-it-never-saw.md)).

```
uv run python -m ktavik_synth.glyphs configs/glyphs-002.toml
uv run python -m ktavik_models.train configs/classifier-balanced.toml
uv run python -m ktavik_models.train configs/classifier-unbalanced.toml
uv run python -m ktavik_models.held_out configs/classifier-balanced.toml
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

## Results

Trained on `glyphs-002`, 153,457 synthetic crops, for five epochs, on an RTX 5070 in under ten
minutes a training. Scored on 4,224 crops of text from four books that training never saw
(2026-12-24):

| test | macro F1 | accuracy |
|---|---:|---:|
| fonts seen in training, letters balanced | 0.994 | 0.996 |
| fonts seen in training, letters as in the text | 0.992 | 0.994 |
| **fonts never seen in training**, letters balanced | **0.688** | **0.731** |

The network reads hands it knows almost without a mistake, and misreads about one letter in four
in a hand that is new to it. The last row holds out each of the eight fonts in turn:

| held-out font | crops | accuracy | macro F1 |
|---|---:|---:|---:|
| Qumran, Leviticus scroll | 647 | 0.461 | 0.366 |
| Lachish letters | 564 | 0.610 | 0.612 |
| Paleo-Hebrew Abjad, no one inscription | 656 | 0.671 | 0.644 |
| Mesha stele | 497 | 0.797 | 0.781 |
| Noto Sans Phoenician, no one inscription | 589 | 0.817 | 0.755 |
| Ahiram sarcophagus | 404 | 0.861 | 0.840 |
| Siloam inscription | 360 | 0.864 | 0.757 |
| Gezer calendar | 507 | 0.923 | 0.846 |

- **Balancing the letters made no measurable difference** on known fonts: about 17 mistakes against
  25, after one training each.
- The two hands written in ink with a pen, Qumran and Lachish, are the hardest.
- These are still synthetic letters. Real inscriptions are measured next, on a truth set of
  photographs.

PyTorch comes from its own package index, built for CUDA on Windows and for the CPU elsewhere.
[ADR-0008](../../docs/adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md) says why.
