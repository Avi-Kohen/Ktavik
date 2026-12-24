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

```
uv run python -m ktavik_synth.glyphs configs/glyphs-002.toml
uv run python -m ktavik_models.train configs/classifier-balanced.toml
uv run python -m ktavik_models.train configs/classifier-unbalanced.toml
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

## Results

Trained on `glyphs-002`, 153,457 synthetic crops, for five epochs, on an RTX 5070 in about ten
minutes each. Scored on 4,224 crops of text from four books that training never saw (2026-12-24):

| training | macro F1 | accuracy | lowest letter |
|---|---:|---:|---|
| letters balanced | 0.994 | 0.996 | pe, 0.954 |
| letters as in the text | 0.992 | 0.994 | gimel, 0.962 |

- **Balancing made no measurable difference.** The two networks are about 17 and 25 mistakes away
  from perfect, after one training each. Tet, the rarest letter, is read without a mistake by
  both.
- **These are synthetic letters in familiar shapes.** The test holds out books, not fonts: all
  eight fonts of the test were also in training. The scores say that the network learned those
  eight hands through damage and a camera. They do not say how it reads a real inscription.
- Both networks read pe as gimel twice. The two letters look alike in this script.

PyTorch comes from its own package index, built for CUDA on Windows and for the CPU elsewhere.
[ADR-0008](../../docs/adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md) says why.
