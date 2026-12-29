# ktavik-models

Training and evaluation of the models that read Paleo-Hebrew.

The first is a classifier of single glyphs: a 64×64 crop in, one of 22 letters out. It trains on
the crops that `ktavik-synth` cuts out of synthetic lines.

- `ktavik_models.crops` feeds those crops to the network: which crop comes next, how it is
  photographed, and the tensor it becomes.
- `ktavik_models.hands` bends the training letters, as if other hands had written them
  ([ADR-0012](../../docs/adr/0012-bend-the-training-letters-as-if-other-hands-had-written-them.md)).
- `ktavik_models.train` trains a ResNet-18 pretrained on ImageNet on them
  ([ADR-0009](../../docs/adr/0009-fine-tune-a-pretrained-resnet-18-for-single-glyphs.md)) and
  records every training in a local MLflow
  ([ADR-0010](../../docs/adr/0010-track-experiments-with-a-local-mlflow.md)).
- `ktavik_models.scores` scores it letter by letter: the confusion matrix, F1 and macro F1.
- `ktavik_models.held_out` repeats a training with each font held out in turn, to test the network
  on hands it never saw
  ([ADR-0011](../../docs/adr/0011-judge-the-classifier-on-fonts-it-never-saw.md)).
- `ktavik_models.real_hands` tests a finished training on letters that people wrote
  ([ADR-0013](../../docs/adr/0013-test-the-classifier-on-real-hands-written-in-our-ink.md)).
- `ktavik_models.readings` draws what it reads in them, mistakes included.
- `ktavik_models.price` compares its readings of the same letters in a drawing and in photographs,
  letter by letter
  ([ADR-0014](../../docs/adr/0014-price-a-photograph-against-a-drawing-of-the-same-letters.md)),
  or on our clay and on real sherds
  ([ADR-0015](../../docs/adr/0015-steer-the-generator-by-known-letters-on-real-sherds.md)).

```
uv run python -m ktavik_synth.glyphs configs/glyphs-002.toml
uv run python -m ktavik_models.train configs/classifier-balanced.toml
uv run python -m ktavik_models.train configs/classifier-unbalanced.toml
uv run python -m ktavik_models.train configs/classifier-bend-1.5.toml
uv run python -m ktavik_models.held_out configs/classifier-bend-1.5.toml
uv run python -m ktavik_synth.ostraca data/runs/ostraca-001
uv run python -m ktavik_models.real_hands classifier-bend-1.5 data/runs/ostraca-001
uv run python -m ktavik_models.readings classifier-bend-1.5 data/runs/ostraca-001 real-hands.png
uv run python -m ktavik_synth.photographs data/runs/arad-16-001
uv run python -m ktavik_models.price classifier-bend-1.5 data/runs/arad-16-001
uv run python -m ktavik_synth.sherds data/runs/sherds-001
uv run python -m ktavik_models.price classifier-bend-1.5 data/runs/sherds-001
uv run python -m ktavik_synth.glyphs configs/glyphs-003.toml
uv run python -m ktavik_models.train configs/classifier-rough-0.3.toml
uv run python -m ktavik_models.price classifier-rough-0.3 data/runs/sherds-001
uv run python -m ktavik_models.price classifier-rough-0.3 data/runs/arad-16-001
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

## Results

Trained on `glyphs-002`, 153,457 synthetic crops, for five epochs, on an RTX 5070 in under ten
minutes a training. Scored on 4,224 crops of text from four books that training never saw
(2026-12-25):

| test | macro F1 | accuracy |
|---|---:|---:|
| fonts seen in training | 0.994 | 0.996 |
| fonts seen in training, **training letters bent** | 0.989 | 0.993 |
| fonts never seen in training | 0.688 | 0.731 |
| fonts never seen in training, **training letters bent** | **0.812** | **0.832** |

The network reads hands it knows almost without a mistake. In a hand that is new to it, it misread
one letter in four. Bending the letters it trains on, so that no two look alike, brought that down
to one in six. Each of the eight fonts held out in turn:

| held-out font | crops | accuracy | with bent letters |
|---|---:|---:|---:|
| Qumran, Leviticus scroll | 647 | 0.461 | 0.617 |
| Lachish letters | 564 | 0.610 | 0.621 |
| Paleo-Hebrew Abjad, no one inscription | 656 | 0.671 | 0.907 |
| Mesha stele | 497 | 0.797 | 0.891 |
| Noto Sans Phoenician, no one inscription | 589 | 0.817 | 0.932 |
| Ahiram sarcophagus | 404 | 0.861 | 0.864 |
| Siloam inscription | 360 | 0.864 | 0.961 |
| Gezer calendar | 507 | 0.923 | 0.957 |

- The two hands written in ink with a pen, Qumran and Lachish, are the hardest. Some letters of
  Lachish are built differently from every other font, and bending does not help there.
- How strongly to bend was measured too: strengths 0.5, 1, 1.5 and 2 reached an accuracy of 0.761,
  0.808, 0.832 and 0.830.
- **Balancing the letters made no measurable difference** on known fonts: about 17 mistakes against
  25, after one training each.

### Letters that people wrote

720 letters from the Samaria and Arad ostraca, traced by researchers and written in our ink on our
clay, so that only the hand is new (2026-12-25):

| network | Arad, 427 | Samaria, 293 | together |
|---|---:|---:|---:|
| **trained with bent letters** | **0.883** | **0.925** | **0.900** |
| the same, without the Lachish font | 0.796 | 0.884 | 0.832 |
| the same, without bending | 0.742 | 0.860 | 0.790 |

- Fonts it never saw, weighted by the same letters, give 0.865: real hands are no harder for it than
  a new font.
- Bending is worth 11 points on real hands, and was worth 10 on held-out fonts.
- This is not the accuracy on photographs. The shapes are clean and whole, and only 11 of the 22
  letters are among them.

### Letters in photographs

The 118 letters of Arad ostracon 16, published as a drawing and two photographs at one scale, read
by the network trained with bent letters, on smooth clay (2026-12-25) and on clay as grainy as real
sherds (2026-12-29,
[ADR-0016](../../docs/adr/0016-draw-the-clay-as-grainy-as-real-sherds.md)):

| view | smooth clay | rough clay | lost since the drawing | gained |
|---|---:|---:|---:|---:|
| the drawing, in our ink on our clay | 0.653 | 0.669 | | |
| infrared photograph | 0.093 | 0.220 | 58 | 5 |
| colour photograph | 0.034 | 0.195 | 64 | 8 |

The last two columns are those of the network trained on rough clay.

- It does not read photographs yet. Trained on smooth clay it answered samekh to most of these
  letters, and to the bare sherd too. On rough clay it answers samekh to 14 of the 118 in infrared.
  What is left is probably faint ink and crowded letters.
- Rough clay costs nothing on the 720 letters above: 0.893, five letters fewer.
- The drawing itself is harder than the 720 letters above. Those stood alone, and this scribe's crowd
  each other: the boxes of 41% of neighbours overlap, against 4% in the generator's lines.
- One sherd by one scribe says nothing yet about photographs in general.

### Known letters on real sherds

The 22 letters of the eight training fonts, in the same ink, on our clay and on bare parts of three
real sherds. This is the development set that the generator's rougher clay was steered by. The line to
reach, at most 10 points below our clay on each, is 159 letters:

| surface | trained on smooth clay, of 176 | on rough clay |
|---|---:|---:|
| our clay | 176, 176, 176 | 176, 176, 176 |
| Samaria 14 | 156, 158, 162 | 176, 175, 176 |
| Samaria 18 | 93, 93, 106 | 168, 167, 173 |
| Arad 40, in colour | 69, 53, 94 | 174, 173, 175 |

Each score is a training of its own, with another seed. The first of each three is the network that
the other results here are from.

PyTorch comes from its own package index, built for CUDA on Windows and for the CPU elsewhere.
[ADR-0008](../../docs/adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md) says why.
