# ktavik-models

Training and evaluation of the models that read Paleo-Hebrew.

The first is a classifier of single glyphs: a 64×64 crop in, one of 22 letters out. It trains on
the crops that `ktavik-synth` cuts out of synthetic lines.

- `ktavik_models.crops` feeds those crops to the network: which crop comes next, how it is
  photographed, and the tensor it becomes.

PyTorch comes from its own package index, built for CUDA on Windows and for the CPU elsewhere.
[ADR-0008](../../docs/adr/0008-pytorch-with-cuda-on-windows-and-cpu-elsewhere.md) says why.
