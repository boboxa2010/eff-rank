# Effective Rank for Layer Width Selection

<p align="center">
  <a href="docs/report.pdf">Report</a> •
  <a href="docs/main.pdf">Slides</a> •
  <a href="https://github.com/boboxa2010/eff-rank/tree/gpt">GPT experiments</a>
</p>

We study whether the effective rank of activations can help choose layer widths.
We compare rank-based pruning with uniform pruning at the same parameter count
on ResNet-18 and ViT (CIFAR-10) and GPT (Tiny Shakespeare).

## Installation

```bash
git clone https://github.com/boboxa2010/eff-rank.git
cd eff-rank
pip install -r requirements.txt
```

## Usage

Train ResNet-18 on CIFAR-10. For ViT, use `baseline_vit` instead of `baseline_resnet`.

```bash
python train.py -cn baseline_resnet +datasets.val.calibration_size=1000
```

Prune ResNet-18 using Weighted eRank for layer widths and Taylor scores for channel selection.

```bash
python prune.py \
  checkpoint=saved/baseline_resnet18_cifar10_seed42/model_best.pth \
  keep=0.25 allocation=weighted_erank criterion=taylor \
  hydra.run.dir=saved/pruned/resnet18
```

Fine-tune the pruned model or train it from scratch.

```bash
python train.py -cn finetune_resnet --config-dir saved/pruned/resnet18
python train.py -cn scratch --config-dir saved/pruned/resnet18
```

## Credits

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template) and [baby-gpt](https://github.com/boboxa2010/baby-gpt).

[MIT License](LICENSE)
