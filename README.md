# Unified Adversarial Augmentation for Improving Palmprint Recognition

**ICCV 2025** · [Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Jin_Unified_Adversarial_Augmentation_for_Improving_Palmprint_Recognition_ICCV_2025_paper.pdf) · [Quick start](#quick-start) · [Results](#main-results) · [Training](#training) · [Citation](#citation)

## Abstract

Current palmprint recognition models achieve strong performance on constrained datasets, yet exhibit significant limitations in handling challenging palmprint samples with geometric distortions and textural degradations.
Data augmentation is widely adopted to improve model generalization.
However, existing augmentation methods struggle to generate palmprint-specific variations while preserving identity consistency,
leading to suboptimal performance.
To address these problems, we propose a Unified Adversarial Augmentation framework (UAA).
It first utilizes an adversarial training paradigm for palmprint recognition, optimizing for challenging augmented samples by incorporating the feedback from the recognition network.
We enhance palmprint images with both geometric and textual variations.
Specifically, it adopts a spatial transformation module and a new identity-preserving module, which synthesizes palmprints with diverse textural variations while maintaining consistent identity.
For more effective adversarial augmentation, a dynamic sampling strategy is proposed.
Extensive experiments demonstrate the superior performance of our method on both challenging and constrained palmprint datasets.

## Framework

![Training loop, geometric and textural modules, and adversarial search](assets/framework.png)

**UAA-s** (default) applies geometry followed by texture. **UAA-p** applies them to disjoint halves of the batch.

![Original and augmented palmprints from the paper](assets/augmentation.png)

## Quick start

```bash
python -m pip install -r requirements.txt
```

Run geometric augmentation on CPU without data or weights.

```python
import torch
from torch import nn
from uaa import UAA

images = torch.rand(4, 3, 112, 112) * 2 - 1
labels = torch.tensor([0, 1, 2, 0])
backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
augment = UAA(textural=False)
images, labels = augment(images, labels, backbone=backbone, classifier=lambda x, y: x)
```

## Main results

Paper Tables 2 and 3. TAR pairs use FAR 10⁻⁵ and 10⁻⁶, respectively.

### Challenging datasets

| Dataset | Method | TAR @ 10⁻⁵ | TAR @ 10⁻⁶ | Rank-1 | Rank-5 |
|---|---|---:|---:|---:|---:|
| MPD | ArcFace | 0.4677 | 0.4000 | 0.7153 | 0.8126 |
| MPD | UAA-p | 0.7437 | 0.6546 | 0.9308 | 0.9714 |
| MPD | UAA-s | **0.8075** | **0.7289** | **0.9526** | **0.9821** |
| XJTU-UP | ArcFace | 0.6119 | 0.5424 | 0.8846 | 0.9561 |
| XJTU-UP | UAA-p | 0.9228 | 0.8903 | 0.9898 | 0.9977 |
| XJTU-UP | UAA-s | **0.9332** | **0.8917** | **0.9911** | **0.9984** |
| BJTU | ArcFace | 0.5004 | 0.4727 | 0.7557 | 0.8285 |
| BJTU | UAA-p | 0.7953 | 0.7806 | 0.9671 | 0.9870 |
| BJTU | UAA-s | **0.8192** | **0.7892** | **0.9701** | **0.9910** |

### Constrained datasets

| Method | TongJi TAR | PolyU TAR | CASIA TAR |
|---|---:|---:|---:|
| ArcFace | 0.9527 / 0.9288 | 0.9641 / 0.9449 | 0.8753 / 0.8515 |
| UAA-p | **0.9867** / 0.9740 | **0.9858** / **0.9768** | 0.9818 / 0.9747 |
| UAA-s | 0.9864 / **0.9778** | 0.9731 / 0.9585 | **0.9841** / **0.9766** |

## Data and training weights

```text
datasets/recognition-std/train/<dataset>__<identity>/*.png
datasets/recognition-std/eval/<dataset>/<identity>/*.png
weights/generator.pth
weights/identity_encoder.pth
```

Split palm identities 1:1 with no overlap for `mpd`, `xjtu`, `bjtu`, `tongji`, `polyu` and `casia`.
Pool the training subsets with IITD and NTU-CP-v1. Use aligned ROI images.

For UAA-s, UAA-p and texture-only training, download both files from
[GitHub Releases](https://github.com/Ukuer/UAA/releases/tag/v1.0) into `weights/`.

| Checkpoint | Download |
|---|---|
| Palmprint generator | [generator.pth](https://github.com/Ukuer/UAA/releases/download/v1.0/generator.pth) |
| IR-18 identity encoder | [identity_encoder.pth](https://github.com/Ukuer/UAA/releases/download/v1.0/identity_encoder.pth) |

<details>
<summary>SHA-256</summary>

```text
3b869b094f8fb3691a9e0a282031dd26cf7d3b22cada7849813541a1d33ddecb  generator.pth
4dc607b8ab5eec450e4ccc49163cc9e41f267587042be6d4396ad9c4f101e6b7  identity_encoder.pth
```

</details>

## Training

```bash
torchrun --standalone --nproc_per_node=4 train.py --config configs/uaa_s.py
torchrun --standalone --nproc_per_node=4 train.py --config configs/uaa_p.py
torchrun --standalone --nproc_per_node=4 train.py --config configs/baseline.py
```

[Defaults](configs/default.py) · [Ablation configs](configs/ablation/)

### Resume training

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/uaa_s.py --resume runs/uaa/epoch_010.pth
```

Random streams and augmentation momentum restart on resume.

## Evaluation

```bash
python evaluate.py --checkpoint runs/uaa/final_backbone.pth \
  --data-root datasets/recognition-std/eval \
  --paper-datasets --output results/uaa.json
```

The first sorted image per identity serves as gallery. The remaining images are probes.

## Visualization

```bash
python demo.py --image examples/palm.png --checkpoint runs/uaa/final.pth \
  --output outputs/augmentation_comparison.png
```

## Citation

    @inproceedings{jin2025unified,
      title     = {Unified Adversarial Augmentation for Improving Palmprint Recognition},
      author    = {Jin, Jianlong and Zhao, Chenglong and Zhang, Ruixin and Shang, Sheng
                   and Zhao, Yang and Wang, Jun and Zhang, Jingyun and Ding, Shouhong
                   and Jia, Wei and Wu, Yunsheng},
      booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
      year      = {2025},
      pages     = {14141--14151},
      doi       = {10.1109/ICCV51701.2025.01312}
    }

## License

[Apache License 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Copyright (c) 2025 Jianlong Jin and UAA contributors.
