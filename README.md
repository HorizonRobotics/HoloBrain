# HoloBrain

HoloBrain is a family of vision-language-action (VLA) models for robot
manipulation across embodiments, with explicit 3D robot and camera geometry.
This repository provides HoloBrain-0.5 code for RoboTwin and LIBERO data
preparation, training, evaluation, and visualization.

## Releases

| Version | Project homepage | Technical report |
| --- | --- | --- |
| HoloBrain-0 | [Project page](https://horizonrobotics.github.io/robot_lab/holobrain/) | [arXiv:2602.12062](https://arxiv.org/abs/2602.12062) |
| HoloBrain-0.5 | [Project page](https://horizonrobotics.github.io/holobrain-0.5-homepage/) | [arXiv:2611.34449](https://arxiv.org/abs/2611.34449) |

Related project: [UniURDF](https://github.com/HorizonRobotics/UniURDF).

## Installation

Use Python 3.10 or newer with compatible CUDA and PyTorch versions, then install
from the repository root:

```bash
pip install -e '.[holobrain]'
```

## Documentation

| Guide | Contents |
| --- | --- |
| [Data packing and LMDB schema](projects/data_pack/README.md) | RoboTwin and LIBERO episode input and output format |
| [HoloBrain-0.5 guide](projects/v0.5/README.md) | Training, weights, evaluation, and visualization |
| [Model server](projects/deploy/README.md) | Start an HTTP inference server for a real robot |
| [Contributor instructions](AGENTS.md) | Repository layout and development workflow |

Pretrained weights are available for both
[HoloBrain-0.5 continuous](https://huggingface.co/HorizonRobotics/HoloBrain_v0.5)
and [HoloBrain-0.5 discrete](https://huggingface.co/HorizonRobotics/HoloBrain-v0.5-Discrete).
The discrete bundle includes the resources needed for inference.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
