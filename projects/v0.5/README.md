# HoloBrain-0.5

Public RoboTwin and LIBERO recipes for the continuous and discrete
HoloBrain-0.5 models. Run the commands below from `projects/v0.5` after
installing the repository with `pip install -e '.[holobrain]'`. Set
`HOLOBRAIN_DATA_BASE` to the root containing the packaged LMDBs and
`HOLOBRAIN_URDF_BASE` to the root containing the RoboTwin URDFs
(`./weights/urdf` for the released Aloha and UR5-Wsg processors). For training
or the continuous model, download the Qwen3.5-2B pretrained model to
`./ckpt/Qwen3.5-2B` (or set `HOLOBRAIN_CKPT_BASE` to its parent `ckpt/`
directory). The discrete policy download already includes that resource.

## Model variants

| Name | Public config | Published weights |
| --- | --- | --- |
| `holobrain-0.5-continuous` | `configs/config_holobrain_common.py` | Yes |
| `holobrain-0.5-discrete` | `configs/config_holobrain_discrete_common.py` | Yes |

## Weights

The continuous weights and ready-made `model.config.json`, benchmark
processors and sample URDFs are available at
[HorizonRobotics/HoloBrain_v0.5](https://huggingface.co/HorizonRobotics/HoloBrain_v0.5).
Use `huggingface-cli download HorizonRobotics/HoloBrain_v0.5 --local-dir ./weights`
(or `hf download` with a recent Hugging Face CLI). The repository migrates the
published legacy config class names on load. Supply a local Qwen3.5-2B directory
to the policy via `--vlm_ckpt_dir`.

The [discrete policy bundle](https://huggingface.co/HorizonRobotics/HoloBrain-v0.5-Discrete)
includes policy weights, the embedded action tokenizer, Qwen3.5-2B resources,
benchmark processors, inference pipeline configurations, and URDFs. Download
it with `hf download HorizonRobotics/HoloBrain-v0.5-Discrete --local-dir
./weights/discrete`. The separately trained tokenizer checkpoint and its config
are in the `tokenizer/` subdirectory. The default `tokenizer_checkpoint`
points there for training a new policy from scratch; the complete policy
checkpoint already embeds the tokenizer for inference. The public
tokenizer recipe uses causal upsampling, mask-token support, and a 60-hop
joint distance range. The discrete recipe enables two future-chunk MTP heads,
uses action features from VLM layers 0–4, and keeps the full VLM when loading
its checkpoint. RoboTwin reference images require a `reference_img_path` in
the dataset spec. Checkpoints trained with grounding contain extra weights
for that removed branch, which the public model does not load.

## Pack RoboTwin and LIBERO

The packer lives in [projects/data_pack](../data_pack/README.md). Its guide
specifies the per-episode NPZ input schema, the four LMDB stores and their
keys, camera coordinate conventions, and readback examples. From the
repository root:

```bash
python projects/data_pack/pack.py robotwin \
  --input /path/to/robotwin_episodes --output ./projects/v0.5/data/robotwin2_0 \
  --task place_empty_cup --instruction 'Place the empty cup on the mat.'
python projects/data_pack/pack.py libero \
  --input /path/to/libero_goal_episodes --output ./projects/v0.5/data/libero_goal \
  --task libero_goal --instruction 'Put the object in the basket.'
```

Set `HOLOBRAIN_DATA_BASE` to `./projects/v0.5/data` when training or
visualizing the example output.

## Train and export

Both recipes select the same public dataset and deploy specs. Set
`training_datasets` through `--kwargs` to use a subset. Both policy recipes
load their published weights by default; clear `checkpoint` for a fresh run.

```bash
python train.py --config configs/config_holobrain_common.py \
  --kwargs '{"training_datasets": ["robotwin2_0", "libero_goal"]}' \
  --workspace ./workspace/continuous
python export.py --config configs/config_holobrain_common.py \
  --workspace ./workspace/export --dataset_names robotwin2_0,libero

# Stage 1 (optional): train your own action tokenizer.
python train.py --config configs/config_action_tokenizer.py \
  --kwargs '{"checkpoint": null}' --workspace ./workspace/tokenizer
# Stage 2: clear the policy checkpoint; the public tokenizer loads automatically.
python train.py --config configs/config_holobrain_discrete_common.py \
  --kwargs '{"checkpoint": null}' \
  --workspace ./workspace/discrete
```

From the repository root, `projects/v0.5/scripts/train.sh` starts the
continuous recipe. Override its default with `--config
configs/config_holobrain_discrete_common.py` when training the discrete
policy. If you train your own tokenizer, pass its weights using
`--kwargs '{"checkpoint": null, "tokenizer_checkpoint": "/path/to/tokenizer/model.safetensors"}'`
for Stage 2. Set `HOLOBRAIN_DATA_BASE`, `HOLOBRAIN_URDF_BASE` and `HOLOBRAIN_CKPT_BASE`
for your local resources.

Training and exporting require GPU resources and the pretrained VLM. The
published continuous weights are model weights only; they do not include
optimizer state for resuming the original training run.

## Visualize packaged data

Run `projects/v0.5/scripts/vis.sh --dataset_names robotwin2_0 libero_goal`
from the repository root. The script serves the packaged data viewer on
port 7860 by default; pass `--host` and `--port` to change it.

## Simulator evaluation

Use `PYTHONPATH=../..:$PYTHONPATH` for simulator scripts when running without
an editable install. Use the downloaded Hugging Face folder as `model_config`, or use the exported
`workspace/export/model` alongside the generated processor JSONs. Evaluation
requires the corresponding upstream simulator checkout and GPU. The LMDB
packages are used for training and validation; the simulator uses its own tasks.

```bash
python robotwin_eval.py --robotwin_root /path/to/RoboTwin --task_config demo_clean \
  --model_config ./weights --model_processor robotwin2_0_processor \
  --vlm_ckpt_dir ./ckpt/Qwen3.5-2B --urdf_dir ./weights/urdf --test_num 100
python libero_eval.py --libero_root /path/to/LIBERO \
  --model_config ./weights --model_processor libero_processor \
  --vlm_ckpt_dir ./ckpt/Qwen3.5-2B
```

To evaluate the published discrete model, pass `./weights/discrete` as
`--model_config` in the commands above and omit `--vlm_ckpt_dir`. For RoboTwin,
set `--urdf_dir ./weights/discrete/urdf`. The policy already contains the
action tokenizer. Use `--help` on either script for suite selection and
simulator-specific options.
