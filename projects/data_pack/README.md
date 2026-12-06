# HoloBrain LMDB datasets

HoloBrain reads RoboTwin and LIBERO demonstrations through
`RoboTwinLmdbDataset` and `LiberoLmdbDataset`. A dataset path is an LMDB root
containing four separate environments:

```text
/path/to/data/<dataset>/
├── index/   # episode index
├── meta/    # episode metadata and robot states
├── image/   # camera images by frame
└── depth/   # camera depths by frame
```

An episode has `T > 0` synchronized frames. The `index` store identifies
episodes; `meta` stores full-episode arrays and camera information; `image`
and `depth` store individual camera frames. A reader exposes one item per
frame. Keys are UTF-8 strings; values use pickle protocol 4. Read them with
`holobrain.dataset.lmdb.lmdb_wrapper.Lmdb`, or decode raw LMDB values with
`pickle.loads` when the data source is trusted.

When created with the packer in this directory, the episode UUID is
`<task>/<NPZ filename without .npz>`. Episode indices and frame numbers both
start at zero. All benchmarks share these keys:

| Store | Key | Value after decoding |
| --- | --- | --- |
| `index` | `"0"`, `"1"`, ... | dict with `uuid`, `task_name`, `num_steps`, `simulation=True` and optional `BaseIndexData` fields |
| `meta` | `{uuid}/camera_names` | ordered list of camera names |
| `meta` | `{uuid}/instructions` | task instruction string |
| `meta` | `{uuid}/meta_data` | `{"instruction": <instruction>}` |
| `meta` | `{uuid}/extrinsic` | dict of camera name → extrinsic array |
| `meta` | `{uuid}/intrinsic` | dict of camera name → intrinsic array |
| `image` | `{uuid}/{camera}/{frame}` | PNG-encoded BGR image bytes |
| `depth` | `{uuid}/{camera}/{frame}` | benchmark-specific depth representation (below) |

Camera images and depths correspond to the camera order stored in
`camera_names`. The per-benchmark metadata keys, camera poses, and depth
representations are described next.

## LIBERO

Use `LiberoLmdbDataset` from
`holobrain.dataset.libero.libero_lmdb_dataset`. It expects two cameras,
`eye_in_hand` and `agentview`, and the following episode metadata:

| Key in `meta` (prefix with `{uuid}/`) | Value |
| --- | --- |
| `extrinsic` | dict mapping each camera to **camera-to-world** poses `[T,4,4]` |
| `intrinsic` | dict mapping each camera to intrinsics `[T,3,3]` |
| `observation/ee_state` | `[T,6]` end-effector xyz and axis-angle rotation |
| `observation/gripper_state` | `[T,2]` finger positions |
| `action` | `[T,7]` xyz, rotation vector, gripper command |
| `base_intrinsic` | `[T,4,4]` **base-to-world** poses; the name follows the existing reader |

For each camera and frame, `image/{uuid}/{camera}/{frame}` contains PNG
bytes, while `depth/{uuid}/{camera}/{frame}` contains a `float32 [H,W,1]`
array in **metres**. On readback, the LIBERO reader flips images and depths
vertically, removes the depth channel, and inverts the camera-to-world pose
to return `T_world2cam`. Prepare the original images, depths, and calibration
accordingly.

To create this LMDB with `pack.py`, save one `.npz` file per episode. Its
required keys and shapes are:

| NPZ key | Shape / convention |
| --- | --- |
| `image_eye_in_hand`, `image_agentview` | `uint8 [T,H,W,3]` BGR |
| `depth_eye_in_hand`, `depth_agentview` | `[T,H,W]` metres |
| `extrinsic_eye_in_hand`, `extrinsic_agentview` | `[T,4,4]` camera-to-world |
| `intrinsic_eye_in_hand`, `intrinsic_agentview` | `[T,3,3]` |
| `ee_state`, `gripper_state`, `action`, `base_intrinsic` | same shapes and meanings as the `meta` keys above |

For example, after converting your source episode to the listed arrays:

```python
import numpy as np

np.savez("episodes/episode_000.npz", **{
    "image_eye_in_hand": eye_in_hand_bgr,
    "depth_eye_in_hand": eye_in_hand_depth_m,
    "extrinsic_eye_in_hand": eye_in_hand_cam_to_world,
    "intrinsic_eye_in_hand": eye_in_hand_K,
    "image_agentview": agentview_bgr,
    "depth_agentview": agentview_depth_m,
    "extrinsic_agentview": agentview_cam_to_world,
    "intrinsic_agentview": agentview_K,
    "ee_state": ee_state,
    "gripper_state": gripper_state,
    "action": action,
    "base_intrinsic": base_to_world,
})
```

## RoboTwin

Use `RoboTwinLmdbDataset` from
`holobrain.dataset.robotwin.robotwin_lmdb_dataset`. Two supported camera
layouts share the same robot-state metadata and depth encoding:

| Packer benchmark | Cameras in `camera_names` (in order) |
| --- | --- |
| `robotwin` | `front_camera`, `left_camera`, `right_camera`, `head_camera` |
| `robotwin_ur5_wsg` | `left_camera`, `right_camera`, `head_camera` |

| Key in `meta` (prefix with `{uuid}/`) | Value |
| --- | --- |
| `extrinsic` | dict mapping each camera to fixed **world-to-camera** pose `[4,4]` |
| `intrinsic` | dict mapping each camera to fixed intrinsics `[3,3]` |
| `observation/robot_state/joint_positions` | `[T,J]` robot joint positions |
| `observation/robot_state/cartesian_position` | `[T,2,7]` two-arm end-effector states |

For each camera and frame, `image/{uuid}/{camera}/{frame}` contains PNG
bytes. `depth/{uuid}/{camera}/{frame}` contains PNG bytes with **uint16
millimetre** pixels. The reader decodes these pixels and divides by 1000 to
return metres.

To create this LMDB with `pack.py`, the episode NPZ requires the following
arrays for **every camera** in the selected layout:

| NPZ key | Shape / convention |
| --- | --- |
| `image_<camera>` | `uint8 [T,H,W,3]` BGR |
| `depth_<camera>` | `[T,H,W]` metres, finite and in `[0,65.535]` |
| `extrinsic_<camera>` | `[4,4]` world-to-camera |
| `intrinsic_<camera>` | `[3,3]` |
| `joint_positions` | `[T,J]` |
| `cartesian_position` | `[T,2,7]` |

## Using `pack.py`

Install from the repository root (`pip install -e '.[holobrain]'`), then
export the source demonstrations as the benchmark-specific NPZ arrays above.
The packer does not extract simulator episodes or calculate calibration. All
time axes must have the same length, and depth values must be finite and
nonnegative. It validates required keys, image/depth dimensions and ranges,
and calibration shapes before writing. Check that the actual pose, action,
and image conventions match your robot setup and the corresponding reader.

Run these commands from the repository root:

```bash
python projects/data_pack/pack.py libero \
  --input /path/to/libero/episodes \
  --output /path/to/data/libero_goal \
  --task libero_goal \
  --instruction 'Put the object in the basket.'

python projects/data_pack/pack.py robotwin \
  --input /path/to/robotwin/episodes \
  --output /path/to/data/robotwin2_0 \
  --task place_empty_cup \
  --instruction 'Place the empty cup on the mat.'
```

For the three-camera RoboTwin variant, use `robotwin_ur5_wsg` and an output
such as `/path/to/data/robotwin2_0_ur5_wsg`. The packer sorts the input
folder's `*.npz` files by filename. One invocation assigns the same `--task`
and `--instruction` to every episode; run separate invocations for different
tasks or instructions, then give the reader multiple LMDB paths. The output
path must not exist. Packing uses a staging directory so failed runs do not
publish a partial dataset at the requested output path.

For the recipes in [`projects/v0.5`](../v0.5/README.md), set
`HOLOBRAIN_DATA_BASE=/path/to/data`. They look under
`$HOLOBRAIN_DATA_BASE/robotwin2_0`,
`$HOLOBRAIN_DATA_BASE/robotwin2_0_ur5_wsg`, and
`$HOLOBRAIN_DATA_BASE/libero_{goal,object,spatial,10}`.

To check a packed dataset, inspect its episode metadata and read the first
frame:

```python
from holobrain.dataset.lmdb.lmdb_wrapper import Lmdb
from holobrain.dataset.libero.libero_lmdb_dataset import LiberoLmdbDataset

root = "/path/to/data/libero_goal"
index = Lmdb(f"{root}/index", writable=False)
meta = Lmdb(f"{root}/meta", writable=False)
try:
    episode = index[0]
    uuid = episode["uuid"]
    print(episode["num_steps"], meta[f"{uuid}/camera_names"])
    print(meta[f"{uuid}/observation/ee_state"].shape)
finally:
    index.close()
    meta.close()

dataset = LiberoLmdbDataset(paths=root, load_image=True, load_depth=True)
sample = dataset[0]
print(sample["text"], sample["imgs"].shape, sample["depths"].shape)
```

For RoboTwin, replace the reader with `RoboTwinLmdbDataset` from
`holobrain.dataset.robotwin.robotwin_lmdb_dataset` and inspect
`{uuid}/observation/robot_state/cartesian_position` in `meta`.
