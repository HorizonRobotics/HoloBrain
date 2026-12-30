# HoloBrain model server

Run [model_server.py](model_server.py) on a GPU host with a HoloBrain-0.5
model and a processor exported for your robot. From the repository root, use
the [standard installation](../../README.md#installation) and run

```bash
python3 projects/deploy/model_server.py \
  --model_dir /path/to/model \
  --model_processor robot_processor
```

`--model_dir` should contain `model.safetensors`, `model.config.json` and
the referenced resources. Use `--vlm_ckpt_dir` and `--urdf_dir` to link
external directories as `ckpt/` and `urdf/` when needed.

Replace `robot_processor` with the processor filename, with or without
`.json`. The server looks for it in the model directory and up to two
levels above. You can omit the flag if the model directory contains a
single processor JSON. The processor must match your camera calibration,
joint order and model. Discrete models need virtual joint metadata.
The [RoboTwin and LIBERO processors](../v0.5/README.md#simulator-evaluation)
expect simulator observations.

## HTTP interface

The server listens on all interfaces at port `6050` and accepts
`POST /holobrain`. Use `--port` and `--server_name` to change these defaults.
Use a trusted network because the endpoint has no authentication.

Send `multipart/form-data` with the following fields for each observation.

| Field | Value |
| --- | --- |
| `instruction` | Text instruction |
| `<camera>_color` | RGB `.npy` file, shape `(H, W, 3)`, uint8 |
| `<camera>_depth` | Depth `.npy` file in millimeters, shape `(H, W)` |
| `<camera>_intrinsic` | Camera matrix `.npy` file, shape `(3, 4)` |
| `<group>_state` | JSON text with paired joint names and positions, e.g. `{"name":["joint_a","joint_b"],"position":[0.12,0.34]}` |
| `timestamp_ns` | Optional integer timestamp echoed in the response |

Include every camera listed in `cam_names`. Joint groups must cover
`joint_names` exactly once. The JSON response contains `timestamp_ns`
and one `<group>_actions` array per group in the submitted joint order.
The default interpolation ratio is `200 / 30`. Use `--interpolation 1`
to keep the model prediction rate.

Between episodes, type `r` and press Enter in the server terminal to clear
the previous prediction before the next inference. Run
`python3 projects/deploy/model_server.py --help` for all options.
