# RoboCasa ground-truth trajectories

Extract dense world-space material-point trajectories from saved RoboCasa v0.2 demonstrations. Each trajectory starts at a pixel that sees a MuJoCo visual geom in the query camera. The same geom-local point is replayed across subsequent saved states, including when a surface becomes occluded.

## Setup

Use Python 3.10 or newer. Install the three dependencies for this folder.

```bash
pip install -r robocasa_trajectories/requirements.txt
```

Download a RoboCasa v0.2 `human_im` or `mg_im` task archive with `data/demo_<N>/states`, the `model_file` XML attribute, and the episode metadata. The v0.2 dataset registry links the task archives. Pass the downloaded HDF5 directly with `--archive`. An archive directory can be used when each file is named `<Task>.hdf5` or `<Task>.h5`. [RoboCasa v0.2 dataset guide](https://robocasa.ai/docs/build/html/v0.2/use_cases/using_datasets.html) · [Pinned v0.2 registry](https://github.com/robocasa/robocasa/blob/3756598a5be52e052339bb2d957426e39015c2afb/robocasa/utils/dataset_registry.py)

Use the `robocasa/models/assets` directory from the v0.2 checkout at `3756598a5be52e052339bb2d957426e39015c2afb` with its kitchen assets installed. Use the `robosuite/models/assets` directory from RoboSuite 1.5.1. Only geometry assets referenced by recorded XMLs are read. The [RoboCasa setup instructions](https://github.com/robocasa/robocasa/blob/3756598a5be52e052339bb2d957426e39015c2afb/README.md) include the asset downloader.

## Extract a window

```bash
MUJOCO_GL=egl python -m robocasa_trajectories \
  --archive /path/to/OpenSingleDoor.hdf5 \
  --robocasa-assets /path/to/robocasa/robocasa/models/assets \
  --robosuite-assets /path/to/robosuite/robosuite/models/assets \
  --video-id OpenSingleDoor/demo_1/robot0_agentview_right \
  --frame-index 17 --horizon-length 7 \
  --output outputs/open_single_door.npz
```

- Frames are consecutive and zero-based. The example returns states 17–23. Windows that go past the last saved state produce a bounds error.
- The video ID may use `demo_1` or `episode_000001`. Training index source IDs such as `v02_all_tasks/OpenSingleDoor/episode_000001` work with the corresponding MimicGen archive. Use the human archive for `v02_human` videos. A bare task/demo pair is interpreted within the archive you supply.
- Append a camera name to the ID or pass `--camera`. Camera indices `0`, `1`, and `2` correspond to `robot0_agentview_left`, `robot0_agentview_right`, and `robot0_eye_in_hand`. The default is the left view.
- Use `--depth-visibility` to depth-test later states. With the default, all tracked material points have support for the full horizon, matching the RoboCasa trajectory evaluation. Motion labels use an endpoint displacement threshold of 1 mm.
- For staged inputs, replace `--archive` with `--raw-root` pointing to a directory containing `<Task>/episode_NNNNNN/{model.xml.gz,states.npz,ep_meta.json}`.
- EGL is suitable for headless Linux. On a machine with Mesa EGL, `EGL_PLATFORM=surfaceless` allows software rendering. Other MuJoCo render backends can be selected through `MUJOCO_GL`.

## Output

```python
import numpy as np

with np.load("outputs/open_single_door.npz", allow_pickle=False) as window:
    tracks = window["tracks"]       # (points, states, 3), world XYZ in meters
    pixels = window["xy"]           # (points, 2), query (u, v) pixels
    frames = window["frame_indices"]
```

`visibility` is a boolean `(points, states)` mask and `moving` is a flag per track. `pixel_to_track[v, u]` maps pixels to rows in `tracks`, with `-1` for pixels without a tracked surface. The output includes geom IDs, geom-local XYZ, camera intrinsics, and per-frame camera poses. The [Python function](extract.py) accepts the same options as the command and returns the arrays as a dictionary.
