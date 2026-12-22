"""Exact-state replay and query pixel sampling used in the RoboCasa experiments."""

import mujoco
import numpy as np

from .visibility import render_segmentation_robust


def _set_saved_state(
    model: mujoco.MjModel, data: mujoco.MjData, state: np.ndarray
) -> None:
    expected = 1 + model.nq + model.nv
    if state.shape != (expected,):
        raise ValueError(
            f"state shape {state.shape} is incompatible with 1+nq+nv={expected}"
        )
    data.time = state[0]
    data.qpos[:] = state[1 : 1 + model.nq]
    data.qvel[:] = state[1 + model.nq :]
    mujoco.mj_forward(model, data)


def _sample_query_pixels(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    visual_option: mujoco.MjvOption,
    camera_name: str,
    camera_id: int,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject every visible MuJoCo geom pixel into geom-local coordinates."""
    renderer.update_scene(data, camera=camera_name, scene_option=visual_option)
    depth = renderer.render().copy()
    renderer.update_scene(data, camera=camera_name, scene_option=visual_option)
    segmentation = render_segmentation_robust(renderer)
    geom_at_pixel = segmentation[..., 0]
    object_type = segmentation[..., 1]
    valid = (
        (object_type == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (geom_at_pixel >= 0)
        & (geom_at_pixel < model.ngeom)
    )
    rows, cols = np.nonzero(valid)
    geom_ids = geom_at_pixel[rows, cols].astype(np.int32)
    z = depth[rows, cols].astype(np.float64)
    camera_xyz = np.stack(
        (
            (cols - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (rows - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        ),
        axis=1,
    )
    # MuJoCo cameras use x-right, y-up, -z-forward. The stored intrinsics and
    # pixels use OpenCV/RoboSuite x-right, y-down, z-forward.
    camera_xyz[:, 1:] *= -1.0
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3)
    world_xyz = camera_xyz @ camera_rotation.T + data.cam_xpos[camera_id]
    local_xyz = np.empty_like(world_xyz, dtype=np.float32)
    for geom_id in np.unique(geom_ids):
        mask = geom_ids == geom_id
        delta = world_xyz[mask] - data.geom_xpos[geom_id]
        local_xyz[mask] = delta @ data.geom_xmat[geom_id].reshape(3, 3)
    pixel_uv = np.stack((cols, rows), axis=1).astype(np.int16)
    return local_xyz, geom_ids, pixel_uv
