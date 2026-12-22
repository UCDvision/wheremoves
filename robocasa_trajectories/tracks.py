from __future__ import annotations

import numpy as np


def materialize_tracks(
    local_xyz: np.ndarray,
    point_geom_index: np.ndarray,
    geom_xpos: np.ndarray,
    geom_xmat: np.ndarray,
    point_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Materialize metric world-space tracks without storing them on disk."""
    if point_indices is not None:
        local_xyz = local_xyz[point_indices]
        point_geom_index = point_geom_index[point_indices]
    rotations = geom_xmat[:, point_geom_index]
    translations = geom_xpos[:, point_geom_index]
    return np.einsum("tnij,nj->tni", rotations, local_xyz, optimize=True) + translations


def camera_intrinsics_from_fovy(
    fovy_degrees: np.ndarray | float,
    image_height: np.ndarray | int,
    image_width: np.ndarray | int,
) -> np.ndarray:
    """Build OpenCV-style intrinsics from MuJoCo's vertical field of view.

    Inputs may be scalars or same-shaped arrays (for example, one value per
    camera). The returned shape is ``broadcast_shape + (3, 3)``. RoboSuite
    uses square pixels, so ``fx == fy`` and the principal point is the image
    center.
    """
    fovy, height, width = np.broadcast_arrays(
        np.asarray(fovy_degrees, dtype=np.float64),
        np.asarray(image_height, dtype=np.float64),
        np.asarray(image_width, dtype=np.float64),
    )
    focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
    intrinsics = np.zeros(fovy.shape + (3, 3), dtype=np.float64)
    intrinsics[..., 0, 0] = focal
    intrinsics[..., 1, 1] = focal
    intrinsics[..., 0, 2] = width / 2.0
    intrinsics[..., 1, 2] = height / 2.0
    intrinsics[..., 2, 2] = 1.0
    return intrinsics


def world_to_camera(
    world_xyz: np.ndarray,
    camera_xpos: np.ndarray,
    camera_xmat: np.ndarray,
) -> np.ndarray:
    """Transform metric world points to an OpenCV-style camera frame.

    ``camera_xmat`` is MuJoCo's camera-local-to-world rotation. Camera poses
    must have the same leading dimensions as ``world_xyz`` except for its
    point dimension. For example, world points ``[T, N, 3]`` pair with poses
    ``[T, 3]`` and ``[T, 3, 3]``. The output axes are +x right, +y down, and
    +z forward, matching the recorded RoboSuite RGB arrays.
    """
    world_xyz = np.asarray(world_xyz)
    camera_xpos = np.asarray(camera_xpos)
    camera_xmat = np.asarray(camera_xmat)
    if world_xyz.shape[-1] != 3:
        raise ValueError(f"world_xyz must end in 3, got {world_xyz.shape}")
    if camera_xpos.shape[-1] != 3 or camera_xmat.shape[-2:] != (3, 3):
        raise ValueError(
            f"invalid camera pose shapes: xpos={camera_xpos.shape}, xmat={camera_xmat.shape}"
        )
    delta = world_xyz - camera_xpos[..., None, :]
    mujoco_camera_xyz = np.einsum(
        "...ji,...nj->...ni", camera_xmat, delta, optimize=True
    )
    camera_xyz = np.array(mujoco_camera_xyz, copy=True)
    camera_xyz[..., 1:] *= -1.0
    return camera_xyz


def project_camera_xyz(
    camera_xyz: np.ndarray,
    intrinsics: np.ndarray,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Project camera-frame metric XYZ to floating-point ``(u, v)`` pixels.

    Points at or behind the camera (``z <= min_depth``) are returned as NaN.
    Intrinsics can be one matrix or have leading dimensions matching the
    camera XYZ array (excluding its point and coordinate dimensions).
    """
    camera_xyz = np.asarray(camera_xyz)
    intrinsics = np.asarray(intrinsics)
    if camera_xyz.shape[-1] != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"invalid projection shapes: xyz={camera_xyz.shape}, K={intrinsics.shape}"
        )
    homogeneous = np.matmul(camera_xyz, np.swapaxes(intrinsics, -1, -2))
    depth = camera_xyz[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[..., :2] / homogeneous[..., 2:3]
    return np.where((depth > min_depth)[..., None], pixels, np.nan)


def materialize_camera_tracks(
    local_xyz: np.ndarray,
    point_geom_index: np.ndarray,
    geom_xpos: np.ndarray,
    geom_xmat: np.ndarray,
    camera_xpos: np.ndarray,
    camera_xmat: np.ndarray,
    point_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Materialize persistent tracks in one or more cameras' metric frames.

    A single camera pose ``[T, 3]`` produces ``[T, N, 3]``. A camera bank
    ``[T, C, 3]`` produces ``[T, C, N, 3]``, which is useful for generating
    the three recorded views on demand without storing either dense result.
    """
    world_xyz = materialize_tracks(
        local_xyz,
        point_geom_index,
        geom_xpos,
        geom_xmat,
        point_indices=point_indices,
    )
    if np.asarray(camera_xpos).ndim == world_xyz.ndim:
        world_xyz = np.expand_dims(world_xyz, axis=-3)
    return world_to_camera(world_xyz, camera_xpos, camera_xmat)
