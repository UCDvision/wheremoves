from __future__ import annotations

import numpy as np
from mujoco import _enums, _render

from .tracks import project_camera_xyz, world_to_camera


def render_segmentation_robust(renderer) -> np.ndarray:
    """Render MuJoCo object IDs without assuming ``segid <= scene.ngeom``.

    MuJoCo 3.2.6's high-level renderer allocates its lookup table from
    ``scene.ngeom``. Some RoboCasa scenes use sparse segmentation IDs whose
    maximum equals or exceeds that size, causing an IndexError. This performs
    the same documented ID-color conversion with a lookup sized from the
    actual pixel and scene IDs.
    """
    scene = renderer._scene
    original_flags = scene.flags.copy()
    try:
        scene.flags[_enums.mjtRndFlag.mjRND_SEGMENT] = True
        scene.flags[_enums.mjtRndFlag.mjRND_IDCOLOR] = True
        if renderer._gl_context:
            renderer._gl_context.make_current()
        image = np.empty((renderer.height, renderer.width, 3), dtype=np.uint8)
        _render.mjr_render(renderer._rect, scene, renderer._mjr_context)
        _render.mjr_readPixels(image, None, renderer._rect, renderer._mjr_context)
        image32 = image.astype(np.uint32)
        segmentation_ids = (
            image32[:, :, 0] + image32[:, :, 1] * (2**8) + image32[:, :, 2] * (2**16)
        )
        visible_geoms = [
            geom for geom in scene.geoms[: scene.ngeom] if geom.segid != -1
        ]
        visible_ids = np.array(
            [geom.segid + 1 for geom in visible_geoms], dtype=np.int64
        )
        maximum = int(segmentation_ids.max(initial=0))
        if len(visible_ids):
            maximum = max(maximum, int(visible_ids.max()))
        lookup = np.full((maximum + 1, 2), -1, dtype=np.int32)
        if len(visible_ids):
            lookup[visible_ids, 0] = [geom.objid for geom in visible_geoms]
            lookup[visible_ids, 1] = [geom.objtype for geom in visible_geoms]
        return np.flipud(lookup[segmentation_ids])
    finally:
        np.copyto(scene.flags, original_flags)


def visible_from_depth(
    world_xyz: np.ndarray,
    camera_xpos: np.ndarray,
    camera_xmat: np.ndarray,
    intrinsics: np.ndarray,
    depth_image: np.ndarray,
    absolute_tolerance_m: float = 0.004,
    relative_tolerance: float = 0.01,
) -> np.ndarray:
    """Return image-resolution visibility using a MuJoCo metric depth render."""
    depth_image = np.asarray(depth_image)
    camera_xyz = world_to_camera(
        np.asarray(world_xyz)[None],
        np.asarray(camera_xpos)[None],
        np.asarray(camera_xmat)[None],
    )[0]
    pixels = project_camera_xyz(camera_xyz[None], intrinsics)[0]
    depth = camera_xyz[:, 2]
    height, width = depth_image.shape
    u = np.rint(np.nan_to_num(pixels[:, 0], nan=-1.0)).astype(np.int64)
    v = np.rint(np.nan_to_num(pixels[:, 1], nan=-1.0)).astype(np.int64)
    inside = (
        np.isfinite(pixels).all(axis=1)
        & (depth > 0.0)
        & (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )
    rendered = np.full(len(world_xyz), np.inf, dtype=np.float64)
    rendered[inside] = depth_image[v[inside], u[inside]]
    tolerance = absolute_tolerance_m + relative_tolerance * depth
    return inside & (np.abs(depth - rendered) <= tolerance)


def pack_visibility(visibility: np.ndarray) -> np.ndarray:
    """Pack the point dimension of a boolean visibility tensor."""
    return np.packbits(np.asarray(visibility, dtype=bool), axis=-1, bitorder="little")


def unpack_visibility(packed: np.ndarray, num_points: int) -> np.ndarray:
    """Unpack a visibility tensor saved by :func:`pack_visibility`."""
    return np.unpackbits(
        np.asarray(packed, dtype=np.uint8), axis=-1, count=num_points, bitorder="little"
    ).astype(bool, copy=False)
