"""Replay Im2Flow2Act's saved states with body- and skin-bound query pixels."""

import copy

import mujoco
import numpy as np
from dm_control.mujoco.wrapper import core
from im2flow2act.diffusion_policy.utility.evaluation import build_evaluation_environment


def resize_to_source_grid(out_h, out_w, source_h, source_w):
    y, x = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing="ij")
    source_x = (x + 0.5) * source_w / out_w - 0.5
    source_y = (y + 0.5) * source_h / out_h - 0.5
    return x.reshape(-1), y.reshape(-1), source_x.reshape(-1), source_y.reshape(-1)


def body_names(physics):
    names = []
    for body_id in range(physics.model.nbody):
        try:
            names.append(physics.model.id2name(body_id, "body") or "")
        except Exception:
            names.append("")
    return names


def infer_robot_bodies(body_name_list):
    names = [name.lower() for name in body_name_list]
    return {i for i, name in enumerate(names) if name.startswith("ur5e/")}


def update_skin_vertices(physics, scene):
    # dm_control and the native Python package wrap the same MuJoCo 2.3.7 C API.
    mujoco.mjv_updateSkin(physics.model.ptr, physics.data.ptr, scene)
    return np.asarray(scene.skinvert, dtype=np.float64).reshape(-1, 3).copy()


def bind_skin_rays(
    source_x,
    source_y,
    target_depth,
    intrinsic,
    camera_pose,
    vertices,
    faces,
    point_chunk_size=256,
    barycentric_tolerance=1e-7,
):
    """Bind pixels to the visible skin triangle intersected by their camera ray.

    Rays use camera-space z=1, so their intersection parameter is camera depth.
    When several cloth layers cross a ray, recorded depth selects the rendered
    layer. Pixels whose continuous resize-coordinate ray falls just outside the
    rasterized mesh are returned as misses and can use the geometric fallback.
    """
    source_x = np.asarray(source_x, dtype=np.float64)
    source_y = np.asarray(source_y, dtype=np.float64)
    target_depth = np.asarray(target_depth, dtype=np.float64)
    triangles = np.asarray(vertices, dtype=np.float64)[np.asarray(faces)]
    v0 = triangles[:, 0]
    edge1 = triangles[:, 1] - v0
    edge2 = triangles[:, 2] - v0
    ray_origin = np.asarray(camera_pose[:3, 3], dtype=np.float64)
    camera_directions = np.stack(
        (
            (source_x - intrinsic[0, 2]) / intrinsic[0, 0],
            (source_y - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones_like(source_x),
        ),
        axis=1,
    )
    ray_directions = camera_directions @ camera_pose[:3, :3].T
    tvec = ray_origin - v0
    qvec = np.cross(tvec, edge1)

    chosen_faces = np.full(len(source_x), -1, dtype=np.int32)
    chosen_weights = np.zeros((len(source_x), 3), dtype=np.float32)
    depth_residual = np.full(len(source_x), np.inf, dtype=np.float64)
    for start in range(0, len(source_x), point_chunk_size):
        stop = min(start + point_chunk_size, len(source_x))
        directions = ray_directions[start:stop]
        pvec = np.cross(directions[:, None, :], edge2[None, :, :])
        determinant = np.einsum("fi,pfi->pf", edge1, pvec)
        nonparallel = np.abs(determinant) > 1e-12
        inverse_determinant = np.zeros_like(determinant)
        inverse_determinant[nonparallel] = 1.0 / determinant[nonparallel]
        weight_b = np.einsum("fi,pfi->pf", tvec, pvec) * inverse_determinant
        weight_c = np.einsum("pi,fi->pf", directions, qvec) * inverse_determinant
        depth = np.einsum("fi,fi->f", edge2, qvec)[None, :] * inverse_determinant
        valid = (
            nonparallel
            & (weight_b >= -barycentric_tolerance)
            & (weight_c >= -barycentric_tolerance)
            & (weight_b + weight_c <= 1.0 + barycentric_tolerance)
            & (depth > 0.0)
        )
        score = np.where(
            valid,
            np.abs(depth - target_depth[start:stop, None]),
            np.inf,
        )
        selected = np.argmin(score, axis=1)
        rows = np.arange(stop - start)
        selected_score = score[rows, selected]
        hit = np.isfinite(selected_score)
        output_rows = np.arange(start, stop)[hit]
        selected = selected[hit]
        selected_b = weight_b[rows[hit], selected]
        selected_c = weight_c[rows[hit], selected]
        chosen_faces[output_rows] = selected
        chosen_weights[output_rows] = np.stack(
            (1.0 - selected_b - selected_c, selected_b, selected_c), axis=1
        )
        depth_residual[output_rows] = selected_score[hit]
    return chosen_faces, chosen_weights, depth_residual


def extract_episode(episode, state_indices, env_cfg, intrinsic, camera_pose, scratch):
    info = episode["info"][0]
    qpos = episode["qpos"][:]
    qvel = episode["qvel"][:]
    local_env_cfg = copy.deepcopy(env_cfg)
    local_env_cfg.eval_store_path = str(scratch)
    env = build_evaluation_environment(
        local_env_cfg, info, qpos[state_indices[0]], qvel[state_indices[0]]
    )
    physics = env.mj_physics
    geom_body_ids = np.asarray(physics.model.geom_bodyid).astype(int)

    source_h, source_w = episode["camera_0/depth"].shape[1:3]
    out_h = out_w = 256
    out_x, out_y, source_x, source_y = resize_to_source_grid(
        out_h, out_w, source_h, source_w
    )
    ix = np.clip(np.rint(source_x).astype(int), 0, source_w - 1)
    iy = np.clip(np.rint(source_y).astype(int), 0, source_h - 1)

    first_index = state_indices[0]
    first_depth = episode["camera_0/depth"][first_index]
    first_segmentation = episode["camera_0/segmentation"][first_index]
    geom_ids = first_segmentation[iy, ix, 0].astype(int)
    object_types = first_segmentation[iy, ix, 1].astype(int)
    # MuJoCo object types: geom=5, site=6, skin=10. Sites do not define a
    # rendered material surface and are the only initial pixels omitted.
    rigid_bound = (
        (object_types == 5)
        & (geom_ids >= 0)
        & (geom_ids < len(geom_body_ids))
        & np.isfinite(first_depth[iy, ix])
    )
    skin_bound = (
        (object_types == 10)
        & (geom_ids >= 0)
        & (geom_ids < physics.model.nskin)
        & np.isfinite(first_depth[iy, ix])
    )
    bound = rigid_bound | skin_bound
    body_ids = np.zeros_like(geom_ids)
    body_ids[rigid_bound] = geom_body_ids[geom_ids[rigid_bound]]

    sampled_depth = first_depth[iy, ix]
    cam_x = (source_x - intrinsic[0, 2]) * sampled_depth / intrinsic[0, 0]
    cam_y = (source_y - intrinsic[1, 2]) * sampled_depth / intrinsic[1, 1]
    camera_points = np.stack([cam_x, cam_y, sampled_depth], axis=-1)
    world_points = camera_points @ camera_pose[:3, :3].T + camera_pose[:3, 3]

    physics.data.qpos[:] = qpos[first_index]
    physics.data.qvel[:] = qvel[first_index]
    physics.forward()
    body_positions = np.asarray(physics.data.xpos)
    body_rotations = np.asarray(physics.data.xmat).reshape(-1, 3, 3)
    local_points = np.zeros_like(world_points)
    local_points[rigid_bound] = np.einsum(
        "nij,nj->ni",
        body_rotations[body_ids[rigid_bound]].transpose(0, 2, 1),
        world_points[rigid_bound] - body_positions[body_ids[rigid_bound]],
    )

    skin_scene = core.MjvScene(physics.model) if np.any(skin_bound) else None
    skin_vertex_index = np.full((len(bound), 3), -1, dtype=np.int32)
    skin_barycentric = np.zeros((len(bound), 3), dtype=np.float32)
    if skin_scene is not None:
        initial_skin_vertices = update_skin_vertices(physics, skin_scene)
        skin_faces = np.asarray(physics.model.skin_face, dtype=np.int32)
        for skin_id in np.unique(geom_ids[skin_bound]):
            point_indexes = np.flatnonzero(skin_bound & (geom_ids == skin_id))
            face_start = int(physics.model.skin_faceadr[skin_id])
            face_count = int(physics.model.skin_facenum[skin_id])
            vertex_start = int(physics.model.skin_vertadr[skin_id])
            local_faces = skin_faces[face_start : face_start + face_count]
            vertices = initial_skin_vertices[
                vertex_start : vertex_start + int(physics.model.skin_vertnum[skin_id])
            ]
            face, barycentric, _ = bind_skin_rays(
                source_x[point_indexes],
                source_y[point_indexes],
                sampled_depth[point_indexes],
                intrinsic,
                camera_pose,
                vertices,
                local_faces,
            )
            missed = face < 0
            # A nearest-neighbor-resized segmentation pixel can straddle the
            # continuous camera ray at a cloth silhouette. There is no exact
            # material point for such a query, so keep it explicitly unbound.
            skin_bound[point_indexes[missed]] = False
            point_indexes = point_indexes[~missed]
            face = face[~missed]
            barycentric = barycentric[~missed]
            skin_vertex_index[point_indexes] = local_faces[face] + vertex_start
            skin_barycentric[point_indexes] = barycentric

    bound = rigid_bound | skin_bound
    world_to_camera = np.linalg.inv(camera_pose)
    tracks = np.empty((len(state_indices), out_h * out_w, 3), dtype=np.float32)
    tracks[:, :, 0] = out_x
    tracks[:, :, 1] = out_y
    tracks[:, :, 2] = 0
    for frame, state_index in enumerate(state_indices):
        physics.data.qpos[:] = qpos[state_index]
        physics.data.qvel[:] = qvel[state_index]
        physics.forward()
        body_positions = np.asarray(physics.data.xpos)
        body_rotations = np.asarray(physics.data.xmat).reshape(-1, 3, 3)
        current_world = np.zeros_like(world_points)
        current_world[rigid_bound] = (
            np.einsum(
                "nij,nj->ni",
                body_rotations[body_ids[rigid_bound]],
                local_points[rigid_bound],
            )
            + body_positions[body_ids[rigid_bound]]
        )
        if skin_scene is not None:
            skin_vertices = update_skin_vertices(physics, skin_scene)
            skin_indexes = np.flatnonzero(skin_bound)
            triangles = skin_vertices[skin_vertex_index[skin_indexes]]
            current_world[skin_indexes] = np.einsum(
                "nj,nji->ni", skin_barycentric[skin_indexes], triangles
            )
        homogeneous = np.concatenate(
            [current_world[bound], np.ones((bound.sum(), 1))], axis=1
        )
        camera = homogeneous @ world_to_camera.T
        z = camera[:, 2]
        projected_x = intrinsic[0, 0] * camera[:, 0] / z + intrinsic[0, 2]
        projected_y = intrinsic[1, 1] * camera[:, 1] / z + intrinsic[1, 2]
        resized_x = (projected_x + 0.5) * out_w / source_w - 0.5
        resized_y = (projected_y + 0.5) * out_h / source_h - 0.5
        bound_indices = np.flatnonzero(bound)
        tracks[frame, bound_indices, 0] = resized_x
        tracks[frame, bound_indices, 1] = resized_y

        in_frame = (
            (projected_x >= 0)
            & (projected_x < source_w)
            & (projected_y >= 0)
            & (projected_y < source_h)
            & (z > 0)
        )
        visible = np.zeros(bound.sum(), dtype=bool)
        if in_frame.any():
            vx = np.clip(np.rint(projected_x[in_frame]).astype(int), 0, source_w - 1)
            vy = np.clip(np.rint(projected_y[in_frame]).astype(int), 0, source_h - 1)
            rendered_depth = episode["camera_0/depth"][state_index][vy, vx]
            depth_agrees = np.abs(rendered_depth - z[in_frame]) < 0.015
            visible[np.flatnonzero(in_frame)] = depth_agrees
        tracks[frame, bound_indices, 2] = visible.astype(np.float32)

    names = body_names(physics)
    robot_bodies = infer_robot_bodies(names)
    robot_mask = rigid_bound & np.isin(body_ids, list(robot_bodies))
    # 0=unbound, 1=robot, 2=task object/cloth, 3=fixture, 4=static scene.
    category = np.zeros(len(bound), dtype=np.uint8)
    category[bound] = 4
    category[robot_mask] = 1
    body_names_per_pixel = np.asarray(names, dtype=object)[body_ids]
    object_tokens = ["mug/", "green_plate/", "blue_bowl/", "cloth/"]
    if info.get("object_name"):
        object_tokens.append(f"{info['object_name']}/")
    object_mask = skin_bound | np.asarray(
        [
            any(token in name.lower() for token in object_tokens)
            for name in body_names_per_pixel
        ]
    )
    fixture_mask = np.asarray(
        ["drawer/" in name.lower() for name in body_names_per_pixel]
    )
    category[bound & object_mask & ~robot_mask] = 2
    category[bound & fixture_mask & ~robot_mask] = 3
    physics.free()
    return tracks, bound, robot_mask, category
