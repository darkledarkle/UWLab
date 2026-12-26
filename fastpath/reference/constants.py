"""Lossless inventory of numeric parameters on the live MJWarp and Newton models."""
from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import torch
import warp as wp


def host(value):
    if hasattr(value, "torch") and not isinstance(value, torch.Tensor):
        value = value.torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, wp.array):
        return value.numpy()
    return np.asarray(value)


def export_constants(u, directory, gpu):
    """Store arrays once by content; constants.json maps every live name back to its array."""
    backend = u.sim.backend_manager.backend
    solver = backend.solver
    scalars, manifest, hashes, unavailable = {}, {}, {}, {}
    archive = zipfile.ZipFile(directory / "constants.npz", "w", zipfile.ZIP_DEFLATED, compresslevel=4)

    def array(name, raw):
        value = np.ascontiguousarray(raw)
        if value.dtype.hasobject:
            unavailable[name] = "object array (non-portable runtime objects)"
            return
        digest = sha256(value.tobytes()).hexdigest()
        key = (digest, str(value.dtype), value.shape)
        if key not in hashes:
            hashes[key] = name
            with archive.open(name + ".npy", "w", force_zip64=True) as output:
                np.lib.format.write_array(output, value, allow_pickle=False)
        manifest[name] = dict(array=hashes[key], shape=value.shape, dtype=str(value.dtype), sha256=digest)

    def save(name, value):
        if value is None or callable(value):
            return
        if isinstance(value, Enum):
            value = value.value
        if isinstance(value, (float, bool, str, int, np.integer, np.floating, np.bool_)):
            value = value.item() if isinstance(value, np.generic) else value
            scalars[name] = str(value) if isinstance(value, float) and not np.isfinite(value) else value
        elif isinstance(value, (wp.array, torch.Tensor, np.ndarray)) or hasattr(value, "_length_"):
            array(name, host(value))
        elif isinstance(value, (tuple, list)):
            if not value:
                scalars[name] = []
            elif all(isinstance(x, (int, float, bool, str, np.generic)) for x in value):
                array(name, np.asarray(value))
            else:
                for i, item in enumerate(value):
                    save(f"{name}/{i}", item)
        elif isinstance(value, SimpleNamespace) or is_dataclass(value):
            for key, item in vars(value).items():
                save(name + "/" + key, item)
        elif isinstance(value, dict):
            for key, item in value.items():
                save(name + "/" + str(key), item)
        else:
            unavailable[name] = type(value).__name__

    def numeric_members(name, obj):
        for key, value in vars(obj).items():
            if isinstance(value, (wp.array, torch.Tensor, np.ndarray, int, float, bool, str)):
                save(f"{name}/{key}", value)

    with archive:
        for f in fields(solver.mjw_model):
            save("mjwarp/" + f.name, getattr(solver.mjw_model, f.name))
        for name, value in vars(backend.model).items():
            if name == "shape_source":
                continue
            if isinstance(value, (wp.array, torch.Tensor, np.ndarray, SimpleNamespace, int, float, bool, str)):
                save("newton/" + name, value)
            elif isinstance(value, (tuple, list)) and all(isinstance(x, (int, float, str)) for x in value):
                save("newton/" + name, value)
        array("newton/filter_pairs", backend.model.shape_collision_filter_pairs_array())
        # Pointer-valued shape_source_ptr only identifies runtime allocations. Preserve actual triangles and SDF samples.
        mesh_ids, source_ids = {}, []
        for mesh in backend.model.shape_source:
            if mesh is None:
                source_ids.append(-1)
                continue
            idx = mesh_ids.setdefault(id(mesh), len(mesh_ids))
            prefix = f"mesh/{idx}"
            if idx not in source_ids:
                for field in ("vertices", "indices", "uvs", "normals", "mass", "inertia", "com", "is_solid",
                              "maxhullvert", "color", "roughness", "metallic", "texture", "texture_transform"):
                    save(f"{prefix}/{field}", getattr(mesh, field, None))
            source_ids.append(idx)
        array("newton/shape_mesh_id", np.asarray(source_ids, dtype=np.int32))
        for i, slots in enumerate(getattr(backend.model, "_texture_sdf_subgrid_start_slots", [])):
            save(f"newton/sdf_subgrid_start_slots/{i}", slots)
        for key in ("_texture_sdf_coarse_textures", "_texture_sdf_subgrid_textures"):
            for i, texture in enumerate(getattr(backend.model, key, [])):
                if texture is not None:
                    data = wp.empty(shape=texture._get_shape(), dtype=texture.dtype, device="cpu")
                    texture.copy_to(data)
                    array(f"newton/{key}/{i}", data.numpy())
        # CPU model carries mesh face/name/topology tables which may be absent from the device model.
        for key in dir(solver.mj_model):
            if not key.startswith("_"):
                value = getattr(solver.mj_model, key)
                if isinstance(value, (np.ndarray, bool, int, float, str, bytes)):
                    save("mujoco/" + key, np.frombuffer(value, np.uint8) if isinstance(value, bytes) else value)
        numeric_members("solver", SimpleNamespace(**{k: v for k, v in vars(solver).items()
                                                     if isinstance(v, (bool, float, str, int))}))
        for obj, name in [(backend.collision_pipeline, "pipeline"),
                          (backend.collision_pipeline.narrow_phase, "narrow_phase"),
                          (backend.collision_pipeline.broad_phase, "broad_phase")]:
            for k, v in vars(obj).items():
                if isinstance(v, (bool, float, str, int)) or k in ("shape_pairs_excluded", "shape_pairs_filtered"):
                    save(name + "/" + k, v)
        for field in ("njmax", "naconmax", "nworld", "njmax_nnz"):
            save("mjwarp_data/" + field, getattr(solver.mjw_data, field, None))
        for k, v in dict(solver_dt=backend.solver_dt, num_substeps=backend.num_substeps,
                         physics_dt=u.physics_dt, policy_dt=u.step_dt, decimation=round(u.step_dt/u.physics_dt),
                         collision_decimation=backend.cfg.collision_decimation, origins=u.scene.env_origins).items():
            save("environment/" + k, v)
        for name, term in u.action_manager._terms.items():
            numeric_members("action/" + name, term)
        for cam in ("side_camera", "wrist_camera"):
            if cam in u.scene.sensors:
                data = u.scene[cam].data
                array(cam + "/intrinsic_matrices", host(data.intrinsic_matrices))
                save(cam + "/resolution", data.image_shape)

    metadata = dict(env_count=u.num_envs, gpu=gpu, scalars=scalars, arrays=manifest,
                    non_numeric_or_opaque_mjwarp_fields=unavailable,
                    epoch="After seeded bank reset, before first action. MJWarp fields are the live solver values.")
    (directory / "constants.json").write_text(json.dumps(metadata, indent=1, allow_nan=False))
