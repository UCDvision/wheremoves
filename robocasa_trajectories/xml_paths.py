from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path


def _array_string(values: list[float] | tuple[float, ...]) -> str:
    return " ".join(format(float(value), ".17g") for value in values)


def apply_episode_camera_configs(xml: str, ep_meta: dict) -> tuple[str, list[str]]:
    """Apply RoboCasa's per-episode camera overrides to a saved model XML.

    The v0.2 ``*_gentex_im128_randcams`` archives retain the original model XML
    and record the camera randomization separately in ``ep_meta.cam_configs``.
    RoboCasa's image-generation replay applies these values in ``edit_model_xml``.
    Applying the same values here is therefore required for rendered geometry
    pixels to correspond to the archived RGB observations.
    """
    configs = ep_meta.get("cam_configs", {}) if isinstance(ep_meta, dict) else {}
    if not configs:
        return xml, []
    root = ET.fromstring(xml)
    cameras = {
        camera.get("name"): camera
        for camera in root.iter("camera")
        if camera.get("name")
    }
    bodies = {body.get("name"): body for body in root.iter("body") if body.get("name")}
    worldbody = root.find("worldbody")
    applied: list[str] = []
    for name, config in configs.items():
        if not isinstance(config, dict) or "pos" not in config or "quat" not in config:
            continue
        camera = cameras.get(name)
        if camera is None:
            parent_name = config.get("parent_body")
            parent = bodies.get(parent_name) if parent_name else worldbody
            if parent is None:
                continue
            camera = ET.SubElement(parent, "camera", {"name": name, "mode": "fixed"})
            cameras[name] = camera
        camera.set("pos", _array_string(config["pos"]))
        camera.set("quat", _array_string(config["quat"]))
        for key, value in config.get("camera_attribs", {}).items():
            camera.set(str(key), str(value))
        applied.append(name)
    return ET.tostring(root, encoding="unicode"), sorted(applied)


def _suffix_after(path: str, marker: str) -> str | None:
    normalized = path.replace("\\", "/")
    idx = normalized.find(marker)
    if idx < 0:
        return None
    return normalized[idx + len(marker) :].lstrip("/")


def rewrite_asset_paths(
    xml: str,
    robocasa_assets: Path,
    robosuite_assets: Path,
) -> tuple[str, list[str]]:
    """Rewrite machine-specific paths and drop appearance-only assets.

    Textures and materials do not affect geometry or forward kinematics. Removing
    them avoids image I/O during preprocessing while retaining every visual geom.
    """
    root = ET.fromstring(xml)
    for asset in root.findall("asset"):
        for child in list(asset):
            if child.tag in {"texture", "material"}:
                asset.remove(child)
    for elem in root.iter():
        elem.attrib.pop("material", None)
        elem.attrib.pop("texture", None)
    missing: list[str] = []
    for elem in root.iter():
        raw = elem.get("file")
        if not raw:
            continue
        candidate: Path | None = None
        suffix = _suffix_after(raw, "/robocasa/models/assets/")
        if suffix is not None:
            candidate = robocasa_assets / suffix
        else:
            suffix = _suffix_after(raw, "/robosuite/models/assets/")
            if suffix is not None:
                candidate = robosuite_assets / suffix
            elif os.path.isabs(raw):
                candidate = Path(raw)
        if candidate is not None:
            elem.set("file", str(candidate.resolve()))
            if not candidate.exists():
                missing.append(str(candidate))
    return ET.tostring(root, encoding="unicode"), sorted(set(missing))
