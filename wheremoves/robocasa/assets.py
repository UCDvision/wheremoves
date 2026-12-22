"""Use archived v0.2 object XML during temporary env creation.

The recorded episode XML replaces the randomly built model before rollout.
Only XML files for that initial construction are copied; mesh and texture files
remain symlinks to identical files in the installed asset directory.
"""

import atexit
import hashlib
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile


def install(archive):
    from robocasa.models.objects import kitchen_object_utils as kitchen
    from robocasa.environments.kitchen import kitchen as kitchen_environment

    models = zipfile.ZipFile(archive)
    atexit.register(models.close)

    cache = Path(tempfile.mkdtemp(prefix="robocasa_v02_eval_assets_"))
    atexit.register(shutil.rmtree, cache, ignore_errors=True)
    original = kitchen.sample_kitchen_object_helper
    prepared = {}
    original_paths = {}

    def sample(*args, **kwargs):
        groups = kwargs.get("groups", args[0] if args else None)
        if isinstance(groups, str) and groups in original_paths:
            if "groups" in kwargs:
                kwargs["groups"] = original_paths[groups]
            else:
                args = (original_paths[groups], *args[1:])
        try:
            options, info = original(*args, **kwargs)
        except ValueError as exc:
            raise ValueError(f"Object registry lookup failed: {groups}") from exc
        source = Path(info["mjcf_path"])
        if source in prepared:
            target = prepared[source]
        else:
            tree = ET.parse(source)
            body = tree.getroot().find("worldbody/body")
            if body is None:
                raise ValueError(f"object asset has no root body: {source}")
            names = {site.get("name") for site in body.findall("site")}
            needed = {"bottom_site", "top_site", "horizontal_radius_site"}
            if needed <= names:
                target = source
            else:
                # This archived version has the v0.2 sizing sites and collision
                # mesh declarations missing from the current raw asset files.
                relative = str(source).split("/objects/objaverse/", 1)[-1]
                if relative == str(source):
                    raise ValueError(f"no archived replacement for {source}")
                member = "objaverse/" + relative
                corrected = ET.fromstring(models.read(member))
                if not needed <= {site.get("name") for site in corrected.iter("site")}:
                    raise ValueError(
                        f"archived asset still lacks sizing sites: {member}"
                    )
                location = (
                    cache / hashlib.sha256(str(source.parent).encode()).hexdigest()[:16]
                )
                location.mkdir()
                for child in source.parent.iterdir():
                    if child.name != "model.xml" and not child.name.endswith(".xml"):
                        (location / child.name).symlink_to(
                            child, target_is_directory=child.is_dir()
                        )
                target = location / "model.xml"
                ET.ElementTree(corrected).write(target, encoding="unicode")
            prepared[source] = target
            original_paths[str(target)] = str(source)
        if target == source:
            return options, info
        # The caller reads sizing sites from info as well as constructing the
        # model from options. Map this temporary path back to the registry
        # above if a placement retry reconstructs the same object.
        return dict(options, mjcf_path=str(target)), dict(info, mjcf_path=str(target))

    kitchen.sample_kitchen_object_helper = sample

    original_sample = kitchen.sample_kitchen_object

    def sample_recorded_object(*args, **kwargs):
        groups = kwargs.get("groups", args[0] if args else None)
        if isinstance(groups, str) and groups.endswith(".xml"):
            # Retrying a fixed XML asset cannot resolve a size mismatch.
            # Skip the size check during setup. The recorded scene XML
            # replaces this temporary model before the rollout.
            if len(args) > 10:
                args = (*args[:10], (None, None, None), *args[11:])
            else:
                kwargs["max_size"] = (None, None, None)
        return original_sample(*args, **kwargs)

    kitchen.sample_kitchen_object = sample_recorded_object
    kitchen_environment.sample_kitchen_object = sample_recorded_object
