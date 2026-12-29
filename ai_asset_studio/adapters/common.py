"""Shared utilities for adapters running in the existing AI environments."""
import os
import sys
import json
import shutil
from pathlib import Path


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="4")


def add_dll_paths(runtime):
    paths = [Path(runtime)/"Library/bin", Path(runtime)/"Lib/site-packages/torch/lib"]
    os.environ["PATH"] = os.pathsep.join(map(str, paths)) + os.pathsep + os.environ.get("PATH", "")
    return [os.add_dll_directory(str(p)) for p in paths if p.is_dir()] if hasattr(os, "add_dll_directory") else []


def job_folder(task):
    path = Path(task["output_mesh"]).parent / task["id"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def reference(task, use_mask=False):
    from PIL import Image, ImageOps
    with Image.open(task["image"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGBA")
    mask = task.get("sam_mask")
    if use_mask and mask and Path(mask).is_file():
        with Image.open(mask) as im:
            alpha = im.convert("L")
        if alpha.size == image.size:
            image.putalpha(alpha)
    return image


def copy_output(source, task):
    source = Path(source)
    if not source.is_file():
        raise RuntimeError(f"Output was not created: {source}")
    shutil.copy2(source, task["output_mesh"])


def lock_backend(path):
    # Interoperate with the existing local add-ons' Windows locks.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return handle
    except Exception:
        handle.close()
        raise RuntimeError(f"Backend is busy: {path}")


def json_file(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
