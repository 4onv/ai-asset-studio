"""Run a single backend model once and process every task in its manifest."""
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Worker is run by the existing AI environment, not Blender's Python.
from core import read_json, save_json, is_glb


def clear_transient_gpu_memory():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()


def load_adapter(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("asset_studio_backend", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for symbol in ("load", "run"):
        if not callable(getattr(module, symbol, None)):
            raise TypeError(f"Adapter must implement {symbol}()")
    return module


def main(manifest_path):
    manifest = read_json(manifest_path)
    run_dir = Path(manifest_path).parent
    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    control = run_dir / "control.json"
    status = run_dir / "status.json"
    module = None
    model = None
    loaded = False

    def command():
        try:
            return read_json(control).get("command", "run")
        except (OSError, ValueError):
            return "run"

    try:
        save_json(status, {"state": "loading"})
        module = load_adapter(manifest["adapter"])
        model = module.load(manifest.get("settings", {}))
        loaded = True
        print("Model initialized once for stage.", flush=True)
        for task in manifest["tasks"]:
            while command() == "pause":
                save_json(status, {"state": "paused"})
                time.sleep(0.35)
            if command() == "stop":
                break
            uid = task["id"]
            output = Path(task["output_mesh"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_json(status, {"state": "running", "job": uid})
            try:
                print(f"BEGIN {uid} {task['name']}", flush=True)
                if not Path(task["image"]).is_file():
                    raise FileNotFoundError(task["image"])
                if task["input_mesh"] and not is_glb(task["input_mesh"]):
                    raise ValueError("Missing or invalid upstream GLB.")
                if output.exists():
                    output.unlink()
                result = module.run(model, task)
                if not is_glb(output):
                    raise ValueError("Adapter did not produce a valid GLB at output_mesh.")
                save_json(results / (uid + ".json"), {"ok": True, "output": str(output),
                                                                    "metadata": result or {}})
                print(f"SUCCESS {uid} {task['name']}", flush=True)
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
                save_json(results / (uid + ".json"), {"ok": False, "error": error})
            finally:
                clear_transient_gpu_memory()
        save_json(status, {"state": "stopping" if command() == "stop" else "finished"})
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
        save_json(status, {"state": "fatal", "error": error})
        return 1
    finally:
        if loaded and module and callable(getattr(module, "unload", None)):
            try:
                module.unload(model)
            except Exception:
                traceback.print_exc()
        model = None
        clear_transient_gpu_memory()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
