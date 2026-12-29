"""Resolve the actual previously installed add-ons and environments."""
from pathlib import Path
import os
import json
import bpy
import addon_utils
from .core import STAGES, LABELS, default_config, save_json


def addon_dir(name):
    # Existing addons were installed as legacy packages in Blender 5.1's scripts/addons.
    for module in addon_utils.modules():
        module_name=getattr(module,"__name__","").rsplit(".",1)[-1]
        file=getattr(module,"__file__",None)
        if module_name==name and file and Path(file).is_file():
            return Path(file).parent
    paths=list(addon_utils.paths())
    user_scripts=bpy.utils.user_resource("SCRIPTS")
    if user_scripts:paths.append(str(Path(user_scripts)/"addons"))
    for path in paths:
        folder=Path(path)/name
        if (folder/"__init__.py").is_file():return folder
    raise FileNotFoundError(f"Existing Blender add-on {name} was not found")


def existing_root(scene,name,default):
    props=getattr(scene,name,None)
    value=getattr(props,"root","") if props else ""
    if value:
        p=Path(bpy.path.abspath(value))
        if p.is_dir():return p
    return default


def required(paths):
    for p in paths:
        if not Path(p).exists():raise FileNotFoundError(str(p))


def connect(queue,scene,ai_root):
    from .core import read_json
    root=Path(ai_root)
    sam=existing_root(scene,"sam3d_local",root/"SAM3D")
    ultra=existing_root(scene,"ultrashape_local",root/"UltraShape")
    paint=existing_root(scene,"hunyuan_paint_local",root/"Hunyuan3D 2.1")
    runtime=sam/"runtime/.pixi/envs/sam3dobjects-nodes"
    sam_python=runtime/"python.exe"
    adapter_dir=Path(__file__).parent/"adapters"
    config=default_config()
    errors={}
    for stage in STAGES:
        try:
            if stage=="trellis":
                cwd=root/"TRELLIS-Studio"
                python=cwd/".venv/Scripts/python.exe"
                required([python,cwd/"worker.py",cwd/"models/trellis2/pipeline.json",cwd/"engine/trellis2"])
                settings={"root":str(cwd),"seed":42,"remove_bg":True}
            elif stage=="scale":
                folder=addon_dir("real_scale")
                path=folder/"backend_config.json"
                local=json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
                props=getattr(scene,"real_scale",None)
                for key in ("python","moge_source","checkpoint"):
                    value=getattr(props,key,"") if props else ""
                    if value:local[key]=bpy.path.abspath(value)
                    if not local.get(key):raise ValueError(f"RealScale: set {key} in its existing Backend settings")
                    value=os.path.expandvars(os.path.expanduser(str(local[key])))
                    local[key]=str(Path(value).resolve())
                required([local["python"],local["moge_source"],local["checkpoint"],folder/"backend.py"])
                python=Path(local["python"]);cwd=folder
                settings={"moge_source":local["moge_source"],"checkpoint":local["checkpoint"],"backend":str(folder/"backend.py")}
            elif stage=="ultra":
                required([sam_python,ultra/"repo/configs/infer_dit_refine.yaml",ultra/"models/ultrashape_v1.pt",ultra/"models/dino_config.json"])
                python=sam_python;cwd=ultra
                settings={"root":str(ultra),"sam_root":str(sam),"sam_runtime":str(runtime),"seed":42}
            else:
                folder=addon_dir("hunyuan_paint_local")
                python=paint/"venv/Scripts/python.exe";cwd=paint
                required([python,paint/"hy3dpaint/textureGenPipeline.py",folder/"pack_glb.py",
                          folder/"detail_blender.py",folder/"project_detail.py",bpy.app.binary_path])
                settings={"root":str(paint),"helper_dir":str(folder),"blender":str(bpy.app.binary_path),
                          "view_size":384,"texture_size":2048,"face_limit":100000}
            config["backends"][stage]={"python":str(python),"adapter":str(adapter_dir/f"{stage}.py"),
                                       "cwd":str(cwd),"mode":"persistent","settings":settings}
        except Exception as exc:
            errors[stage]=str(exc)
    config["connection_errors"]=errors
    save_json(queue.config_path,config)
    return errors
