"""Persistent Hunyuan3D Paint 2.1 with the existing exact-detail transfer helpers."""
import gc
import os
import sys
import subprocess
from pathlib import Path
from common import offline, lock_backend, job_folder, reference, json_file


def load(settings):
    root=Path(settings["root"])
    lock=lock_backend(root/"outputs/blender_generation.lock")
    try:
        offline()
        os.chdir(root)
        os.environ.update(HF_HOME=str(root/"models"),HF_HUB_CACHE=str(root/"models/hub"),
            HUGGINGFACE_HUB_CACHE=str(root/"models/hub"),TORCH_HOME=str(root/"models/torch"),
            HUNYUAN3D_RENDER_SIZE="768",HUNYUAN3D_TEXTURE_SIZE=str(int(settings.get("texture_size",2048))*2),
            HUNYUAN3D_VIEW_SELECT_SIZE="384",HUNYUAN3D_SKIP_SUPERRES="1",HUNYUAN3D_ENABLE_MR_TEXTURE="1",
            HUNYUAN3D_SKIP_TEXTURE_INPAINT="0",HUNYUAN3D_USE_REMESH="0",BLENDER_EXE=settings["blender"])
        for p in (root,root/"hy3dpaint",Path(settings["helper_dir"])):
            sys.path.insert(0,str(p))
        import torch
        torch.set_num_threads(8)
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        from torchvision_fix import apply_fix
        apply_fix()
        from textureGenPipeline import Hunyuan3DPaintPipeline,Hunyuan3DPaintConfig
        conf=Hunyuan3DPaintConfig(6,int(settings.get("view_size",384)))
        painter=Hunyuan3DPaintPipeline(conf)
        model=painter.models["multiview_model"]
        if hasattr(model,"dino_v2"):
            model.dino_v2.to("cpu")
            encode=model.dino_v2.forward
            def encode_reference(images):
                model.dino_v2.to("cuda")
                try:return encode(images)
                finally:model.dino_v2.to("cpu");torch.cuda.empty_cache()
            model.dino_v2.forward=encode_reference
        model.pipeline.enable_vae_slicing()
        model.pipeline.set_progress_bar_config(disable=False)
        return {"painter":painter,"conf":conf,"settings":settings,"torch":torch,"lock":lock}
    except BaseException:
        lock.close()
        raise


def blender_call(state,script,*args):
    exe=state["settings"]["blender"]
    env=os.environ.copy()
    env.pop("PYTHONHOME",None);env.pop("PYTHONPATH",None)
    # Background Blender must use its own bundled Python, not this AI runtime.
    cmd=[exe,"--background","--factory-startup","--python-exit-code","1","--python",str(script),"--",*map(str,args)]
    subprocess.run(cmd,check=True,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def run(state,task):
    import trimesh
    from project_detail import project
    torch=state["torch"];cfg=state["settings"];job=job_folder(task)
    source=Path(task["input_mesh"])
    original=trimesh.load(source,force="mesh",process=False)
    original_faces=len(original.faces)
    mesh=original
    mesh.visual=trimesh.visual.ColorVisuals(mesh)
    mesh.merge_vertices(merge_tex=True,merge_norm=True);mesh.remove_unreferenced_vertices()
    face_limit=int(cfg.get("face_limit",100000))
    if len(mesh.faces)>face_limit:
        mesh=mesh.simplify_quadric_decimation(face_count=face_limit)
    mesh.visual=trimesh.visual.ColorVisuals(mesh)
    obj=job/"painting_input.obj";mesh.export(obj)
    image=reference(task)
    image.save(job/"reference.png")
    views=max(1,min(6,int(task["options"].get("texture_views",1))))
    state["conf"].max_selected_view_num=views
    torch.cuda.reset_peak_memory_stats()
    painted=job/"textured.obj"
    state["painter"](mesh_path=str(obj),image_path=image,output_mesh_path=str(painted),use_remesh=False,save_glb=False)
    peak=round(torch.cuda.max_memory_allocated()/1e9,2)
    gc.collect();torch.cuda.empty_cache()
    helper=Path(cfg["helper_dir"])
    # The existing detail helper reads request.json and imports the original GLB.
    json_file(job/"request.json",{"mesh":str(source),"source_names":[]})
    blender_call(state,helper/"pack_glb.py",job)
    if not (job/"textured.glb").is_file():raise RuntimeError("PBR GLB packing failed")
    blender_call(state,helper/"detail_blender.py","extract",job)
    project(job)
    blender_call(state,helper/"detail_blender.py","apply",job)
    import json
    detail=json.loads((job/"detail_result.json").read_text())
    # Exact topology is first preserved in the source add-on's .blend library;
    # convert it to the single checkpoint format for the orchestrator.
    blender_call(state,Path(__file__).with_name("detail_to_glb.py"),detail["output"],task["output_mesh"])
    return {"views":views,"view_size":state["conf"].resolution,"texture_size":cfg.get("texture_size",2048),
            "original_faces":original_faces,"proxy_faces":len(mesh.faces),"final_faces":detail["faces"],
            "detail_preserved":True,"full_detail_blend":detail["output"],"peak_vram_gb":peak,
            "transfer_method":detail["method"]}


def unload(state):
    state["lock"].close()
