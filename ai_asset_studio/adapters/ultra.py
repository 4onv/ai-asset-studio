"""Retain the existing UltraShape 16GB CPU-offloaded pipeline across assets."""
import os
import sys
import json
from pathlib import Path
from common import offline, add_dll_paths, job_folder, reference, copy_output, lock_backend


def load(settings):
    root=Path(settings["root"])
    lock=lock_backend(root/"outputs/refinement.lock")
    try:
        offline()
        handles=add_dll_paths(settings["sam_runtime"])
        sys.path.insert(0,str(root/"repo"))
        site=root/"runtime/Lib/site-packages"
        if site.is_dir():sys.path.insert(0,str(site))
        import torch
        from omegaconf import OmegaConf
        from ultrashape.utils.misc import instantiate_from_config
        from ultrashape.pipelines import UltraShapePipeline
        config=OmegaConf.load(root/"repo/configs/infer_dit_refine.yaml").model.params
        config.conditioner_config.params.main_image_encoder.kwargs.config=json.loads((root/"models/dino_config.json").read_text())
        weights=torch.load(root/"models/ultrashape_v1.pt",map_location="cpu",weights_only=True,mmap=True)
        models={}
        for name,key in [("vae","vae_config"),("dit","dit_cfg"),("conditioner","conditioner_config")]:
            net=instantiate_from_config(OmegaConf.to_container(config[key],resolve=True))
            net.load_state_dict(weights[name],strict=True)
            models[name]=net.eval().to(dtype=torch.float16)
        del weights
        pipe=UltraShapePipeline(vae=models["vae"],model=models["dit"],conditioner=models["conditioner"],
            scheduler=instantiate_from_config(config.scheduler_cfg),image_processor=instantiate_from_config(config.image_processor_cfg),
            device="cpu",dtype=torch.float16)
        pipe.vae.enable_flashvdm_decoder()
        pipe.enable_model_cpu_offload()
        pipe.device=torch.device("cuda")
        return {"pipeline":pipe,"torch":torch,"lock":lock,"handles":handles,"settings":settings,"session":None}
    except BaseException:
        lock.close()
        raise


def run(state,task):
    import numpy as np
    import trimesh
    from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
    from ultrashape.utils import voxelize_from_point
    torch=state["torch"]
    seed=int(state["settings"].get("seed",42))
    torch.manual_seed(seed);np.random.seed(seed)
    quality=task["options"].get("quality","balanced")
    steps,tokens,resolution={"fast":(8,8192,512),"balanced":(12,16384,512),"high":(12,32768,1024)}.get(quality,(12,16384,512))
    image=reference(task,use_mask=True)
    if image.getextrema()[3]==(255,255):
        os.environ["U2NET_HOME"]=str(Path(state["settings"]["sam_root"])/"models/rembg")
        from rembg import remove,new_session
        if state["session"] is None:state["session"]=new_session("u2net", providers=["CPUExecutionProvider"])
        image=remove(image,session=state["session"])
    job=job_folder(task);image.save(job/"reference.png")
    original=trimesh.load(task["input_mesh"],force="mesh",merge_primitives=True)
    center=original.bounds.mean(axis=0);factor=(original.bounds[1]-original.bounds[0]).max()/(2*.99)
    surface=SharpEdgeSurfaceLoader(num_sharp_points=204800,num_uniform_points=204800)(original.copy(),normalize_scale=.99).to("cuda",dtype=torch.float16)
    _,voxels=voxelize_from_point(surface[:,:,:3],tokens,resolution=128);del surface
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        meshes,latent=state["pipeline"](image=image,voxel_cond=voxels,generator=torch.Generator("cuda").manual_seed(seed),
                box_v=1.,mc_level=0.,octree_resolution=resolution,num_inference_steps=steps,num_chunks=2048)
    mesh=meshes[0]
    if mesh is None or not len(mesh.faces):raise RuntimeError("No refined mesh generated")
    mesh.apply_scale(factor);mesh.apply_translation(center)
    mesh.export(task["output_mesh"])
    return {"steps":steps,"tokens":tokens,"resolution":resolution,"faces":len(mesh.faces),
            "peak_vram_gb":round(torch.cuda.max_memory_allocated()/1e9,2)}


def unload(state):
    state["lock"].close()
