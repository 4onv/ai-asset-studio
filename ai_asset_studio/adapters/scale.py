"""RealScale's existing metric MoGe-2 registration with one model load per stage."""
import sys
import importlib.util
import shutil
from pathlib import Path
from common import offline, job_folder, reference


def load(settings):
    offline()
    import torch
    sys.path.insert(0, settings["moge_source"])
    from moge.model.v2 import MoGeModel
    # Reuse exact fit_scale implementation from the installed RealScale addon.
    spec=importlib.util.spec_from_file_location("aias_real_scale_backend",settings["backend"])
    backend=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=MoGeModel.from_pretrained(settings["checkpoint"]).to(device).eval()
    if getattr(model,"scale_head",None) is None:
        raise ValueError("Checkpoint lacks a metric scale head; use MoGe-2")
    return {"model":model,"device":device,"fit":backend.fit_scale,"torch":torch}


def run(state,task):
    import numpy as np
    import cv2
    from PIL import Image
    torch=state["torch"]
    photo=reference(task,use_mask=True)
    photo.thumbnail((768,768))
    rgba=np.asarray(photo);rgb=rgba[...,:3].copy()
    if np.any(rgba[...,3]<128):
        mask=rgba[...,3]>127
        method="SAM foreground mask / alpha"
    else:
        h,w=rgb.shape[:2]; border=max(2,int(min(h,w)*.03))
        if min(h,w)<32:raise ValueError("Image too small for RealScale")
        labels=np.zeros((h,w),np.uint8)
        cv2.grabCut(rgb,labels,(border,border,w-2*border,h-2*border),np.zeros((1,65),np.float64),
                    np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_RECT)
        mask=(labels==1)|(labels==3);method="automatic foreground mask"
    if mask.sum()<100 or mask.mean()>.98:
        raise ValueError("Could not isolate one object for RealScale")
    preview=rgb.copy();preview[~mask]=(preview[~mask]*.2).astype(np.uint8)
    job=job_folder(task);Image.fromarray(preview).save(job/"scale_mask_preview.png")
    tensor=torch.from_numpy(rgb.astype(np.float32)/255).permute(2,0,1).to(state["device"])
    with torch.inference_mode():
        result=state["model"].infer(tensor,resolution_level=3,use_fp16=state["device"]=="cuda")
    points=result["points"].float().cpu().numpy()
    valid=result["mask"].cpu().numpy().astype(bool)
    valid &= mask & np.isfinite(points).all(axis=-1) & (points[...,2]>0)
    target=points[valid]
    if len(target)<100:raise ValueError("Too few valid object points")
    lo,hi=np.percentile(target,[1,99],axis=0)
    target=target[np.all((target>=lo)&(target<=hi),axis=1)]
    import json
    source=np.asarray(json.loads(Path(task["vertices_file"]).read_text(encoding="utf-8")),dtype=np.float64)
    factor,error=state["fit"](source,target)
    if not np.isfinite(factor) or factor<=0:raise ValueError("Invalid estimated scale")
    shutil.copy2(task["input_mesh"],task["output_mesh"])
    # Blender applies this factor uniformly to the GLB, then stores its exact extents.
    return {"meters_per_mesh_unit":float(factor),"alignment_error":float(error),"mask_method":method,
            "warning":"Estimated size from one image, not a physical measurement."}
