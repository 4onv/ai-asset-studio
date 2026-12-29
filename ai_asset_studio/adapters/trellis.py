"""Run TRELLIS Studio in its own interpreter so VRAM is released between assets."""
import json, os, subprocess, sys
from pathlib import Path
from common import job_folder, reference, copy_output

def load(settings):
    root=Path(settings["root"]).resolve()
    if not (root/"worker.py").is_file():
        raise FileNotFoundError(root/"worker.py")
    return root,settings

def prepare(state,task):
    root,cfg=state
    job=job_folder(task).resolve()
    image=reference(task)
    image.save(job/"input.png")
    resolution,tris,size,steps={
        "fast":(512,50000,1024,8),
        "balanced":(512,120000,2048,12),
        "high":(1024,300000,2048,20)
    }[task["options"]["quality"]]
    opts=dict(name=task["name"],height_m=1,seed=int(cfg.get("seed",42)),
              resolution=resolution,triangles=tris,texture_size=size,steps=steps,
              remove_bg=cfg.get("remove_bg",True),texture_method="trellis")
    (job/"settings.json").write_text(json.dumps(opts),encoding="utf8")
    return job

def collect(job,task):
    from PIL import Image
    status=json.loads((job/"status.json").read_text(encoding="utf8"))
    if status["state"]!="done":
        raise RuntimeError(status.get("error","TRELLIS generation incomplete"))
    meta={"model":"TRELLIS.2-4B","studio_job":str(job)}
    if (job/"prepared.png").exists():
        with Image.open(job/"prepared.png") as im:
            alpha=im.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0]<128 and alpha.getbbox():
                alpha.save(job/"mask.png")
                meta["mask"]=str(job/"mask.png")
    copy_output(job/"model.glb",task)
    return meta

def run(state,task):
    root,cfg=state
    job=prepare(state,task)
    env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1")
    result=subprocess.run([sys.executable,"-u",str(root/"worker.py"),str(job)],
        cwd=root,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if result.returncode:
        status=job/"status.json"
        reason=json.loads(status.read_text(encoding="utf8")).get("error") if status.exists() else None
        raise RuntimeError(reason or "TRELLIS failed, see worker.log")
    return collect(job,task)
