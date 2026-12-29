"""Executed in background Blender: export the exact-detail object library."""
import sys
from pathlib import Path
import bpy
source,target=sys.argv[sys.argv.index("--")+1:]
bpy.ops.object.select_all(action="SELECT");bpy.ops.object.delete(use_global=False)
with bpy.data.libraries.load(source,link=False) as (src,dst):
    dst.objects=src.objects
objects=[o for o in dst.objects if o is not None and o.type=="MESH"]
if not objects:raise RuntimeError("No detail meshes in source library")
for ob in objects:
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
bpy.context.view_layer.update()
bpy.ops.export_scene.gltf(filepath=target,export_format="GLB",use_selection=True)
if not Path(target).is_file():raise RuntimeError("GLB export failed")
