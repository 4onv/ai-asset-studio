"""Blender-side normalization, checkpoints, preview collection and layout."""
import hashlib
import math
import os
import uuid
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from .core import STAGES, is_glb
from .layout import arrange


def update():
    bpy.context.view_layer.update()


def bounds(objects):
    update()
    points = [ob.matrix_world @ Vector(corner)
              for ob in objects if ob.type == 'MESH' and len(ob.data.vertices)
              for corner in ob.bound_box]
    if not points:
        raise ValueError("Generated GLB contains no mesh geometry.")
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    dims = high - low
    if not all(math.isfinite(x) for x in (*low, *high)) or max(dims) <= 1e-8:
        raise ValueError("Generated mesh dimensions are invalid.")
    return low, high


def transform(objects, matrix):
    objects = set(objects)
    for ob in objects:
        if ob.parent not in objects:
            ob.matrix_world = matrix @ ob.matrix_world
    update()


def select_objects(objects):
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    for ob in objects:
        ob.hide_set(False)
        ob.select_set(True)
    bpy.context.view_layer.objects.active = next((ob for ob in objects if ob.type == 'MESH'), None)


def imported(path, collection):
    before = set(bpy.data.objects)
    oldcollections = set(bpy.data.collections)
    before_data = {key: set(getattr(bpy.data, key)) for key in ("meshes", "materials", "images", "armatures", "actions", "textures")}
    try:
        bpy.ops.import_scene.gltf(filepath=str(path))
        new = [ob for ob in bpy.data.objects if ob not in before]
        if not new:
            raise ValueError("glTF importer produced no objects.")
        for ob in new:
            if collection not in ob.users_collection:
                collection.objects.link(ob)
            for c in list(ob.users_collection):
                if c != collection:
                    c.objects.unlink(ob)
    except Exception:
        for ob in list(bpy.data.objects):
            if ob not in before:
                bpy.data.objects.remove(ob, do_unlink=True)
        purge(before_data)
        raise
    finally:
        for c in set(bpy.data.collections) - oldcollections:
            if c != collection and not c.objects and not c.children:
                bpy.data.collections.remove(c)
    return new, before_data


def purge(before_data):
    for key in ("meshes", "armatures", "actions", "materials", "textures", "images"):
        store = getattr(bpy.data, key)
        for block in set(store) - before_data[key]:
            if block.users == 0:
                store.remove(block)


def cleanup_collection(collection):
    objects = list(collection.all_objects)
    data = {"meshes": set(), "materials": set(), "images": set(), "armatures": set(), "actions": set(), "textures": set()}
    # Only remove objects owned by this generated collection.
    for ob in objects:
        if ob.type == 'MESH':
            data["meshes"].add(ob.data)
            data["materials"].update(m for m in ob.data.materials if m)
        elif ob.type == 'ARMATURE':
            data["armatures"].add(ob.data)
        bpy.data.objects.remove(ob, do_unlink=True)
    for mat in data["materials"]:
        if mat.use_nodes:
            data["images"].update(n.image for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
    bpy.data.collections.remove(collection)
    for key in ("meshes", "armatures", "materials", "images"):
        store = getattr(bpy.data, key)
        for d in data[key]:
            if d.users == 0:
                store.remove(d)


def export_glb(objects, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + "." + uuid.uuid4().hex[:8] + ".glb")
    try:
        select_objects(objects)
        bpy.ops.export_scene.gltf(filepath=str(temp), export_format='GLB', use_selection=True)
        if not is_glb(temp):
            raise ValueError("Blender GLB export failed.")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def normalize_checkpoint(raw, target, stage, dimensions=None, min_triangles=None, scale_factor=1.0):
    """Write a local-origin GLB, restoring RealScale axis dimensions when needed."""
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    temp_collection = bpy.data.collections.new("AI Studio temporary import")
    bpy.context.scene.collection.children.link(temp_collection)
    objects, before_data = [], None
    try:
        objects, before_data = imported(raw, temp_collection)
        lo, hi = bounds(objects)
        if stage == "scale":
            if not math.isfinite(scale_factor) or scale_factor <= 0:
                raise ValueError("Invalid RealScale factor")
            transform(objects, Matrix.Scale(scale_factor, 4))
            lo, hi = bounds(objects)
        if stage in ("ultra", "paint"):
            if dimensions is None or len(dimensions) != 3:
                raise ValueError("RealScale dimensions are missing.")
            current = hi - lo
            factors = []
            for old, target_size in zip(current, dimensions):
                if old <= 1e-8 or target_size <= 1e-8:
                    # Degenerate planar dimensions cannot be restored by scaling.
                    if abs(old-target_size) > 1e-5:
                        raise ValueError("Refinement produced a degenerate or incompatible axis.")
                    factors.append(1.)
                else:
                    factors.append(target_size / old)
            transform(objects, Matrix.Diagonal((*factors, 1.)))
            lo, hi = bounds(objects)
        anchor = Vector(((lo.x+hi.x)/2, (lo.y+hi.y)/2, lo.z))
        transform(objects, Matrix.Translation(-anchor))
        lo, hi = bounds(objects)
        dims = list(hi-lo)
        triangles = 0
        for obj in objects:
            if obj.type == "MESH":
                obj.data.calc_loop_triangles()
                triangles += len(obj.data.loop_triangles)
        if min_triangles is not None and triangles < min_triangles:
            raise ValueError(f"Paint output reduced geometry to {triangles} triangles (minimum {min_triangles}). Adapt Paint to preserve or bake onto the refined mesh.")
        export_glb(objects, target)
        return dims, triangles
    finally:
        for ob in list(temp_collection.all_objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(temp_collection)
        if before_data is not None:
            purge(before_data)
        for ob in selected:
            if ob.name in bpy.context.view_layer.objects:
                ob.select_set(True)
        if active and active.name in bpy.context.view_layer.objects:
            bpy.context.view_layer.objects.active = active


def parent_collection(queue):
    tag = hashlib.sha256(str(queue.root).encode()).hexdigest()[:12]
    for c in bpy.context.scene.collection.children:
        if c.get("asset_studio_queue") == tag:
            return c
    c = bpy.data.collections.new("AI Asset Studio")
    c["asset_studio_queue"] = tag
    bpy.context.scene.collection.children.link(c)
    return c


def preview_asset(queue, job, stage):
    parent = parent_collection(queue)
    old = next((c for c in parent.children if c.get("asset_studio_job") == job["id"]), None)
    if old and old.get("asset_studio_stage") == stage:
        return
    collection = bpy.data.collections.new(job["name"] + " | " + stage)
    collection["asset_studio_job"] = job["id"]
    collection["asset_studio_stage"] = stage
    parent.children.link(collection)
    try:
        objects, _ = imported(queue.checkpoint(job, stage), collection)
        lo, hi = bounds(objects)
        root = bpy.data.objects.new(job["name"] + " Root", None)
        root.empty_display_type = 'PLAIN_AXES'
        root.empty_display_size = max(.1, min(max(hi-lo)/5, 1.))
        collection.objects.link(root)
        root["asset_studio_root"] = True
        root["asset_studio_dimensions"] = list(hi-lo)
        roots = [o for o in objects if o.parent not in objects]
        for ob in roots:
            matrix = ob.matrix_world.copy()
            ob.parent = root
            ob.matrix_world = matrix
        if stage in ("paint","trellis"):
            collection.asset_mark()
        if old:
            cleanup_collection(old)
    except Exception:
        cleanup_collection(collection)
        raise


def rebuild(queue, gap, columns, mode, final_only=False, final_stage="paint"):
    parent = parent_collection(queue)
    valid = {j["id"] for j in queue.jobs}
    for c in list(parent.children):
        if c.get("asset_studio_job") and c["asset_studio_job"] not in valid:
            cleanup_collection(c)
    for j in queue.jobs:
        done = [s for s in STAGES if j["stages"][s]["state"] == "done"]
        if not done or (final_only and final_stage not in done):
            for c in list(parent.children):
                if c.get("asset_studio_job") == j["id"]:
                    cleanup_collection(c)
            continue
        preview_asset(queue, j, final_stage if final_only else done[-1])
    roots = {}
    for c in parent.children:
        root = next((ob for ob in c.objects if ob.get("asset_studio_root")), None)
        if root is not None:
            roots[c.get("asset_studio_job")] = root
    items = [(j["id"], *roots[j["id"]]["asset_studio_dimensions"][:2])
             for j in queue.jobs if j["id"] in roots]
    positions = arrange(items, gap, columns, mode)
    for uid, pos in positions.items():
        roots[uid].location = pos
    update()
    return parent


def export_combined(queue, gap, columns, mode, final_stage="paint"):
    # New scene contains only completed generated assets and no unrelated user objects.
    parent = rebuild(queue, gap, columns, mode, True, final_stage)
    scene = bpy.data.scenes.new("AI Asset Studio — Completed Assets")
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.
    for collection in parent.children:
        if collection.get("asset_studio_stage") == final_stage:
            scene.collection.children.link(collection)
    target = queue.root / "Completed_Assets.blend"
    try:
        bpy.data.libraries.write(str(target), {scene}, fake_user=True, compress=True)
    finally:
        bpy.data.scenes.remove(scene)
    return target


def export_fbx(queue, job, final_stage="paint"):
    # Export one completed mesh at local origin; no scene layout offset.
    collection = bpy.data.collections.new("AI Studio FBX export")
    bpy.context.scene.collection.children.link(collection)
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    before = None
    try:
        objects, before = imported(queue.checkpoint(job, final_stage), collection)
        select_objects(objects)
        path = queue.job_dir(job) / "Final.fbx"
        bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, axis_forward='-Z', axis_up='Y',
                                 path_mode='COPY', embed_textures=True)
        return path
    finally:
        for ob in list(collection.all_objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(collection)
        if before is not None:
            purge(before)
        for ob in selected:
            if ob.name in bpy.context.view_layer.objects:
                ob.select_set(True)
        if active and active.name in bpy.context.view_layer.objects:
            bpy.context.view_layer.objects.active = active


def sample_vertices(path, limit=12000):
    """Sample actual transformed mesh points for RealScale without touching user objects."""
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    collection = bpy.data.collections.new("AI Studio scale sampling")
    bpy.context.scene.collection.children.link(collection)
    before = None
    try:
        objects, before = imported(path, collection)
        update()
        meshes = [ob for ob in objects if ob.type == "MESH"]
        count = sum(len(ob.data.vertices) for ob in meshes)
        if count < 3:
            raise ValueError("Not enough vertices for RealScale")
        stride = max(1, (count + limit - 1) // limit)
        points = []
        for ob in meshes:
            for i in range(0, len(ob.data.vertices), stride):
                points.append(list(ob.matrix_world @ ob.data.vertices[i].co))
        return points
    finally:
        for ob in list(collection.all_objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(collection)
        if before is not None:
            purge(before)
        for ob in selected:
            if ob.name in bpy.context.view_layer.objects:
                ob.select_set(True)
        if active and active.name in bpy.context.view_layer.objects:
            bpy.context.view_layer.objects.active = active
