"""Run with blender --background --factory-startup --python-exit-code 1 --python check_segment.py."""

import sys
from math import cos, pi, sin
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import addon
from addon.segment import Segment, SelectionError


SIDES = 8
RING_COUNT = 7


def create_mesh(torus=False, fold=True, triangulated=False):
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    vertices, faces = [], []
    for ring in range(RING_COUNT):
        for side in range(SIDES):
            angle = side * 2 * pi / SIDES
            radius = 0.4 if ring < 5 else 0.25
            # The last two rings double back so projection alone would miss them.
            x = ring if not fold or ring < 5 else 8 - ring
            y = 0 if not fold or ring < 5 else ring - 4
            vertices.append((x, y + radius * cos(angle), radius * sin(angle)))
    row_count = RING_COUNT if torus else RING_COUNT - 1
    for ring in range(row_count):
        for side in range(SIDES):
            first = ring * SIDES
            second = ((ring + 1) % RING_COUNT) * SIDES
            next_side = (side + 1) % SIDES
            quad = (first + side, first + next_side, second + next_side, second + side)
            if triangulated:
                faces.extend((quad[:3], (quad[0], quad[2], quad[3])))
            else:
                faces.append(quad)
    if not torus:
        faces.append(tuple(reversed(range(SIDES))))
        faces.append(tuple(range(len(vertices) - SIDES, len(vertices))))
    vertices.extend(((4.5, 3, 2), (5, 4, 2.5), (5.5, 5, 2)))
    faces.append(tuple(range(len(vertices) - 3, len(vertices))))

    data = bpy.data.meshes.new("Test mesh")
    data.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("Test mesh", data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj.scale = (1.5, 0.8, 2.0)
    obj.rotation_euler = (0.2, -0.1, 0.7)
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="EDGE")
    return obj


def select_rings(obj, rings, active=None):
    bpy.ops.mesh.select_all(action="DESELECT")
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    for edge in mesh.edges:
        first, last = (vertex.index // SIDES for vertex in edge.verts)
        if first == last and first in rings:
            edge.select_set(True)
            if first == active:
                mesh.select_history.add(edge)
    mesh.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return mesh


def positions(mesh):
    return [vertex.co.copy() for vertex in mesh.verts]


def select_points(obj, first, last):
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_mode(type="VERT")
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    for index in (first, last):
        vertex = mesh.verts[index]
        vertex.select_set(True)
        mesh.select_history.add(vertex)
    mesh.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return mesh


def near(actual, expected):
    assert (actual - expected).length < 1e-5, (actual, expected)


def check_rejected(obj):
    try:
        Segment(obj)
    except SelectionError:
        return
    raise AssertionError("Expected this selection to be rejected")


def check_landmarks():
    obj = create_mesh(triangulated=True)
    mesh = select_points(obj, SIDES, 4 * SIDES)
    original = positions(mesh)
    segment = Segment(obj)
    assert abs(segment.length - 4.5) < 0.001
    assert len(segment.first.guide_points()) > 0
    segment.set_length(95, False)
    for vertex in mesh.verts:
        ring = vertex.index // SIDES
        shift = max(0, min(ring - 1, 3)) * -0.05 if ring < RING_COUNT else 0
        near(vertex.co, original[vertex.index] + Vector((shift, 0, 0)))
    segment.set_length(100, False)
    assert positions(mesh) == original

    select_points(obj, 2 * SIDES, SIDES)
    segment = Segment(obj)
    assert not segment.middle
    assert segment.axis.x < 0
    segment.set_length(95, False)
    near(mesh.verts[SIDES].co, original[SIDES] + Vector((0.05, 0, 0)))
    near(mesh.verts[2 * SIDES].co, original[2 * SIDES])
    segment.set_length(100, False)

    obj = create_mesh(fold=False, triangulated=True)
    mesh = select_points(obj, SIDES, 4 * SIDES + SIDES // 2)
    original = positions(mesh)
    segment = Segment(obj)
    assert abs(segment.axis.x - 3.0) < 0.001
    assert abs(segment.axis.y) < 0.001
    assert bpy.ops.mesh.limb_length("EXEC_DEFAULT", True, percent=110) == {"FINISHED"}
    near(mesh.verts[5 * SIDES].co, original[5 * SIDES] + segment.axis * 0.1)

    select_points(obj, SIDES, RING_COUNT * SIDES)
    check_rejected(obj)


def main():
    addon.register()
    obj = create_mesh()
    mesh = select_rings(obj, (1, 4), active=4)
    original = positions(mesh)
    segment = Segment(obj)
    assert abs(segment.length - 4.5) < 1e-5

    segment.set_length(85, False)
    resized_axis = obj.matrix_world.to_3x3() @ (segment.last.center() - segment.first.center())
    assert abs(resized_axis.length - 4.5 * 0.85) < 1e-5
    for vertex in mesh.verts:
        ring = vertex.index // SIDES
        shift = max(0, min(ring - 1, 3)) * -0.15 if ring < RING_COUNT else 0
        near(vertex.co, original[vertex.index] + Vector((shift, 0, 0)))

    segment.set_length(120, True)
    for vertex in mesh.verts:
        ring = vertex.index // SIDES
        shift = max(0, min(4 - ring, 3)) * -0.2
        near(vertex.co, original[vertex.index] + Vector((shift, 0, 0)))
    segment.set_length(100, True)
    assert positions(mesh) == original

    select_rings(obj, (0, 1), active=1)
    assert abs(Segment(obj).length - 1.5) < 1e-5
    select_rings(obj, (0, 5))
    assert all(vertex.index // SIDES == 5 for vertex in Segment(obj).last.vertices)
    select_rings(obj, (2,), active=2)
    check_rejected(obj)
    mesh = select_rings(obj, (1, 4), active=4)
    mesh.verts[5 * SIDES].hide_set(True)
    assert Segment(obj).hidden_at_moving_end(False)
    assert not Segment(obj).hidden_at_moving_end(True)
    mesh.verts[5 * SIDES].hide_set(False)

    select_rings(obj, (1, 4), active=4)
    bpy.ops.ed.undo_push(message="Before limb adjustment")
    assert bpy.ops.mesh.limb_length("EXEC_DEFAULT", True, percent=85) == {"FINISHED"}
    near(mesh.verts[4 * SIDES].co, original[4 * SIDES] + Vector((-0.45, 0, 0)))
    assert bpy.ops.ed.undo() == {"FINISHED"}
    obj = bpy.context.edit_object
    assert positions(bmesh.from_edit_mesh(obj.data)) == original
    assert bpy.ops.ed.redo() == {"FINISHED"}
    obj = bpy.context.edit_object
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    near(mesh.verts[4 * SIDES].co, original[4 * SIDES] + Vector((-0.45, 0, 0)))

    obj = create_mesh(torus=True)
    select_rings(obj, (1, 4), active=4)
    check_rejected(obj)
    check_landmarks()
    addon.unregister()
    print("Limb Length checks passed")


if __name__ == "__main__":
    main()
