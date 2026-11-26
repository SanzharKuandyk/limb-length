# SPDX-License-Identifier: GPL-3.0-or-later

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import isfinite

import bmesh
from mathutils import Vector

from .landmarks import SelectionError, split_landmarks


@dataclass
class Ring:
    edges: tuple
    vertices: frozenset

    def center(self):
        return sum((vertex.co for vertex in self.vertices), Vector((0, 0, 0))) / len(
            self.vertices
        )

    def perimeter(self, world_linear):
        return sum(edge_length(edge, world_linear) for edge in self.edges)

    def contains(self, element):
        return element in self.edges or element in self.vertices

    def guide_points(self):
        return [vertex.co for edge in self.edges for vertex in edge.verts]


def edge_length(edge, world_linear):
    first, last = edge.verts
    return (world_linear @ (last.co - first.co)).length


def selected_rings(mesh, world_linear):
    selected = [edge for edge in mesh.edges if edge.select and not edge.hide]
    incident = defaultdict(list)
    for edge in selected:
        for vertex in edge.verts:
            incident[vertex].append(edge)
    if any(len(edges) != 2 for edges in incident.values()):
        raise SelectionError("Select two separate, closed edge loops")

    rings = []
    visited = set()
    for edge in selected:
        start = edge.verts[0]
        if start in visited:
            continue
        vertices, edges = set(), []
        vertex = start
        while vertex not in vertices:
            vertices.add(vertex)
            edges.append(edge)
            vertex = edge.other_vert(vertex)
            first, second = incident[vertex]
            edge = second if edge == first else first
        rings.append(Ring(tuple(edges), frozenset(vertices)))
        visited.update(vertices)
    if len(rings) != 2:
        raise SelectionError("Select exactly two closed edge loops")

    first, last = rings
    active = mesh.select_history.active
    if first.contains(active) or (
        not last.contains(active) and first.perimeter(world_linear) < last.perimeter(world_linear)
    ):
        first, last = last, first
    return first, last


def partition(first, last):
    """Classify connected regions after cutting the mesh at the two rings."""
    fixed, moving, middle = 1, 2, 3
    boundary = dict.fromkeys(first.vertices, fixed)
    boundary.update(dict.fromkeys(last.vertices, moving))
    regions = {}
    for root in boundary:
        for edge in root.link_edges:
            vertex = edge.other_vert(root)
            if vertex in boundary or vertex in regions:
                continue
            stack = [vertex]
            component = {vertex}
            sides = 0
            while stack:
                vertex = stack.pop()
                for neighbor_edge in vertex.link_edges:
                    neighbor = neighbor_edge.other_vert(vertex)
                    if neighbor in boundary:
                        sides |= boundary[neighbor]
                    elif neighbor not in component:
                        component.add(neighbor)
                        stack.append(neighbor)
            regions.update(dict.fromkeys(component, sides))

    # Reject selections with a path around a ring, such as a tube with a
    # second connection back to the body. Adjacent rings can share faces.
    for ring, outside, opposite in ((first, fixed, last), (last, moving, first)):
        for edge in ring.edges:
            face_regions = []
            for face in edge.link_faces:
                labels = {regions[vertex] for vertex in face.verts if vertex in regions}
                if opposite.vertices.intersection(face.verts):
                    labels.add(middle)
                if not labels:  # An end cap made entirely of ring vertices.
                    labels.add(outside)
                if labels not in ({middle}, {outside}):
                    raise SelectionError("Each loop must separate the segment from the outside mesh")
                face_regions.append(labels.pop())
            if len(face_regions) > 2 or face_regions.count(middle) != 1:
                raise SelectionError("Choose loops that divide a connected tube of faces")

    groups = {fixed: [], moving: [], middle: []}
    for vertex, region in regions.items():
        groups[region].append(vertex)
    return groups[fixed], groups[middle], groups[moving]


def distances_from(ring, middle, world_linear):
    """Shortest geometric edge distances, with every ring vertex as a source."""
    distances = dict.fromkeys(ring.vertices, 0.0)
    order = count()
    queue = [(0.0, next(order), vertex) for vertex in ring.vertices]
    while queue:
        distance, _, vertex = heappop(queue)
        if distance != distances[vertex]:
            continue
        for edge in vertex.link_edges:
            neighbor = edge.other_vert(vertex)
            if neighbor not in middle:
                continue
            candidate = distance + edge_length(edge, world_linear)
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                heappush(queue, (candidate, next(order), neighbor))
    return distances


def ring_weights(first, last, middle, world_linear):
    middle_set = set(middle)
    from_first = distances_from(first, middle_set, world_linear)
    from_last = distances_from(last, middle_set, world_linear)
    weights = {}
    for vertex in middle:
        first_distance, last_distance = from_first[vertex], from_last[vertex]
        total = first_distance + last_distance
        weights[vertex] = first_distance / total if total > 0.0 else 0.5
    return weights


class Segment:
    def __init__(self, obj):
        self.object = obj
        self.data = obj.data
        self.mesh = bmesh.from_edit_mesh(self.data)
        world_linear = obj.matrix_world.to_3x3()
        points = [vertex for vertex in self.mesh.verts if vertex.select and not vertex.hide]
        if "VERT" in self.mesh.select_mode and len(points) == 2:
            first, last = points
            if self.mesh.select_history.active == first:
                first, last = last, first
            self.first, self.last, fixed, weights, moving = split_landmarks(first, last, world_linear)
        else:
            try:
                self.first, self.last = selected_rings(self.mesh, world_linear)
            except SelectionError as error:
                raise SelectionError("In Vertex Select, pick one vertex at each end") from error
            fixed, middle, moving = partition(self.first, self.last)
            fixed.extend(self.first.vertices)
            moving.extend(self.last.vertices)
            weights = ring_weights(self.first, self.last, middle, world_linear)
        self.axis = self.last.center() - self.first.center()
        self.length = (world_linear @ self.axis).length
        if self.length <= 0.0 or not isfinite(self.length):
            raise SelectionError("The two cross-section centers must be at different points")

        self.ends = self.snapshot(fixed), self.snapshot(moving)
        self.hidden_ends = (
            any(vertex.hide for vertex, _ in self.ends[0]),
            any(vertex.hide for vertex, _ in self.ends[1]),
        )
        if any(vertex.hide for vertex in weights):
            raise SelectionError("Unhide the vertices between the markers first")
        self.middle = [(vertex, vertex.co.copy(), weight) for vertex, weight in weights.items()]
        self.preview = None

    @staticmethod
    def snapshot(vertices):
        return [(vertex, vertex.co.copy()) for vertex in vertices]

    def valid(self, obj):
        return self.mesh.is_valid and obj == self.object and obj.data == self.data

    def hidden_at_moving_end(self, swap):
        return self.hidden_ends[0 if swap else 1]

    def set_length(self, percent, swap):
        if self.preview == (percent, swap) or (percent == 100 and self.preview is None):
            return False
        if self.preview is not None:
            _, old_swap = self.preview
            if old_swap != swap or percent == 100:
                for vertex, before in self.ends[0 if old_swap else 1]:
                    vertex.co = before

        displacement = self.axis * ((percent / 100 - 1) * (-1 if swap else 1))
        if percent != 100:
            for vertex, before in self.ends[0 if swap else 1]:
                vertex.co = before + displacement
        for vertex, before, weight in self.middle:
            vertex.co = before + displacement * (1 - weight if swap else weight)
        self.preview = (percent, swap) if percent != 100 else None
        self.mesh.normal_update()
        bmesh.update_edit_mesh(self.data, loop_triangles=True, destructive=False)
        return True
