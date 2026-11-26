# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count


class SelectionError(ValueError):
    """The selected geometry cannot safely define a mesh segment."""


@dataclass
class Section:
    intersections: dict
    lines: list
    linear: object

    def point(self, edge):
        first, last = edge.verts
        return first.co.lerp(last.co, self.intersections[edge])

    def guide_points(self):
        return [self.point(edge) for line in self.lines for edge in line]

    def center(self):
        # Weight by the length of each contour segment, so triangulation
        # density on one side does not pull the center off-axis.
        positions = {edge: self.point(edge) for edge in self.intersections}
        center = next(iter(positions.values())).copy()
        total = 0.0
        for first, last in self.lines:
            a, b = positions[first], positions[last]
            weight = (self.linear @ (b - a)).length
            if weight > 0.0:
                total += weight
                center = center.lerp((a + b) / 2, weight / total)
        if total == 0:
            raise SelectionError("A cross-section collapsed to a point. Pick a nearby vertex")
        return center


def shortest_path(first, last, linear):
    """Find a surface route from one landmark to the other."""
    order = count()
    queue = [(0.0, next(order), first)]
    distances = {first: 0.0}
    previous = {}
    while queue:
        distance, _, vertex = heappop(queue)
        if vertex == last:
            route = [last]
            while route[-1] != first:
                route.append(previous[route[-1]])
            return list(reversed(route))
        if distance != distances[vertex]:
            continue
        for edge in vertex.link_edges:
            neighbor = edge.other_vert(vertex)
            if neighbor.hide or not edge.link_faces:
                continue
            candidate = distance + (linear @ (neighbor.co - vertex.co)).length
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                previous[neighbor] = vertex
                heappush(queue, (candidate, next(order), neighbor))
    raise SelectionError("Pick two vertices on the same connected part of the mesh")


def trace_section(route, height, level, linear):
    """Trace only the closed plane intersection crossed by the landmark route."""
    for first, last in zip(route, route[1:]):
        if (height(first) < level) != (height(last) < level):
            seed = next(edge for edge in first.link_edges if edge.other_vert(first) == last)
            break
    else:
        raise SelectionError("Could not find a cross-section between the picked vertices")

    factors = {}
    lines = []
    faces = set()
    pending = [seed]
    while pending:
        edge = pending.pop()
        if edge in factors:
            continue
        if len(edge.link_faces) != 2:
            raise SelectionError("The cross-section meets an open or non-manifold edge")
        first, last = (height(vertex) for vertex in edge.verts)
        factors[edge] = (level - first) / (last - first)
        for face in edge.link_faces:
            if face in faces:
                continue
            crossed = []
            for candidate in face.edges:
                a, b = (height(vertex) for vertex in candidate.verts)
                if (a < level) != (b < level):
                    crossed.append(candidate)
            if len(crossed) != 2:
                raise SelectionError("A cross-section branches across a face. Pick a nearby vertex")
            lines.append(tuple(crossed))
            faces.add(face)
            pending.extend(crossed)
    return Section(factors, lines, linear)


def flood(root, barriers):
    vertices = {root}
    pending = [root]
    while pending:
        vertex = pending.pop()
        for edge in vertex.link_edges:
            if edge in barriers:
                continue
            neighbor = edge.other_vert(vertex)
            if neighbor not in vertices:
                vertices.add(neighbor)
                pending.append(neighbor)
    return vertices


def split_landmarks(first, last, linear):
    guide = linear @ (last.co - first.co)
    if guide.length == 0.0:
        raise SelectionError("Pick vertices at different points along the limb")
    direction = guide.normalized()
    origin = first.co.copy()
    route = shortest_path(first, last, linear)

    def cut_sections(direction):
        heights = {}

        def height(vertex):
            if vertex not in heights:
                heights[vertex] = (linear @ (vertex.co - origin)).dot(direction)
            return heights[vertex]

        distance = height(last)
        # Approach each landmark from the segment so the selected vertex
        # belongs to its rigid side. Avoid exact ties on coplanar edges.
        offset = distance * 1e-5
        if distance <= 0:
            raise SelectionError("Pick vertices farther apart along the limb")
        fixed_cut = trace_section(route, height, offset, linear)
        moving_cut = trace_section(list(reversed(route)), height, distance - offset, linear)
        return fixed_cut, moving_cut, height, distance

    fixed_cut, moving_cut, height, distance = cut_sections(direction)
    centered = linear @ (moving_cut.center() - fixed_cut.center())
    # Refit the direction using the section centers rather than the two
    # surface points, which may sit on different sides of the arm.
    if centered.length > 0.0 and centered.normalized().dot(direction) > 0.5:
        refit = centered.normalized()
        if (refit - direction).length > 1e-4:
            try:
                fixed_cut, moving_cut, height, distance = cut_sections(refit)
            except SelectionError:
                pass  # The original direction still has two closed contours.

    fixed_edges, moving_edges = fixed_cut.intersections.keys(), moving_cut.intersections.keys()
    barriers = fixed_edges | moving_edges
    shared = fixed_edges & moving_edges
    fixed = flood(first, barriers)
    if last in fixed:
        raise SelectionError("The cross-sections do not separate the ends. Pick nearby vertices")
    moving = flood(last, barriers)
    center_seeds = set()
    for edges, outside, opposite in ((fixed_edges, fixed, moving), (moving_edges, moving, fixed)):
        for edge in edges:
            a, b = edge.verts
            if (a in outside) == (b in outside):
                raise SelectionError("The cross-section does not separate the limb at that point")
            inside = b if a in outside else a
            if edge in shared:
                # Both planes can cross the same edge when there are no
                # intermediate vertices, as with adjacent cross-sections.
                if inside not in opposite:
                    raise SelectionError("The cross-sections overlap. Pick nearby vertices")
                continue
            if inside in opposite:
                raise SelectionError("The cross-sections overlap. Pick nearby vertices")
            center_seeds.add(inside)
    middle = flood(next(iter(center_seeds)), barriers) if center_seeds else set()
    if not center_seeds.issubset(middle):
        raise SelectionError("The cross-sections do not bound one connected segment")
    weights = {vertex: min(1.0, max(0.0, height(vertex) / distance)) for vertex in middle}
    return fixed_cut, moving_cut, fixed, weights, moving
