"""Procedural geometry for the MicroDuck pitch."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from itertools import combinations, pairwise, product

import numpy as np

HALF_LENGTH = 1.8
HALF_WIDTH = 1.2
STRIPE_WIDTH = 2 * HALF_LENGTH / 10
GOAL_HALF_WIDTH = 0.72
GOAL_DEPTH = 0.40
LINE_WIDTH = 0.015
RUNOFF = (HALF_LENGTH + 0.45, HALF_WIDTH + 0.30)
GRASS = ((66, 122, 89), (73, 131, 94))
CHALK = (235, 236, 210)


def _vector(values):
    return " ".join(f"{v:.7g}" for v in values)


def _geom(body, kind, **attributes):
    """Decorative geometry must never affect the ball, the policy or its inertia."""
    return ET.SubElement(
        body, "geom", type=kind, contype="0", conaffinity="0", mass="0", **attributes
    )


def _rgb(color):
    return _vector([*(c / 255 for c in color), 1])


def _box(body, pos, size, color, **attributes):
    return _geom(
        body, "box", pos=_vector(pos), size=_vector(size), rgba=color, **attributes
    )


def _rod(body, start, end, radius, color):
    return _geom(
        body, "capsule", fromto=_vector((*start, *end)), size=str(radius), rgba=color
    )


def _rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _arc(cx, cy, radius, start, end):
    count = math.ceil((end - start) / 5)
    angles = np.radians(np.linspace(start, end, count + 1))
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]


def _markings():
    """Yield the filled XY polygons for the field markings."""
    patterns = [
        _rectangle(-HALF_LENGTH, -HALF_WIDTH, HALF_LENGTH, HALF_WIDTH)
        + [(-HALF_LENGTH, -HALF_WIDTH)],
        [(0, -HALF_WIDTH), (0, HALF_WIDTH)],
        _arc(0, 0, 0.33, 0, 360),
    ]
    penalty_depth, spot_depth, arc_radius = 0.75, 0.50, 0.40
    # Clip the circle at the penalty-area line so both ends of the D meet it.
    arc_half_angle = math.degrees(math.acos((penalty_depth - spot_depth) / arc_radius))
    for side in (-1, 1):
        end = side * HALF_LENGTH
        for depth, width in ((penalty_depth, GOAL_HALF_WIDTH + 0.28), (0.28, GOAL_HALF_WIDTH + 0.07)):
            inner = end - side * depth
            patterns.append(
                [(end, -width), (inner, -width), (inner, width), (end, width)]
            )
        cx = end - side * spot_depth
        facing = 180 if side > 0 else 0
        patterns.append(_arc(cx, 0, arc_radius, facing - arc_half_angle, facing + arc_half_angle))
        yield _arc(cx, 0, 0.017, 0, 360)[:-1]
        for sy in (-1, 1):
            angle = {(1, 1): 180, (1, -1): 90, (-1, 1): 270, (-1, -1): 0}[side, sy]
            patterns.append(_arc(end, sy * HALF_WIDTH, 0.09, angle, angle + 90))
    yield _arc(0, 0, 0.025, 0, 360)[:-1]
    for path in patterns:
        for (x, y), (u, v) in pairwise(path):
            scale = 0.5 * LINE_WIDTH / math.hypot(u - x, v - y)
            dx, dy = (y - v) * scale, (u - x) * scale
            yield [
                (x - dx, y - dy),
                (u - dx, v - dy),
                (u + dx, v + dy),
                (x + dx, y + dy),
            ]


def _mesh(asset, name, vertices, faces):
    return ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=" ".join(map(_vector, vertices)),
        face=" ".join(" ".join(map(str, face)) for face in faces),
    )


def _pitch_surface(asset, world):
    _box(world, (0, 0, -0.011), (*RUNOFF, 0.008), ".17 .32 .22 1", material="grass")
    # Interpolate the direction of the clipped blades across each mowing strip.
    # This keeps the surface continuous even where individual blades are subpixel.
    rng = np.random.default_rng(94)
    for parity, color in enumerate(GRASS):
        vertices, normals, faces = [], [], []
        for i in range(parity, 10, 2):
            x, y = np.meshgrid(
                np.linspace(-HALF_LENGTH + i * STRIPE_WIDTH, -HALF_LENGTH + (i + 1) * STRIPE_WIDTH, 31),
                np.linspace(-HALF_WIDTH, HALF_WIDTH, 181),
            )
            lean = (0.085 if parity else -0.085) + 0.04 * np.sin(
                38 * y + 3 * np.sin(14 * x)
            )
            nx = lean + rng.normal(0, 0.045, x.shape)
            ny = 0.055 * np.sin(47 * x + 18 * y) + rng.normal(0, 0.04, x.shape)
            normal = np.stack((nx, ny, np.ones_like(x)), axis=-1)
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            ids = np.arange(x.size).reshape(x.shape) + len(vertices)
            vertices.extend(np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))))
            normals.extend(normal.reshape(-1, 3))
            a, b, c, d = (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1])
            for corners in ((a, b, c), (a, c, d)):
                faces.extend(np.stack(corners, axis=-1).reshape(-1, 3))
        # Inertia is unused; an underside vertex gives the compiler a 3D hull.
        bottom = len(vertices)
        vertices.append((0, 0, -0.003))
        normals.append((0, 0, -1))
        faces.append((0, bottom, 1))
        name = f"mown_turf_{parity}"
        surface = _mesh(asset, name, vertices, faces)
        surface.set("normal", " ".join(map(_vector, normals)))
        _geom(world, "mesh", mesh=name, rgba=_rgb(color), material="grass")

    # One batched mesh for the paint; touching lines never become physical ridges.
    vertices, faces = [], []
    for polygon in _markings():
        offset = len(vertices)
        n = len(polygon)
        vertices.extend((x, y, z) for z in (0.0015, 0.0025) for x, y in polygon)
        for i in range(1, n - 1):
            faces.append((offset, offset + i + 1, offset + i))
            faces.append((offset + n, offset + n + i, offset + n + i + 1))
        for i in range(n):
            j = (i + 1) % n
            faces.extend(
                (
                    (offset + i, offset + j, offset + n + j),
                    (offset + i, offset + n + j, offset + n + i),
                )
            )
    chalk = _mesh(asset, "chalk_lines", vertices, faces)
    chalk.set("normal", " ".join(["0 0 1"] * len(vertices)))
    _geom(world, "mesh", mesh="chalk_lines", rgba=_rgb(CHALK), material="paint")


def _unit(v):
    return v / np.linalg.norm(v)


def _ball_panels(asset, ball):
    """Truncate an icosahedron, then round each face onto the collision sphere."""
    phi = (1 + math.sqrt(5)) / 2
    ico = np.array(
        [
            np.roll([0, a, b * phi], axis)
            for axis in range(3)
            for a, b in product((-1, 1), repeat=2)
        ]
    )
    neighbors = [
        [j for j in range(12) if np.isclose(np.linalg.norm(v - ico[j]), 2)] for v in ico
    ]
    pentagons = [
        [(2 * ico[i] + ico[j]) / 3 for j in near] for i, near in enumerate(neighbors)
    ]
    hexagons = []
    for a, b, c in combinations(range(12), 3):
        if b in neighbors[a] and c in neighbors[a] and c in neighbors[b]:
            hexagons.append(
                [
                    (2 * ico[i] + ico[j]) / 3
                    for i, j in ((a, b), (b, a), (b, c), (c, b), (c, a), (a, c))
                ]
            )

    # The narrow gap exposes the dark bed below each pair of rolled edges.
    radius = float(ball.find("geom[@name='football']").get("size"))
    _geom(ball, "sphere", size=str(radius - .0014), rgba=".21 .19 .17 1")
    for name, panels, color, material in (
        ("pentagons", pentagons, ".105 .105 .115 1", "dark_leather"),
        ("hexagons", hexagons, ".91 .895 .85 1", "ivory_leather"),
    ):
        vertices, normals, faces = [], [], []
        for corners in panels:
            center = _unit(np.mean(corners, axis=0))
            tangent = _unit(corners[0] - center * np.dot(corners[0], center))
            lateral = np.cross(center, tangent)
            corners = np.array(
                sorted(
                    map(_unit, corners),
                    key=lambda p: math.atan2(np.dot(p, lateral), np.dot(p, tangent)),
                )
            )
            rim = np.roll(corners, -1, axis=0)
            edge_planes = np.cross(corners, rim)
            edge_planes /= np.linalg.norm(edge_planes, axis=1, keepdims=True)
            # Increase sampling near the turned edge, where the surface bends fastest.
            t = np.array(
                [
                    0.085,
                    0.17,
                    0.255,
                    0.34,
                    0.425,
                    0.51,
                    0.595,
                    0.68,
                    0.765,
                    0.84,
                    0.90,
                    0.945,
                    0.978,
                    1.0,
                ]
            )
            blend = np.arange(11) / 11
            edge = (
                corners[:, None] * (1 - blend[:, None]) + rim[:, None] * blend[:, None]
            ).reshape(-1, 3)
            edge /= np.linalg.norm(edge, axis=1, keepdims=True)
            edge = 0.988 * edge + 0.012 * center
            directions = (1 - t[:, None, None]) * center + t[:, None, None] * edge
            directions = np.vstack((center, directions.reshape(-1, 3)))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)

            distance_to_edges = directions @ edge_planes.T
            nearest = np.argmin(distance_to_edges, axis=1)
            signed = np.take_along_axis(distance_to_edges, nearest[:, None], axis=1)
            distance = radius * np.arcsin(np.clip(signed, 0, 1))
            recess = 0.00105 * np.exp(-distance / 0.00135)
            surface = directions * (radius - recess)
            inward = edge_planes[nearest] - signed * directions
            inward /= np.linalg.norm(inward, axis=1, keepdims=True)
            normal = directions - (recess / 0.00135) * inward

            # A deterministic, irregular leather grain in ball-local coordinates.
            # Bake its slopes into the normals, so rotation needs only a rigid transform.
            grain = np.sin(surface * 1460 + 1.4 * np.sin(surface[:, [1, 2, 0]] * 880))
            slope = 0.042 * grain + 0.017 * np.cos(surface[:, [2, 0, 1]] * 2170 + grain)
            normal += slope - directions * (directions * slope).sum(
                axis=1, keepdims=True
            )
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)

            top = len(vertices)
            vertices.extend(surface)
            normals.extend(normal)
            n = len(edge)
            for ring in range(len(t)):
                base = top + 1 + ring * n
                for i in range(n):
                    j = (i + 1) % n
                    if ring == 0:
                        faces.append((top, base + i, base + j))
                    else:
                        faces.extend(
                            (
                                (base - n + i, base + i, base + j),
                                (base - n + i, base + j, base - n + j),
                            )
                        )
            inside = len(vertices)
            vertices.append((radius - .004) * center)
            normals.append(-center)
            faces.extend((inside, base + (i + 1) % n, base + i) for i in range(n))
        panel_mesh = _mesh(asset, name, vertices, faces)
        panel_mesh.set("normal", " ".join(map(_vector, normals)))
        _geom(ball, "mesh", mesh=name, rgba=color, material=material)


STEEL = ".16 .24 .26 1"
CONCRETE = ".38 .42 .42 1"
TRIM = ".96 .66 .26 1"
CREAM = ".85 .86 .76 1"
SEATS = (".10 .25 .30 1", ".13 .35 .38 1", ".53 .29 .17 1")


def _seat_geometry():
    # A single extruded, bent seat shell, shared by all rows.
    profile = [
        (-0.06, 0),
        (0.042, 0),
        (0.065, 0.09),
        (0.060, 0.104),
        (0.049, 0.101),
        (0.032, 0.016),
        (-0.06, 0.014),
    ]
    # Narrower, lower shoulders and a curved back give each moulded seat a lip.
    n = len(profile)
    vertices, faces = [], []
    sections = 9
    for k in range(sections):
        t = 2 * k / (sections - 1) - 1
        for y, z in profile:
            back = max(0, z / 0.104)
            vertices.append(
                (
                    0.050 * t * (1 - 0.09 * back),
                    y + 0.012 * (1 - t * t) * back,
                    z + 0.007 * t * t - 0.019 * abs(t) ** 4 * back,
                )
            )
        if k:
            left, right = (k - 1) * n, k * n
            for i in range(n):
                j = (i + 1) % n
                faces.extend(
                    ((left + i, left + j, right + j), (left + i, right + j, right + i))
                )
    last = (sections - 1) * n
    for a, b, c in [(0, 1, 5), (0, 5, 6), (1, 2, 5), (2, 4, 5), (2, 3, 4)]:
        faces.extend(((a, c, b), (last + a, last + b, last + c)))
    return np.array(vertices), np.array(faces)


def _grandstand(asset, world, pos, angle, half_span, rows, chair):
    stand = ET.SubElement(world, "body", pos=_vector(pos), euler=f"0 0 {angle}")
    bay = 2 * half_span / 3
    seats_per_bay = int((bay - 0.16) / 0.122)
    seat_positions = [[] for _ in SEATS]
    for row in range(rows):
        y = row * 0.185
        z = 0.12 + row * 0.112
        _box(stand, (0, y, z / 2 - 0.015), (half_span, 0.093, z / 2), CONCRETE)
        for bank in range(3):
            cx = (bank - 1) * bay
            start = cx - 0.061 * (seats_per_bay - 1)
            seat_positions[(bank + row // 2) % len(SEATS)].extend(
                (start + index * 0.122, y, z + 0.012) for index in range(seats_per_bay)
            )
            _box(
                stand,
                (cx, y + 0.017, z - 0.005),
                (0.061 * seats_per_bay, 0.012, 0.014),
                STEEL,
            )
        for aisle in (-bay / 2, bay / 2):
            _box(stand, (aisle, y - 0.072, z - 0.013), (0.068, 0.010, 0.003), TRIM)

    # Static shells keep their original triangles and share one draw per colour.
    # Opposite stands instance the same three meshes with different body transforms.
    vertices, faces = chair
    for index, positions in enumerate(seat_positions):
        name = f"seats_{rows}_{index}"
        if asset.find(f"mesh[@name='{name}']") is None:
            copies = np.asarray(positions)[:, None, :] + vertices
            indices = np.arange(len(positions))[:, None, None] * len(vertices) + faces
            _mesh(asset, name, copies.reshape(-1, 3), indices.reshape(-1, 3))
        _geom(stand, "mesh", mesh=name, rgba=SEATS[index])

    back = (rows - 1) * 0.185 + 0.10
    top = 0.32 + rows * 0.125
    for x in np.linspace(-half_span + 0.035, half_span - 0.035, 7):
        _rod(stand, (x, back, 0.07), (x, back, top), 0.014, STEEL)
        _rod(stand, (x, back, top - 0.20), (x, -0.12, top - 0.11), 0.008, STEEL)
        _rod(stand, (x, back, top), (x, -0.14, top - 0.115), 0.012, CREAM)
    # Individual folded canopy bays leave a real shadow gap along each joint.
    for i in range(6):
        x = -half_span + (i + 0.5) * half_span / 3
        depth = back + 0.16
        _box(
            stand,
            (x, (back - 0.16) / 2, top - 0.053),
            (half_span / 6 - 0.003, depth / 2, 0.012),
            CREAM,
            euler=_vector((math.degrees(math.atan2(0.115, depth)), 0, 0)),
        )
        _box(
            stand,
            (x, -0.12, top - 0.132),
            (half_span / 6 * 0.72, 0.012, 0.006),
            ".96 .90 .78 1",
            material="lamp",
        )
    _box(stand, (0, -0.165, top - 0.112), (half_span, 0.014, 0.022), STEEL)
    _box(stand, (0, -0.180, top - 0.11), (half_span, 0.003, 0.006), TRIM)
    _rod(
        stand,
        (-half_span, back, top - 0.25),
        (half_span, back, top - 0.25),
        0.009,
        STEEL,
    )


def _lighting_tower(world, x, y):
    tower = ET.SubElement(
        world,
        "body",
        pos=_vector((x, y, 0)),
        euler=f"0 0 {math.degrees(math.atan2(-x, y))}",
    )
    for dx in (-0.048, 0.048):
        for dy in (-0.033, 0.033):
            _rod(tower, (dx, dy, 0), (dx * 0.60, dy * 0.60, 1.36), 0.008, STEEL)
    for i in range(7):
        z = i * 0.18
        w0 = 0.048 * (1 - 0.4 * z / 1.36)
        w1 = 0.048 * (1 - 0.4 * (z + 0.18) / 1.36)
        _rod(tower, (-w0, -w0 * 0.69, z), (w1, -w1 * 0.69, z + 0.18), 0.004, CREAM)
        _rod(tower, (w0, -w0 * 0.69, z), (-w1, -w1 * 0.69, z + 0.18), 0.004, CREAM)
    array = ET.SubElement(tower, "body", pos="0 0 1.38", euler="18 0 0")
    _box(array, (0, 0, 0), (0.198, 0.029, 0.065), STEEL)
    for cx in (-0.143, -0.048, 0.048, 0.143):
        for cz in (-0.029, 0.029):
            _box(
                array,
                (cx, -0.031, cz),
                (0.039, 0.005, 0.022),
                "1 .89 .70 1",
                material="lamp",
            )


def _goal_net(asset, goal):
    # Batch the four net panels into one shared mesh. The four invisible boxes
    # in pitch.xml handle contacts independently of how densely the net is woven.
    height, spacing, radius = .64, .02, .0017
    vertices, faces = [], []

    def strand(start, end):
        axis = _unit(np.subtract(end, start))
        perpendicular = np.array([0., 1., 0.]) if axis[2] else np.array([0., 0., 1.])
        tangent = np.cross(axis, perpendicular)
        angles = np.arange(6) * (math.tau / 6)
        ring = radius * (np.cos(angles)[:, None] * perpendicular + np.sin(angles)[:, None] * tangent)
        first = len(vertices)
        vertices.extend(start + ring)
        vertices.extend(end + ring)
        for i in range(6):
            a, b = first + i, first + (i + 1) % 6
            faces.extend(((a, b, b + 6), (a, b + 6, a + 6)))
        for i in range(1, 5):
            faces.extend(((first, first + i + 1, first + i),
                          (first + 6, first + 6 + i, first + 7 + i)))

    w, d = GOAL_HALF_WIDTH, GOAL_DEPTH
    for y in np.linspace(-w, w, round(2 * w / spacing) + 1):
        strand((d, y, 0), (d, y, height))
        strand((0, y, height), (d, y, height))
    for z in np.linspace(0, height, round(height / spacing) + 1)[:-1]:
        strand((d, -w, z), (d, w, z))
        for y in (-w, w):
            strand((0, y, z), (d, y, z))
    for x in np.linspace(0, d, round(d / spacing) + 1)[1:-1]:
        strand((x, -w, height), (x, w, height))
        for y in (-w, w):
            strand((x, y, 0), (x, y, height))
    _mesh(asset, "goal_net", vertices, faces)
    _geom(goal, "mesh", mesh="goal_net", rgba=".80 .84 .84 1")


def populate_pitch(root):
    asset, world = root.find("asset"), root.find("worldbody")
    _goal_net(asset, world.find(".//body[@name='goal']"))
    _pitch_surface(asset, world)
    _ball_panels(asset, world.find("./body[@name='football']"))
    chair = _seat_geometry()
    for side in (-1, 1):
        _grandstand(
            asset, world, (0, side * (HALF_WIDTH + .86), 0), 0 if side > 0 else 180, HALF_LENGTH + .4, 5, chair
        )
        _grandstand(
            asset, world, (side * (HALF_LENGTH + .75), 0, 0), -90 if side > 0 else 90, HALF_WIDTH + .34, 4, chair
        )
        for sy in (-1, 1):
            _lighting_tower(world, side * (HALF_LENGTH + .65), sy * (HALF_WIDTH + .65))

    for side in (-1, 1):
        for end in (False, True):
            angle = (-90 if side > 0 else 90) if end else (0 if side > 0 else 180)
            origin = (side * (RUNOFF[0] - .044), 0, 0) if end else (0, side * (RUNOFF[1] - .044), 0)
            board = ET.SubElement(
                world, "body", pos=_vector(origin), euler=f"0 0 {angle}"
            )
            half = RUNOFF[1] - .06 if end else RUNOFF[0] - .05
            for x in np.linspace(-half, half, 9):
                _box(board, (x, 0, 0.070), (0.002, 0.002, 0.058), STEEL)
            for x in (-0.65 * half, 0.65 * half):
                for j in range(3):
                    _box(
                        board,
                        (x + j * 0.03, -0.001, 0.075),
                        (0.006, 0.002, 0.027),
                        TRIM,
                        euler="0 32 0",
                    )
    _sky_dome(asset, world)


def _sky_dome(asset, world):
    # A closed shell has an inward-facing surface for the head camera.
    vertices, faces = [], []
    meridians = 48
    elevations = np.radians(np.linspace(-25, 86, 12))
    for radius in (13.0, 13.1):
        for el in elevations:
            for i in range(meridians):
                az = math.tau * i / meridians
                vertices.append(
                    (
                        radius * math.cos(el) * math.cos(az),
                        radius * math.cos(el) * math.sin(az),
                        radius * math.sin(el),
                    )
                )
    count = len(vertices) // 2
    for j in range(len(elevations) - 1):
        for i in range(meridians):
            a = j * meridians + i
            b = j * meridians + (i + 1) % meridians
            c, d = b + meridians, a + meridians
            faces.extend(
                (
                    (a, c, b),
                    (a, d, c),
                    (a + count, b + count, c + count),
                    (a + count, c + count, d + count),
                )
            )
    for i in range(meridians):
        j = (i + 1) % meridians
        faces.extend(((i, j, j + count), (i, j + count, i + count)))
    last = count - meridians
    for i in range(1, meridians - 1):
        faces.extend(
            (
                (last, last + i + 1, last + i),
                (last + count, last + count + i, last + count + i + 1),
            )
        )
    _mesh(asset, "sky_shell", vertices, faces)
    ET.SubElement(
        asset,
        "material",
        name="sky",
        rgba=".49 .59 .66 1",
        emission=".68",
        specular="0",
    )
    _geom(world, "mesh", name="sky_shell", mesh="sky_shell", material="sky")
