"""Transfer the compiled pitch once. Live updates contain rigid poses and camera frusta."""

import gzip
import json
import struct

import mujoco
import numpy as np

from .simulation import _projection


def _pack_mesh(model, index, attributes):
    verts = model.mesh_vertadr[index]
    normals = model.mesh_normaladr[index]
    start = model.mesh_faceadr[index]
    faces = slice(start, start + model.mesh_facenum[index])
    vi, ni = model.mesh_face[faces], model.mesh_facenormal[faces]
    if np.array_equal(vi, ni):
        points = model.mesh_vert[verts : verts + model.mesh_vertnum[index]]
        directions = model.mesh_normal[normals : normals + len(points)]
        indices = vi
    else:
        pairs, indices = np.unique(
            np.stack([vi.ravel(), ni.ravel()], axis=1), axis=0, return_inverse=True
        )
        points = model.mesh_vert[verts + pairs[:, 0]]
        directions = model.mesh_normal[normals + pairs[:, 1]]
    start = len(attributes)
    for array, dtype in ((points, "<f4"), (directions, "<f4"), (indices, "<u4")):
        attributes.extend(array.astype(dtype, copy=False).tobytes())
    return [start, len(points), indices.size]


class PitchWebScene:
    def __init__(self, simulation):
        self.sim = simulation
        model = simulation.model
        self.bodies = np.flatnonzero(model.body_weldid != 0)
        self.head = mujoco.MjvCamera()
        self.head.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.head.fixedcamid = model.camera(simulation.robot.camera_name).id
        self.follow = mujoco.MjvCamera()
        self.asset = None

    def geometry(self):
        if self.asset is not None:
            return self.asset
        model = self.sim.model
        # Welded stand bodies use their compiled world transforms. Moving geoms
        # retain their body-local transforms, including the compiler's mesh offset.
        rest = mujoco.MjData(model)
        mujoco.mj_forward(model, rest)
        attributes = bytearray()
        geoms, meshes = [], {}
        groups = mujoco.MjvOption().geomgroup
        for i in range(model.ngeom):
            mat = model.geom_matid[i]
            color = model.geom_rgba[i]
            if mat >= 0 and np.array_equal(color, np.float32([0.5, 0.5, 0.5, 1])):
                color = model.mat_rgba[mat]
            if (
                color[3] <= 0
                or not groups[model.geom_group[i]]
                or model.geom(i).name == "sky_shell"
            ):
                continue
            kind = (
                mujoco.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_").lower()
            )
            body = int(model.geom_bodyid[i])
            mesh = int(model.geom_dataid[i])
            if kind == "mesh" and mesh not in meshes:
                meshes[mesh] = _pack_mesh(model, mesh, attributes)
            if model.body_weldid[body] == 0:
                body = 0
                pos = rest.geom_xpos[i]
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, rest.geom_xmat[i])
            else:
                pos, quat = model.geom_pos[i], model.geom_quat[i]
            geoms.append(
                dict(
                    body=body,
                    shape=kind,
                    mesh=mesh,
                    size=model.geom_size[i].tolist(),
                    pos=pos.tolist(),
                    quat=quat.tolist(),
                    color=color.tolist(),
                    surface=[
                        float(model.mat_roughness[mat]),
                        float(model.mat_metallic[mat]),
                        float(model.mat_emission[mat]),
                    ]
                    if mat >= 0
                    else [0.65, 0, 0],
                )
            )
        meta = json.dumps(
            dict(
                geoms=geoms,
                meshes=meshes,
                bodies=self.bodies.tolist(),
                ball=model.body("football").id,
                ballRadius=float(model.geom("football").size[0]),
                trunk=self.sim.robot.policy.trunk_body,
            ),
            separators=(",", ":"),
            default=int,
        ).encode()
        meta += b" " * (-len(meta) % 4)
        self.asset = gzip.compress(
            struct.pack("<I", len(meta)) + meta + attributes, compresslevel=1, mtime=0
        )
        return self.asset

    def pose(self):
        model, data = self.sim.model, self.sim.data
        with self.sim._lock:
            views = [self.head, self.sim.robot.third_person_camera(self.follow)]
            eyes = [
                _projection(mujoco.mjv_camera2GLCamera(model, data, view), 960, 540)
                for view in views
            ]
            poses = np.column_stack((data.xpos[self.bodies], data.xquat[self.bodies]))
            return dict(
                poses=poses.round(7).ravel().tolist(),
                cameras=eyes,
                focusLimit=self.follow.distance + 0.30,
            )
