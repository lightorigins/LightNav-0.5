"""Headless Filament rendering for the procedural pitch and both live cameras."""

import mujoco
import numpy as np
from mujoco import mjrf

# Register the built-in Filament materials before creating a headless context.
from mujoco.experimental.studio import window as _window  # noqa: F401
from mujoco.rendering.filament.model_scene import ModelScene


class PitchRenderer:
    def __init__(self, model, width, height, camera_name):
        self.model = model
        self.ctx = mjrf.Context(
            mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL)
        )
        self.sky_color = [0.048, 0.083, 0.135]
        self.objects = ModelScene(self.ctx, model)
        # The classic sky dome is opaque geometry. In Filament it would shadow the pitch.
        sky = self.objects.get_renderable(
            mujoco.mjtObj.mjOBJ_GEOM, model.geom("sky_shell").id
        )
        self.objects.scene.remove_renderable(sky)
        self.head = mujoco.MjvCamera()
        self.head.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.head.fixedcamid = model.camera(camera_name).id

        # Supersample both views in one render target and read back once.
        w, h = width * 4 // 3, height * 4 // 3
        self.pixels = np.empty((h * 2, w, 3), dtype=np.uint8)
        self.target = self.ctx.create_render_target(
            mjrf.RenderTargetConfig(color_format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
        )
        self.target.resize(w, h * 2)
        self.read = mjrf.ReadRequest(target=self.target)
        self.read.set_buffer(self.pixels)
        self.single_target = None
        self.views = []
        for bottom in (h, 0):
            view = mjrf.RenderRequest()
            view.scene = self.objects.scene
            view.target = self.target
            view.viewport.left, view.viewport.bottom = 0, bottom
            view.viewport.width, view.viewport.height = w, h
            view.post_processing = True
            view.shadows = True
            self.views.append(view)

        # Only the spectator lens uses depth of field. A small depth pass locates
        # distant surfaces without changing the head camera or its pixel calibration.
        dw, dh = width // 4, height // 4
        self.depth = np.empty((dh, dw), dtype=np.float32)
        self.depth_target = self.ctx.create_render_target(
            mjrf.RenderTargetConfig(
                width=dw, height=dh, color_format=mjrf.PixelFormat.PIXEL_FORMAT_R32F
            )
        )
        self.depth_view = mjrf.RenderRequest(
            scene=self.objects.scene,
            target=self.depth_target,
            draw_mode=mjrf.DrawMode.DRAW_MODE_DEPTH,
            shadows=False,
            post_processing=False,
        )
        self.depth_view.viewport.width, self.depth_view.viewport.height = dw, dh
        self.depth_read = mjrf.ReadRequest(target=self.depth_target)
        self.depth_read.set_buffer(self.depth)

    def capture(self, data, follow_camera, *, first_view=True, third_view=True):
        self.objects.update(data)
        head = (
            mujoco.mjv_camera2GLCamera(self.model, data, self.head)
            if first_view
            else None
        )
        follow = (
            mujoco.mjv_camera2GLCamera(self.model, data, follow_camera)
            if third_view
            else None
        )
        both = first_view and third_view
        h, w = self.views[0].viewport.height, self.views[0].viewport.width
        if not both and self.single_target is None:
            self.single_pixels = np.empty((h, w, 3), dtype=np.uint8)
            self.single_target = self.ctx.create_render_target(
                mjrf.RenderTargetConfig(
                    width=w, height=h, color_format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8
                )
            )
            self.single_read = mjrf.ReadRequest(target=self.single_target)
            self.single_read.set_buffer(self.single_pixels)

        active = []
        for index, eye in enumerate((head, follow)):
            if eye is None:
                continue
            view = self.views[index]
            view.target = self.target if both else self.single_target
            view.viewport.bottom = h if both and index == 0 else 0
            active.append(view)
            view.camera = mjrf.Camera(
                pos=eye.pos,
                forward=eye.forward,
                up=eye.up,
                frustum_center=eye.frustum_center,
                frustum_top=eye.frustum_top,
                frustum_bottom=eye.frustum_bottom,
                frustum_near=eye.frustum_near,
                frustum_far=eye.frustum_far,
                orthographic=eye.orthographic,
            )
        self.ctx.set_clear_color(self.sky_color)
        frame = self.ctx.render(active, [self.read if both else self.single_read])
        self.ctx.wait_for_frame(frame)
        if not third_view:
            return self.single_pixels, None, head, None
        if both:
            first, third = np.vsplit(self.pixels, 2)
        else:
            first, third = None, self.single_pixels
        self.depth_view.camera = self.views[1].camera
        self.ctx.set_clear_color([0, 0, 0])
        depth_frame = self.ctx.render([self.depth_view], [self.depth_read])
        self.ctx.wait_for_frame(depth_frame)
        # Reversed perspective depth is linear in inverse distance.
        near, far = follow.frustum_near, follow.frustum_far
        inverse_z = self.depth * (1 / near - 1 / far) + 1 / far
        focus_limit = follow_camera.distance + 0.30
        defocus = np.clip(1.75 * (1 - focus_limit * inverse_z), 0, 1)
        return first, third, head, (255 * defocus).astype(np.uint8)
