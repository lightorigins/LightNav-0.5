(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const storedBoolean = (key) => {
    try { return localStorage.getItem(key) === "true"; } catch { return false; }
  };
  const storeBoolean = (key, value) => {
    try { localStorage.setItem(key, String(value)); } catch { return; }
  };
  const ui = {
    pitchControl: $("head-pitch-control"), pitchSlider: $("head-pitch"), pitchValue: $("head-pitch-value"),
    cameraImage: $("camera-image"), path: $("path-overlay"), inset: $("camera-inset"),
    thirdPersonImage: $("third-person-image"), insetToggle: $("camera-inset-toggle"),
    firstPersonFeed: $("first-person-feed"), insetLabel: $("camera-inset-label"),
    firstPersonView: $("first-person-view"), thirdPersonView: $("third-person-view"),
    simTime: $("sim-time"), cameraFps: $("camera-fps"), latency: $("latency"), count: $("waypoint-count"),
    serverUrl: $("server-url"), saveServer: $("save-server"), instruction: $("instruction"), vlnToggle: $("vln-toggle"),
    sceneChoice: $("scene-choice"), robotChoice: $("robot-choice"),
    errorPanel: $("vln-error-panel"), errorText: $("vln-error"), copyError: $("copy-error"),
    vlnState: $("vln-state"), vlnDetail: $("vln-detail"), controlToggle: $("control-toggle"), stop: $("stop-button"), reset: $("reset-button"),
    toast: $("toast")
  };
  const state = {
    cameraProjection:null, socket:null, connected:false, reconnect:null, data:null, keys:new Set(), toastTimer:null,
    pitchViewer:null, pitchLoading:false, pitchPose:null, pitchFps:0, pitchFrameAt:0,
    lastCameraStamp:null, cameraBusy:false, cameraUrl:null, thirdPersonUrl:null, cameraView:"first",
    overlayMinimized:storedBoolean("third-person-overlay-minimized"), serverUrlDirty:false,
    switching:false
  };

  function send(payload) {
    if (state.socket?.readyState !== WebSocket.OPEN) { toast("Web connection not ready", true); return false; }
    state.socket.send(JSON.stringify(payload));
    return true;
  }
  function connect() {
    clearTimeout(state.reconnect);
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${protocol}//${location.host}/ws`);
    state.socket = socket;
    socket.onopen = () => { state.connected = true; render(); };
    socket.onclose = () => {
      state.connected = false; state.keys.clear(); render();
      state.reconnect = setTimeout(connect, 1000);
    };
    socket.onerror = () => socket.close();
    socket.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch (_) { return; }
      if (message.type === "pitch_pose") {
        state.pitchPose = message.data;
        state.pitchViewer?.update(message.data);
        return;
      }
      if (["snapshot", "runtime"].includes(message.type)) {
        const setup = message.data.setup;
        if (state.data && (setup.generation !== state.data.setup.generation ||
            setup.scene !== state.data.setup.scene || setup.robot !== state.data.setup.robot)) {
          location.reload();
          return;
        }
        if (!state.data || message.type === "snapshot") {
          state.switching = false;
          ui.sceneChoice.value = setup.scene;
          const choices = setup.options[setup.scene];
          ui.robotChoice.replaceChildren(...choices.map(robot => {
            const option = new Option(robot.name + (robot.available ? "" : " · assets required"), robot.id);
            option.disabled = !robot.available;
            return option;
          }));
          ui.robotChoice.value = setup.robot;
          if (setup.scene === "soccer" && ui.instruction.value === ui.instruction.defaultValue) {
            ui.instruction.value = "Kick the ball into the goal.";
          }
        }
        const busy = state.switching || message.data.control.auto || message.data.control.locked;
        ui.sceneChoice.disabled = busy;
        ui.robotChoice.disabled = busy || setup.scene === "soccer";
        state.data = message.data;
        if (state.data?.scene?.id === "soccer") {
          if (message.type === "snapshot") {
            state.pitchPose = null;
            subscribePitch();
          }
          if (!document.hidden) loadPitch();
        } else if (state.data?.simulation?.camera?.ready) refreshCamera();
        if (message.type === "snapshot" && !state.serverUrlDirty && typeof message.data?.vln?.server_url === "string") {
          ui.serverUrl.value = message.data.vln.server_url;
        }
      }
      if (message.type === "command_result") {
        if (message.ok && typeof message.server_url === "string") {
          ui.serverUrl.value = message.server_url;
          state.serverUrlDirty = false;
        }
        if (!message.ok) {
          state.switching = false;
          if (state.data?.setup) {
            ui.sceneChoice.value = state.data.setup.scene;
            ui.robotChoice.value = state.data.setup.robot;
          }
        }
        toast(message.message || (message.ok ? "Done" : "Failed"), !message.ok);
      }
      render();
    };
  }
  function subscribePitch() {
    if (state.data?.scene?.id === "soccer" && state.socket?.readyState === WebSocket.OPEN) {
      send({type:"pitch_view", visible:!document.hidden});
    }
  }
  async function loadPitch() {
    if (state.pitchViewer || state.pitchLoading) return;
    state.pitchLoading = true;
    const canvas = $("pitch-canvas");
    try {
      const {createPitchViewer} = await import("./pitch.js?v=dual-view");
      state.pitchViewer = await createPitchViewer(canvas, ui.inset, state, (eye, fps) => {
        state.cameraProjection = eye;
        state.pitchFps = fps;
        state.pitchFrameAt = performance.now();
        ui.cameraFps.textContent = fps ? fps.toFixed(0) + " Hz" : "—";
        renderCameraOverlay();
      });
      canvas.hidden = false;
      if (state.pitchPose) state.pitchViewer.update(state.pitchPose);
    } catch (error) {
      toast("3D preview unavailable: " + error.message, true);
    }
  }
  async function refreshImage(image, endpoint, urlKey) {
    let nextUrl = null;
    try {
      const response = await fetch(`${endpoint}?t=${Date.now()}`, {cache:"no-store"});
      if (!response.ok) throw new Error("camera unavailable");
      nextUrl = URL.createObjectURL(await response.blob());
      await new Promise((resolve, reject) => {
        image.onload = resolve; image.onerror = reject; image.src = nextUrl;
      });
      if (image === ui.cameraImage) {
        state.cameraProjection = JSON.parse(response.headers.get("X-Camera-Projection") || "null");
        renderCameraOverlay();
      }
      const oldUrl = state[urlKey]; state[urlKey] = nextUrl; nextUrl = null;
      if (oldUrl) URL.revokeObjectURL(oldUrl);
    } finally {
      if (nextUrl) URL.revokeObjectURL(nextUrl);
    }
  }
  async function refreshCamera() {
    if (!state.data || document.hidden || state.cameraBusy) return;
    if (state.data.scene?.id === "soccer") {
      if (state.pitchViewer && performance.now() - state.pitchFrameAt > 500) {
        state.pitchFps = 0;
        ui.cameraFps.textContent = "Idle";
      }
      return;
    }
    const stamp = state.data?.simulation?.camera?.stamp_ns;
    if (stamp && stamp === state.lastCameraStamp) return;
    state.cameraBusy = true;
    try {
      const updates = [
        refreshImage(ui.cameraImage, "/api/camera.jpg", "cameraUrl"),
        refreshImage(ui.thirdPersonImage, "/api/third-person.jpg", "thirdPersonUrl"),
      ];
      const results = await Promise.allSettled(updates);
      if (results.every(r => r.status === "fulfilled")) state.lastCameraStamp = stamp;
    } finally { state.cameraBusy = false; }
  }
  function render() {
    const data = state.data || {};
    const sim = data.simulation || {}, camera = sim.camera || {}, vln = data.vln || {}, mpc = data.mpc || {}, control = data.control || {};
    ui.simTime.textContent = `${Number(sim.sim_time || 0).toFixed(1)} s`;
    ui.cameraFps.textContent = state.pitchViewer ? (state.pitchFps ? state.pitchFps.toFixed(0) + " Hz" : "Idle") : camera.ready ? `${Number(camera.fps || 0).toFixed(1)} Hz` : "—";
    const pitch = sim.backend?.head_pitch;
    ui.pitchControl.hidden = !pitch;
    if (pitch) {
      ui.pitchSlider.disabled = !state.connected || Boolean(control.locked);
      [ui.pitchSlider.min, ui.pitchSlider.max] = pitch.limits;
      if (!ui.pitchSlider.matches(":active")) ui.pitchSlider.value = pitch.degrees;
      ui.pitchValue.value = ui.pitchSlider.value + "°";
    }
    ui.firstPersonView.classList.toggle("active", state.cameraView === "first");
    ui.thirdPersonView.classList.toggle("active", state.cameraView === "third");
    const insetView = state.cameraView === "first" ? "Third person" : "First person";
    ui.insetLabel.hidden = state.cameraView === "third";
    ui.inset.classList.toggle("minimized", state.overlayMinimized);
    ui.insetToggle.textContent = state.overlayMinimized ? "+" : "−";
    ui.insetToggle.title = (state.overlayMinimized ? "Restore " : "Minimize ") + insetView.toLowerCase() + " view";
    ui.insetToggle.setAttribute("aria-label", ui.insetToggle.title);
    ui.insetToggle.setAttribute("aria-expanded", String(!state.overlayMinimized));
    ui.latency.textContent = Number.isFinite(Number(vln.latency_ms)) ? `${Number(vln.latency_ms).toFixed(0)} ms` : "—";
    const waypoints = Array.isArray(vln.waypoints) ? vln.waypoints : [];
    ui.count.textContent = String(waypoints.length);
    let status = vln.state || "IDLE";
    ui.vlnToggle.textContent = control.auto ? "Stop VLN" : "Start VLN";
    ui.vlnToggle.classList.toggle("active", Boolean(control.auto));
    ui.instruction.readOnly = Boolean(control.auto);
    let detail = (vln.stop === true
      ? "VLN reached the goal and stopped automatically."
      : (control.auto
        ? (vln.connected ? (vln.visible === false ? "Target is currently not visible." : `MPC tracking the VLN path${Number.isFinite(Number(mpc.solve_ms)) ? ` · ${Number(mpc.solve_ms).toFixed(1)} ms` : ""}`) : "Connecting to the VLN server…")
        : "Set the server URL to get started."));
    const error = vln.error || mpc.error;
    if (error) {
      status = "ERROR";
      detail = "";
      if (ui.errorText.textContent !== error) ui.errorText.textContent = error;
      ui.errorPanel.hidden = false;
    }
    if (ui.vlnState.textContent !== status) ui.vlnState.textContent = status;
    if (ui.vlnDetail.textContent !== detail) ui.vlnDetail.textContent = detail;
    ui.controlToggle.textContent = control.manual ? "Release" : (control.locked ? "In use" : "Take control");
    ui.controlToggle.classList.toggle("active", Boolean(control.manual));
    ui.controlToggle.disabled = !state.connected || (control.locked && !control.manual);
    document.querySelectorAll(".drive-key").forEach((button) => {
      button.disabled = !control.manual;
      button.classList.toggle("active", state.keys.has(button.dataset.key));
    });
    renderCameraOverlay();
  }
  function renderCameraOverlay() {
    const vln = state.data?.vln || {};
    drawPath(vln.world_waypoints || [], Boolean(state.data?.control?.auto) || vln.stop === true, vln);
  }
  function drawPath(points, enabled, vln) {
    const context = ui.path.getContext("2d");
    context.clearRect(0, 0, ui.path.width, ui.path.height);
    // Size inset strokes in screen pixels while projecting positions in camera pixels.
    const scale = state.cameraView === "third" && ui.path.clientWidth
      ? ui.path.width / ui.path.clientWidth : 1;
    const camera = state.cameraProjection;
    if (enabled && points.length && camera) {
      const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
      const f = camera.forward, u = camera.up;
      const right = [f[1]*u[2]-f[2]*u[1], f[2]*u[0]-f[0]*u[2], f[0]*u[1]-f[1]*u[0]];
      const toCamera = ([x, y]) => {
        // Navigation predicts ground-plane XY, not the robot base/camera height.
        const delta = [x - camera.position[0], y - camera.position[1], -camera.position[2]];
        return [dot(delta, right), dot(delta, u), dot(delta, f)];
      };
      const project = ([x, y, depth]) => {
        const scale = camera.orthographic ? 1 : camera.near / depth;
        const height = camera.top - camera.bottom, width = height * camera.width / camera.height;
        return [((x * scale - camera.center) / width + 0.5) * ui.path.width,
          (camera.top - y * scale) / height * ui.path.height];
      };
      const vertices = (vln.path_origin ? [vln.path_origin, ...points] : points).map(toCamera);
      context.lineWidth = 3 * scale; context.strokeStyle = "#60a5fa"; context.fillStyle = "#60a5fa";
      context.beginPath();
      for (let i = 1; i < vertices.length; i++) {
        let a = vertices[i - 1], b = vertices[i];
        // Clip to the near plane rather than connecting points behind the camera.
        if (a[2] < camera.near && b[2] < camera.near) continue;
        if (a[2] < camera.near || b[2] < camera.near) {
          const t = (camera.near - a[2]) / (b[2] - a[2]);
          const clipped = a.map((value, j) => value + t * (b[j] - value));
          if (a[2] < camera.near) a = clipped; else b = clipped;
        }
        context.moveTo(...project(a)); context.lineTo(...project(b));
      }
      context.stroke();
      points.map(toCamera).forEach((point, index) => {
        if (point[2] < camera.near || point[2] > camera.far) return;
        const [x, y] = project(point);
        context.beginPath(); context.arc(x, y, (index === points.length - 1 ? 5 : 3) * scale, 0, Math.PI * 2); context.fill();
      });
    }
    const drawMarker = (pixel, channel, semanticState, color) => {
      if (!Array.isArray(pixel) || pixel.length !== 2) return;
      const x = Number(pixel[0]), y = Number(pixel[1]);
      if (![x, y].every(Number.isFinite) || x < 0 || x >= 480 || y < 0 || y >= 270) return;
      context.save();
      context.strokeStyle = color; context.fillStyle = color; context.lineWidth = 2 * scale;
      context.beginPath(); context.arc(x, y, 6 * scale, 0, Math.PI * 2); context.stroke();
      const arm = 9 * scale;
      context.beginPath(); context.moveTo(x - arm, y); context.lineTo(x + arm, y); context.moveTo(x, y - arm); context.lineTo(x, y + arm); context.stroke();
      if (state.cameraView === "first") {
        const label = semanticState ? `${channel} · ${semanticState}` : channel;
        context.font = "700 9px ui-monospace, monospace";
        const textWidth = context.measureText(label).width;
        const labelX = Math.max(3, Math.min(ui.path.width - textWidth - 3, x + 9));
        const labelY = y < 18 ? y + 18 : y - 8;
        context.fillStyle = "rgba(4, 6, 10, .78)";
        context.fillRect(labelX - 3, labelY - 10, textWidth + 6, 13);
        context.fillStyle = color; context.fillText(label, labelX, labelY);
      }
      context.restore();
    };
    drawMarker(vln.apos_px, "APOS", vln.apos_state, "#ffb454");
    drawMarker(vln.opos_px, "OPOS", vln.opos_state, "#6ee7b7");
    // The pitch draws both cameras on one WebGL canvas below the annotations.
    if (state.pitchViewer && state.cameraView === "first") {
      const main = ui.path.getBoundingClientRect(), inset = ui.inset.getBoundingClientRect();
      if (main.width && main.height) {
        const sx = ui.path.width / main.width, sy = ui.path.height / main.height;
        context.clearRect((inset.left - main.left) * sx, (inset.top - main.top) * sy,
                          inset.width * sx, inset.height * sy);
      }
    }
  }
  function toast(message, error=false) {
    clearTimeout(state.toastTimer); ui.toast.textContent = message; ui.toast.classList.toggle("error", error); ui.toast.classList.add("visible");
    state.toastTimer = setTimeout(() => ui.toast.classList.remove("visible"), 2200);
  }
  const MANUAL_LINEAR = 1.0;   // m/s
  const MANUAL_ANGULAR = 1.0;  // rad/s
  function manualVelocity() {
    const limits = state.data.mpc.parameters;
    const linear = Math.min(MANUAL_LINEAR, limits.track_v_max);
    const angular = Math.min(MANUAL_ANGULAR, limits.w_max);
    return {
      linear: ((state.keys.has("w") ? 1 : 0) - (state.keys.has("s") ? 1 : 0)) * linear,
      angular: ((state.keys.has("a") ? 1 : 0) - (state.keys.has("d") ? 1 : 0)) * angular
    };
  }
  function publishManual() {
    if (!state.data?.control?.manual) return;
    send({type:"twist", ...manualVelocity()});
  }
  function setKey(key, active) {
    if (!"wasd".includes(key)) return;
    if (active) state.keys.add(key); else state.keys.delete(key);
    publishManual(); render();
  }

  ui.serverUrl.addEventListener("input", () => { state.serverUrlDirty = true; });
  function selectSetup(scene, robot) {
    if (!send({type:"select_setup", scene, robot})) return;
    state.switching = true;
    ui.sceneChoice.disabled = ui.robotChoice.disabled = true;
  }
  ui.sceneChoice.addEventListener("change", () => {
    const scene = ui.sceneChoice.value;
    const options = state.data.setup.options[scene];
    const robot = options.find(option => option.available);
    if (!robot) {
      ui.sceneChoice.value = state.data.setup.scene;
      return toast("Install MicroDuck assets to open the soccer pitch.", true);
    }
    selectSetup(scene, robot.id);
  });
  ui.robotChoice.addEventListener("change", () => selectSetup(state.data.setup.scene, ui.robotChoice.value));
  ui.copyError.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(ui.errorText.textContent);
      toast("Error copied");
    } catch {
      const selection = window.getSelection(), range = document.createRange();
      range.selectNodeContents(ui.errorText);
      selection.removeAllRanges();
      selection.addRange(range);
      toast(document.execCommand("copy") ? "Error copied" : "Error selected — press Ctrl+C or ⌘C");
    }
  });
  ui.saveServer.addEventListener("click", () => send({type:"set_server_url", server_url:ui.serverUrl.value.trim()}));
  ui.pitchSlider.addEventListener("input", () => {
    ui.pitchValue.value = ui.pitchSlider.value + "°";
    send({type:"set_head_pitch", degrees:ui.pitchSlider.valueAsNumber});
  });
  function selectCamera(view) {
    if (view === state.cameraView) return;
    state.cameraView = view;
    const firstIsMain = view === "first";
    ui.inset.before(firstIsMain ? ui.firstPersonFeed : ui.thirdPersonImage);
    ui.inset.prepend(firstIsMain ? ui.thirdPersonImage : ui.firstPersonFeed);
    render();
    state.pitchViewer?.invalidate();
  }
  ui.firstPersonView.addEventListener("click", () => selectCamera("first"));
  ui.thirdPersonView.addEventListener("click", () => selectCamera("third"));
  new ResizeObserver(renderCameraOverlay).observe(ui.path);
  ui.insetToggle.addEventListener("click", () => {
    state.overlayMinimized = !state.overlayMinimized;
    storeBoolean("third-person-overlay-minimized", state.overlayMinimized);
    render();
  });
  ui.vlnToggle.addEventListener("click", () => {
    const enabled = !state.data?.control?.auto;
    const instruction = ui.instruction.value.trim();
    if (enabled && !instruction) return toast("Enter a navigation instruction", true);
    const payload = {type:"set_vln", enabled, instruction};
    send(payload);
  });
  ui.controlToggle.addEventListener("click", () => send({type:state.data?.control?.manual ? "release_control" : "acquire_control"}));
  ui.stop.addEventListener("click", () => { state.keys.clear(); send({type:"stop"}); });
  ui.reset.addEventListener("click", () => { state.keys.clear(); send({type:"reset"}); render(); });
  document.querySelectorAll(".drive-key").forEach((button) => {
    const key = button.dataset.key;
    button.addEventListener("pointerdown", (event) => { event.preventDefault(); button.setPointerCapture(event.pointerId); setKey(key, true); });
    button.addEventListener("pointerup", () => setKey(key, false));
    button.addEventListener("pointercancel", () => setKey(key, false));
  });
  window.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.repeat || (document.activeElement !== ui.pitchSlider && ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName))) return;
    if ("wasd".includes(event.key.toLowerCase())) { event.preventDefault(); setKey(event.key.toLowerCase(), true); }
    if (event.key === " ") { event.preventDefault(); state.keys.clear(); send({type:"stop"}); }
  });
  window.addEventListener("keyup", (event) => setKey(event.key.toLowerCase(), false));
  window.addEventListener("blur", () => { state.keys.clear(); publishManual(); render(); });
  setInterval(publishManual, 100);
  document.addEventListener("visibilitychange", () => {
    subscribePitch();
    if (!document.hidden) {
      if (state.data?.scene?.id === "soccer") { loadPitch(); state.pitchViewer?.invalidate(); }
      state.lastCameraStamp = null; refreshCamera();
    }
  });
  // New frames arrive over the socket. Retry warm-up and interrupted fetches here.
  setInterval(refreshCamera, 200);
  connect(); render();
})();
