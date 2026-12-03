import * as THREE from "./vendor/three.module.min.js";

function readGeometry(bytes) {
  const headerSize = new DataView(bytes).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, headerSize)));
  const meshes = new Map();
  for (const [id, [start, count, indices]] of Object.entries(meta.meshes)) {
    const geometry = new THREE.BufferGeometry();
    const offset = 4 + headerSize + start;
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(bytes, offset, count * 3), 3),
    );
    geometry.setAttribute(
      "normal",
      new THREE.BufferAttribute(new Float32Array(bytes, offset + count * 12, count * 3), 3),
    );
    geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes, offset + count * 24, indices), 1));
    meshes.set("mesh/" + id, geometry);
  }
  return { meta, meshes };
}

function populate(scene, bytes) {
  const { meta, meshes } = readGeometry(bytes);
  const bodies = new Map([[0, scene]]);
  for (const id of meta.bodies) {
    const group = new THREE.Group();
    bodies.set(id, group);
    scene.add(group);
  }
  const batches = new Map();
  for (const item of meta.geoms) {
    const [x, y, z] = item.size;
    let shape = item.shape,
      scale;
    if (shape === "mesh") {
      shape += "/" + item.mesh;
      scale = [1, 1, 1];
    } else if (shape === "box") {
      if (!meshes.has(shape)) meshes.set(shape, new THREE.BoxGeometry(2, 2, 2));
      scale = [x, y, z];
    } else if (shape === "capsule") {
      shape += "/" + (y / x).toFixed(5);
      if (!meshes.has(shape))
        meshes.set(shape, new THREE.CapsuleGeometry(1, (2 * y) / x, 4, 12).rotateX(Math.PI / 2));
      scale = [x, x, x];
    } else if (shape === "plane") {
      if (!meshes.has(shape)) meshes.set(shape, new THREE.PlaneGeometry(2, 2));
      scale = [x || 24, y || 24, 1];
    } else if (shape === "cylinder") {
      if (!meshes.has(shape)) meshes.set(shape, new THREE.CylinderGeometry(1, 1, 2, 32).rotateX(Math.PI / 2));
      scale = [x, x, y];
    } else if (shape === "ellipsoid") {
      if (!meshes.has(shape)) meshes.set(shape, new THREE.SphereGeometry(1, 32, 24));
      scale = [x, y, z];
    } else if (shape === "sphere") {
      if (!meshes.has(shape)) meshes.set(shape, new THREE.SphereGeometry(1, 32, 24));
      scale = [x, x, x];
    } else {
      throw new Error("Unsupported pitch geometry: " + shape);
    }
    const key = [item.body, shape, ...item.surface, item.color[3]].join("/");
    if (!batches.has(key)) batches.set(key, { item, shape, instances: [] });
    const [w, a, b, c] = item.quat;
    const matrix = new THREE.Matrix4().compose(
      new THREE.Vector3(...item.pos),
      new THREE.Quaternion(a, b, c, w),
      new THREE.Vector3(...scale),
    );
    const color = new THREE.Color().setRGB(...item.color.slice(0, 3), THREE.SRGBColorSpace);
    batches.get(key).instances.push({ matrix, color });
  }
  for (const { item, shape, instances } of batches.values()) {
    const [roughness, metalness, emission] = item.surface;
    const material = new THREE.MeshStandardMaterial({
      roughness: Math.max(0.08, roughness),
      metalness,
      opacity: item.color[3],
      transparent: item.color[3] < 1,
      emissive: emission ? instances[0].color : 0,
      emissiveIntensity: emission,
    });
    const mesh = new THREE.InstancedMesh(meshes.get(shape), material, instances.length);
    instances.forEach(({ matrix, color }, i) => {
      mesh.setMatrixAt(i, matrix);
      mesh.setColorAt(i, color);
    });
    mesh.castShadow = !item.body && shape !== "plane" && !material.transparent;
    mesh.receiveShadow = true;
    bodies.get(item.body).add(mesh);
  }
  return { meta, bodies };
}

// A procedural contact shadow follows each moving body. The stadium's shadow
// map is rendered once, and is shared by the main view and the inset.
function contactShadow(scene, radiusX, radiusY) {
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(radiusX * 2, radiusY * 2),
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader:
        "varying vec2 p; void main(){p=uv*2.-1.; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader:
        "varying vec2 p; uniform float strength; void main(){gl_FragColor=vec4(.025,.04,.026,strength*pow(max(0.,1.-dot(p,p)),2.));}",
      uniforms: { strength: { value: 0.4 } },
    }),
  );
  mesh.position.z = 0.0029;
  scene.add(mesh);
  return mesh;
}

function setCamera(camera, eye, aspect) {
  camera.position.fromArray(eye.position);
  camera.up.fromArray(eye.up);
  camera.lookAt(
    camera.position.x + eye.forward[0],
    camera.position.y + eye.forward[1],
    camera.position.z + eye.forward[2],
  );
  const half = ((eye.top - eye.bottom) * aspect) / 2;
  camera.projectionMatrix.makePerspective(
    eye.center - half,
    eye.center + half,
    eye.top,
    eye.bottom,
    eye.near,
    eye.far,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

// Resolve spectator depth of field on the GPU at the actual viewport size.
// The navigation camera uses the original sharp projection.
function spectatorLens(renderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    samples: Math.min(4, renderer.capabilities.maxSamples),
    depthTexture: new THREE.DepthTexture(1, 1, THREE.UnsignedIntType),
  });
  const uniforms = {
    frame: { value: target.texture },
    depth: { value: target.depthTexture },
    pixel: { value: new THREE.Vector2() },
    lens: { value: new THREE.Vector3() },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    depthTest: false,
    depthWrite: false,
    vertexShader: `varying vec2 coord;
      void main(){ coord=uv; gl_Position=vec4(position.xy,0.,1.); }`,
    fragmentShader: `
      varying vec2 coord;
      uniform sampler2D frame, depth;
      uniform vec2 pixel;
      uniform vec3 lens;
      float defocus(vec2 uv) {
        float d=texture2D(depth,uv).x;
        float inverseZ=mix(1./lens.x,1./lens.y,d);
        return clamp(1.75*(1.-lens.z*inverseZ),0.,1.);
      }
      void main() {
        vec3 color=texture2D(frame,coord).rgb;
        float blur=defocus(coord);
        if (blur>.02) {
          float weight=1.;
          for(int i=0;i<12;i++) {
            float j=float(i)+.5;
            vec2 offset=pixel*sqrt(j/12.)*vec2(cos(j*2.39996),sin(j*2.39996));
            vec2 uv=coord+blur*offset;
            float w=smoothstep(0.,.22,defocus(uv));
            color+=w*texture2D(frame,uv).rgb;
            weight+=w;
          }
          color/=weight;
        }
        gl_FragColor=vec4(color,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const quad = new THREE.Scene();
  quad.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material));
  const screen = new THREE.Camera();
  return (scene, camera, eye, focus, x, y, width, height) => {
    const dpr = renderer.getPixelRatio();
    const tw = Math.max(1, Math.round(width * dpr)),
      th = Math.max(1, Math.round(height * dpr));
    target.setSize(tw, th);
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.setViewport(x, y, width, height);
    renderer.setScissor(x, y, width, height);
    renderer.setScissorTest(true);
    uniforms.pixel.value.set(4 / 960, (4 * tw) / (960 * th));
    uniforms.lens.value.set(eye.near, eye.far, focus);
    renderer.render(quad, screen);
    renderer.setScissorTest(false);
  };
}

export async function createPitchViewer(canvas, overlay, state, reportFrame) {
  const response = await fetch("/api/pitch.bin");
  if (!response.ok) throw new Error("Could not load the soccer pitch");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  const drawSpectator = renderer.extensions.has("EXT_color_buffer_float")
    ? spectatorLens(renderer)
    : (scene, camera, _eye, _focus, x, y, width, height) => {
        renderer.setViewport(x, y, width, height);
        renderer.setScissor(x, y, width, height);
        renderer.setScissorTest(true);
        renderer.render(scene, camera);
        renderer.setScissorTest(false);
      };
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x485f71);
  scene.fog = new THREE.FogExp2(0x596f7e, 0.095);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  const sky = new THREE.HemisphereLight(0xe5efff, 0xbcaf8c, 1.65);
  sky.position.set(0, 0, 1);
  scene.add(sky);
  const sun = new THREE.DirectionalLight(0xffecd2, 2.6);
  sun.position.set(2.6, 3.5, 4.6);
  Object.assign(sun.shadow.camera, { left: -3.9, right: 3.9, top: 3.9, bottom: -3.9, near: 0.1, far: 12 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.normalBias = 0.002;
  sun.castShadow = true;
  scene.add(sun);
  const { meta, bodies } = populate(scene, await response.arrayBuffer());
  const ballShadow = contactShadow(scene, 1.38 * meta.ballRadius, 1.28 * meta.ballRadius),
    duckShadow = contactShadow(scene, 0.115, 0.087);
  const head = new THREE.PerspectiveCamera(),
    spectator = new THREE.PerspectiveCamera();
  let pose,
    raf = 0,
    previousTime = 0,
    fps = 0;
  function drawView(firstPerson, x, y, width, height) {
    if (!width || !height) return;
    if (firstPerson) {
      setCamera(head, pose.cameras[0], width / height);
      renderer.setViewport(x, y, width, height);
      renderer.setScissor(x, y, width, height);
      renderer.setScissorTest(true);
      renderer.render(scene, head);
      renderer.setScissorTest(false);
    } else {
      setCamera(spectator, pose.cameras[1], width / height);
      drawSpectator(scene, spectator, pose.cameras[1], pose.focusLimit, x, y, width, height);
    }
  }
  function draw(time) {
    raf = 0;
    if (!pose || document.hidden) return;
    const rect = canvas.getBoundingClientRect(),
      w = Math.round(rect.width),
      h = Math.round(rect.height);
    if (!w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
    }
    meta.bodies.forEach((id, i) => {
      const group = bodies.get(id),
        j = i * 7,
        p = pose.poses;
      group.position.fromArray(p, j);
      group.quaternion.set(p[j + 4], p[j + 5], p[j + 6], p[j + 3]);
    });
    const ball = bodies.get(meta.ball).position,
      trunk = bodies.get(meta.trunk).position;
    ballShadow.position.x = ball.x;
    ballShadow.position.y = ball.y;
    ballShadow.material.uniforms.strength.value = 0.46 * Math.exp(-8 * Math.max(0, ball.z - meta.ballRadius));
    duckShadow.position.x = trunk.x;
    duckShadow.position.y = trunk.y;
    const firstIsMain = state.cameraView === "first";
    const inset = overlay.getBoundingClientRect();
    const x = Math.round(inset.left - rect.left + overlay.clientLeft);
    const y = Math.round(rect.bottom - inset.top - overlay.clientTop - overlay.clientHeight);
    const iw = overlay.clientWidth, ih = overlay.clientHeight;
    drawView(firstIsMain, 0, 0, w, h);
    drawView(!firstIsMain, x, y, iw, ih);
    const dt = time - previousTime;
    fps = !previousTime || dt > 300 ? 0 : fps ? 0.85 * fps + (0.15 * 1000) / dt : 1000 / dt;
    previousTime = time;
    reportFrame(pose.cameras[0], fps);
  }
  function invalidate() {
    if (!raf && !document.hidden) raf = requestAnimationFrame(draw);
  }
  const observer = new ResizeObserver(invalidate);
  observer.observe(canvas);
  observer.observe(overlay);
  canvas.parentElement.classList.add("web-pitch");
  return {
    update(data) {
      pose = data;
      invalidate();
    },
    invalidate,
  };
}
