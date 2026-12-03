// Run with: node --test mujoco_demo/tests/test_web_overlays.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../vln_mujoco/web/app.js'), 'utf8');
const renderSource = source.slice(source.indexOf('  function render()'), source.indexOf('  function toast('));

function setup(view = 'first') {
  const labels = [], lines = [], arcs = [], strokes = [];
  const context = new Proxy({
    fillText: text => labels.push(text),
    lineTo: (x, y) => lines.push([x, y]),
    arc: (x, y, r) => arcs.push([x, y, r]),
    stroke() { strokes.push(this.lineWidth); },
    measureText: () => ({width: 30}),
  }, {get: (target, key) => target[key] || (() => {})});
  const ui = new Proxy({}, {get(target, key) {
    return target[key] ||= {
      value: '', width: 480, height: 270,
      classList: {toggle() {}}, setAttribute() {}, getContext: () => context,
    };
  }});
  const state = {
    connected: true, cameraView: view, keys: new Set(),
    cameraProjection: {position:[4,5,1], forward:[0,1,0], up:[0,0,1], near:0.1,
      far:100, top:0.1, bottom:-0.1, center:0, width:480, height:270},
    data: {
      simulation: {pose: {x: 4, y: 5, z: 0, yaw: Math.PI / 2}},
      control: {auto: true, source: 'vln'},
      vln: {
        connected: true,
        waypoints: [[1, 0, 0]], world_waypoints: [[4, 6, Math.PI / 2]], path_origin:[4,5,0],
        apos_px: [120, 100], opos_px: [200, 150],
      },
    },
  };
  const sandbox = vm.createContext({ui, state, document: {querySelectorAll: () => []}});
  vm.runInContext(renderSource, sandbox);
  return {ui, state, labels, lines, arcs, strokes, render: () => vm.runInContext('render()', sandbox)};
}

test('first-person view draws trajectory and both pointing markers', () => {
  const app = setup();
  app.render();
  assert.deepEqual(app.labels, ['APOS', 'OPOS']);
  assert.equal(app.lines[0][0], 240);
  assert.equal(app.lines[0][1], 270);
});

test('camera motion updates perspective, STOP preserves final overlays', () => {
  const app = setup();
  app.state.data.simulation.pose.y = 5.5;
  app.state.cameraProjection.position[1] = 5.5;
  app.state.data.control.auto = false;
  app.state.data.vln.stop = true;
  app.render();
  assert.ok(Math.abs(app.lines[0][1] - 405) < 1e-10);
  assert.deepEqual(app.labels, ['APOS', 'OPOS']);
});

for (const width of [240, 120]) {
  test(`first-person inset at ${width}px keeps markers and path strokes legible`, () => {
    const app = setup('third');
    app.ui.path.clientWidth = width;
    app.render();
    const ratio = width / app.ui.path.width;
    assert.equal((app.lines.at(-4)[0] - 120) * ratio, 9);
    assert.deepEqual(app.arcs.slice(-2).map(([x, y, r]) => [x, y, r * ratio]), [[120, 100, 6], [200, 150, 6]]);
    assert.equal(app.arcs[0][2] * ratio, 5);
    assert.equal(app.strokes[0] * ratio, 3);
    assert.deepEqual(app.labels, []);
    assert.equal(app.ui.insetLabel.hidden, true);
  });
}

test('perspective: distant points approach the horizon and image center', () => {
  const app = setup();
  app.state.data.vln.world_waypoints = [[5,6,0], [5,7,0]];
  app.render();
  assert.deepEqual(app.lines.slice(0, 2), [[375,270], [307.5,202.50000000000003]]);
});

test('new runtime pose does not change projection until the corresponding image arrives', () => {
  const app = setup();
  app.state.data.simulation.pose = {x:10,y:20,z:1,yaw:1};
  app.render();
  assert.deepEqual(app.lines[0], [240,270]);
});

test('points behind the camera do not produce trajectory segments', () => {
  const app = setup();
  app.state.data.vln.path_origin = [4,3,0];
  app.state.data.vln.world_waypoints = [[4,4,0]];
  app.render();
  assert.equal(app.lines.length, 4); // Only the four APOS/OPOS crosshair strokes.
  assert.deepEqual(app.labels, ['APOS', 'OPOS']);
});

test('the same runtime error keeps its text node across frames and after stop', () => {
  const app = setup();
  let text = '', writes = 0;
  Object.defineProperty(app.ui.errorText, 'textContent', {
    get: () => text,
    set: value => { text = value; writes++; },
  });
  app.state.data.vln.error = 'reset failed: 400';
  app.render();
  app.render();
  assert.equal(app.ui.vlnState.textContent, 'ERROR');
  app.state.data.vln.error = '';
  app.state.data.control.auto = false;
  app.render();
  assert.equal(writes, 1);
  assert.equal(text, 'reset failed: 400');
  assert.equal(app.ui.errorPanel.hidden, false);
});
