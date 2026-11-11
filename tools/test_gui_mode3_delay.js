// Offline replay of the actual GUI script. No serial port or motor is used.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, 'gui_tuner.html'), 'utf8');
const match = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(match, 'GUI script is present');

const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));
const elements = new Map();
function element(id) {
  if (!ids.has(id)) return null;
  if (!elements.has(id)) elements.set(id, {
    dataset: {}, style: {}, classList: {toggle() {}, add() {}, remove() {}},
    value: '', valueAsNumber: 25, checked: true, textContent: '', disabled: false,
    addEventListener() {},
  });
  return elements.get(id);
}
let requests = 0;
const sentRequests = [];
const windowEvents = {};
const context = vm.createContext({
  console, Math, Date, Promise, Number, JSON, String, Array, Object, setTimeout, clearTimeout,
  setInterval: () => 0,
  performance: {now: () => 0},
  localStorage: {setItem() {}, getItem() { return null; }},
  document: {getElementById: element, querySelectorAll: () => [], activeElement: null},
  window: {addEventListener(name, callback) { windowEvents[name] = callback; }},
  fetch: async (url, options) => { requests++; sentRequests.push({url, options}); return {json: async () => ({ok: true, msg: 'ok'})}; },
});
vm.runInContext(match[1], context, {filename: 'gui_tuner.html'});
const run = expression => vm.runInContext(expression, context);
run('requestScopeRedraw = () => {}; resizeCanvas = () => {}; setStatus = () => {}; initScopeCanvas = () => {}; updateAllParamUI = () => {}; fetchInitialStatus = () => {}; connectSSE = () => {}; isConnected = true');
assert.ok(windowEvents.DOMContentLoaded);
windowEvents.DOMContentLoaded();
assert.ok(windowEvents.keydown, 'page initialization reaches keyboard shortcut registration');

const start = 1000;
const omega = 2 * Math.PI * 0.2;
function state(source = 'host') {
  return {slot: 3, mode_sel: 2, target_deg: 25, amplitude_deg: 25,
    offset_deg: 0, live_target_deg: 0, source_mode: 'sine', phase: 'tracking',
    source, start_time: start, duration_ms: 5000, reference: null};
}
function setup(source = 'host') {
  run("currentModeSlot = null; activeTraj = {}; scopeData = []; autoFitSamples = []; autoFitContextKey = ''; autoFitLastUpdate = null; refDelayMs = 0; autoFitEnabled = true; mode3Preview = null; scopePaused = false; isConnected = true; boardSnapshot = null; lastBoardAt = 0");
  const s = state(source);
  context.applyTrajectoryState(s);
  return s;
}
function feed(t, y, overrides = {}) {
  context.onTelemetryFrame(Object.assign({timestamp: t, state: 2, motor_en: 1,
    alpha_deg_precise: y, raw_adc: 3196, zero_offset: 3196, pulse_cnt: Math.round(y * 1040 / 360),
    theta_deg: 0, pwm_duty: 0}, overrides));
}
const delay = () => run('refDelayMs');
const count = () => run('autoFitSamples.length');

async function main() {
  setup();
  let firstChange = null;
  let previous = 0;
  for (let i = 0; i <= 240; i++) {
    const seconds = i * .05;
    feed(start + seconds, 8 + 25 * Math.sin(omega * (seconds - .65)));
    const current = delay();
    if (current !== 0 && firstChange === null) firstChange = seconds;
    assert.ok(Math.abs(current - previous) <= 46, 'each automatic adjustment is bounded');
    previous = current;
  }
  assert.ok(firstChange !== null && firstChange < 2, `begins during motion, first update ${firstChange}s`);
  assert.ok(Math.abs(delay() - 650) <= 10, `host delay converges: ${delay()}`);
  assert.match(element('delayFitStatus').textContent, /主机估计相位/);

  for (let i = 241; i <= 520; i++) {
    const seconds = i * .05;
    feed(start + seconds, 8 + 25 * Math.sin(omega * (seconds - 1.10)));
  }
  assert.ok(Math.abs(delay() - 1100) <= 10, `continuously follows a changed delay: ${delay()}`);

  context.setRefDelay(100);
  assert.equal(run('autoFitEnabled'), false, 'manual edit disables automatic fitting');
  assert.equal(element('chkAutoDelayFit').checked, false);
  assert.equal(element('chkAutoDelayFitTab1').checked, false);
  for (let i = 521; i <= 580; i++) {
    const seconds = i * .05;
    feed(start + seconds, 8 + 25 * Math.sin(omega * (seconds - 1.10)));
  }
  assert.equal(delay(), 100, 'manual setting is not overwritten');
  assert.equal(context.autoFitMode3Delay(true), true);
  assert.equal(run('autoFitEnabled'), true);

  const board = setup('board');
  let snapshotDelay = 0;
  for (let i = 0; i <= 260; i++) {
    const seconds = i * .05;
    const t = start + seconds;
    if (i % 4 === 0) {
      const phase = omega * seconds + .87;
      board.reference = {steady: true, center_deg: 0, position_deg: 25 * Math.sin(phase),
        velocity_deg_s: 25 * omega * Math.cos(phase)};
      board.start_time = t; // Real STATE updates use a fresh receive time.
      context.sampleTime = t;
      run('boardSnapshot = {}; lastBoardAt = sampleTime');
      context.applyTrajectoryState(board);
      if (i === 200) snapshotDelay = delay();
    }
    feed(t, 4 + 25 * Math.sin(omega * (seconds - .45) + .87));
  }
  assert.ok(Math.abs(delay() - 450) <= 10, `uses board phase despite refreshed start time: ${delay()}`);
  assert.ok(snapshotDelay > 0 && count() > 15, 'successive STATE frames retain the fit window');
  assert.match(element('delayFitStatus').textContent, /板端相位/);
  const historical = run('scopeData[10].refBasis');
  const expected = historical.center + historical.p * Math.cos(omega * .65) - historical.q * Math.sin(omega * .65);
  context.setRefDelay(650);
  assert.ok(Math.abs(run('scopeData[10].ref') - expected) < 1e-9, 'historical points keep their own reference phase');

  board.amplitude_deg = 30;
  context.applyTrajectoryState(board);
  assert.equal(count(), 0, 'amplitude changes discard old fitting samples');
  context.toggleAutoDelayFit(true);
  feed(start + 20, 5, {state: 0, motor_en: 0});
  assert.equal(count(), 0, 'stopped motor cannot produce fit samples');
  run('lastBoardAt = 1000');
  feed(start + 21, 5);
  assert.equal(count(), 0, 'stale board phase is rejected');

  setup();
  for (let i = 0; i <= 150; i++) feed(start + i * .05, 7);
  assert.equal(delay(), 0, 'stationary data cannot adjust the delay');
  feed(start + 20, 7);
  assert.equal(count(), 1, 'a telemetry gap starts a new fit window');
  const nonSine = state();
  nonSine.source_mode = 'manual';
  nonSine.phase = 'manual';
  context.applyTrajectoryState(nonSine);
  assert.equal(count(), 0, 'manual mode clears sine samples');
  feed(start + 20.05, 20);
  assert.equal(count(), 0, 'manual targets are never fitted as a sine');
  assert.equal(context.autoFitMode3Delay(true), false);

  // Replay an existing real capture when available. This is a software replay,
  // not a claim of physical tracking accuracy for the current firmware.
  const capturePath = path.join(__dirname, '..', 'scratch', 'mode3_config_1040', 'final_E8D2_sine25_60s_20261103_fast.json');
  if (fs.existsSync(capturePath)) {
    const capture = JSON.parse(fs.readFileSync(capturePath, 'utf8')).filter(x => x.stage === 'mode3' && x.fsm === 2 && x.enabled);
    assert.ok(capture.length > 200);
    const host = setup();
    host.start_time = capture[0].host_time;
    context.applyTrajectoryState(host);
    let changes = 0, old = delay();
    for (const sample of capture) {
      feed(sample.host_time, sample.pulse_count * 360 / 1040);
      const now = delay();
      let step = Math.abs(now - old);
      if (step > 2500) step = 5000 - step;
      assert.ok(step <= 46, `recorded telemetry step is bounded: ${step}`);
      assert.ok(now >= -2500 && now <= 2500);
      if (now !== old) changes++;
      old = now;
    }
    assert.ok(changes > 10, 'real captured motion drives ongoing fitting');
    console.log(`Recorded telemetry replay: ${capture.length} frames, ${changes} gradual updates`);
  }

  assert.equal(requests, 0, 'automatic fitting sends no HTTP or motor commands');
  setup();
  context.onMode3OffsetSlider(4, true);
  assert.equal(Number(element('rng_mode3Offset').value), 4);
  assert.equal(Number(element('rng_diagMode3Offset').value), 4, 'both offset sliders stay synchronized');
  context.sendMode3OffsetStep(1);
  assert.equal(Number(element('rng_mode3Offset').value), 5);
  assert.equal(Number(element('rng_diagMode3Offset').value), 5);
  assert.equal(JSON.parse(sentRequests[1].options.body).offset_deg, 5, 'step uses current slider value');
  const beforeTrajectory = requests;
  assert.equal(await context.submitTrajectory(2, 25, 5000), true, 'successful trajectory command returns success');
  assert.equal(requests, beforeTrajectory + 1);
  console.log(`Mode 3 GUI delay checks passed; first adjustment at ${firstChange.toFixed(2)} s`);
}

main().catch(error => { console.error(error); process.exitCode = 1; });
