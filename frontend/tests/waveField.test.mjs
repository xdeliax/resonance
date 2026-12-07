import assert from 'node:assert/strict';
import test from 'node:test';
import { TravellingWave } from '../src/waveField.ts';

/** Wave-field sanity. Mirrors the historical beachDynamics.test.mjs. The
 *  class was extracted from `beachDynamics.ts` verbatim to keep the solver
 *  bit-for-bit stable; the test is the proof. */

test('one local impact arrives later at a distant point, retains momentum, then settles', () => {
  const w = new TravellingWave();
  w.impulse(0.35, 0.5, 2, 0.025);
  assert.equal(w.sample(0.60, 0.5, 0), 0);
  let near = -1, far = -1, peak = 0;
  const energy = () => w.height.reduce((s, h, i) => s + h * h + w.velocity[i] ** 2, 0);
  for (let i = 0; i < 180; i += 1) {
    w.step(1 / 60);
    peak = Math.max(peak, energy());
    if (near < 0 && Math.abs(w.sample(0.38, 0.5, 0)) > 0.0005) near = i / 60;
    if (far < 0 && Math.abs(w.sample(0.60, 0.5, 0)) > 0.0005) far = i / 60;
  }
  assert(near >= 0 && far > near + 0.2, `arrival times: ${near}, ${far}`);
  assert(energy() > 0, 'motion persists after a one-time input');
  for (let i = 0; i < 600; i += 1) w.step(1 / 60);
  assert(energy() < peak * 0.001, 'energy decays with no new input');
  assert(w.data.every(Number.isFinite));
});

test('a silent wave stays zero and strong repeated impacts stay bounded', () => {
  const silent = new TravellingWave();
  const driven = new TravellingWave();
  for (let i = 0; i < 600; i += 1) {
    silent.step(1 / 60);
    driven.impulse(0.5, 0.5, 10);
    driven.step(1 / 60);
  }
  assert(silent.data.every(v => v === 0));
  assert(driven.height.every(v => Math.abs(v) <= 0.220001), `peak ${driven.peakHeight()}`);
  assert(driven.velocity.every(v => Math.abs(v) <= 2.000001));
});

test('reset returns to zero for a fresh engine', () => {
  const w = new TravellingWave();
  for (let i = 0; i < 240; i += 1) { w.impulse(0.3, 0.7, 1.5); w.step(1 / 60); }
  assert(w.peakHeight() > 0.001);
  w.reset();
  assert.equal(w.peakHeight(), 0);
  assert.equal(w.peakVelocity(), 0);
});