import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_PLATE, modeResponse, PhysicalPlateField, plateModes } from '../src/physicalPlateModel.ts';

test('plate size and thickness change resonances according to the thin-plate equation', () => {
  const first = plateModes(DEFAULT_PLATE)[0];
  const wide = plateModes({ ...DEFAULT_PLATE, sideMeters: DEFAULT_PLATE.sideMeters * 2 })[0];
  const thick = plateModes({ ...DEFAULT_PLATE, thicknessMeters: DEFAULT_PLATE.thicknessMeters * 2 })[0];
  assert.ok(Math.abs(wide.hz / first.hz - .25) < 1e-10);
  assert.ok(Math.abs(thick.hz / first.hz - 2) < 1e-10);
  assert.ok(Math.abs(modeResponse(first, first.hz, DEFAULT_PLATE.dampingRatio).im) >
    Math.abs(modeResponse(first, first.hz * 1.6, DEFAULT_PLATE.dampingRatio).im));
});

test('distinct tones and a chord create distinct nodal fields', () => {
  const fieldFor = (peaks) => {
    const field = new PhysicalPlateField(64);
    field.step(peaks, 3, 1);
    return { intensity: field.intensity, modes: field.active(4) };
  };
  const low = fieldFor([{ hz: 108, energy: 1 }]);
  const mid = fieldFor([{ hz: 216, energy: 1 }]);
  const high = fieldFor([{ hz: 432, energy: 1 }]);
  const chord = fieldFor([{ hz: 108, energy: .8 }, { hz: 216, energy: .8 }, { hz: 432, energy: .8 }]);
  const different = (a, b) => a.reduce((sum, value, index) => sum + (Math.abs(value - b[index]) > .15 ? 1 : 0), 0) / a.length;
  assert.ok(different(low.intensity, mid.intensity) > .15);
  assert.ok(different(mid.intensity, high.intensity) > .15);
  assert.ok(different(low.intensity, chord.intensity) > .15);
  assert.notEqual(low.modes[0].id, mid.modes[0].id);
  assert.notEqual(mid.modes[0].id, high.modes[0].id);
});

test('removing the drive releases the visible envelope without an abrupt reset', () => {
  const field = new PhysicalPlateField(32);
  field.step([{ hz: 108, energy: 1 }], 2, 1);
  const before = Math.max(...field.intensity);
  field.step([], 0.1, 1);
  const after = Math.max(...field.intensity);
  assert.ok(after > 0 && after < before);
});

test('a frequency change reorganizes the field over time', () => {
  const field = new PhysicalPlateField(48);
  field.step([{ hz: 108, energy: 1 }], 3, 1);
  const before = field.intensity.slice();
  field.step([{ hz: 432, energy: 1 }], 1 / 30, 1);
  const firstFrame = field.intensity.slice();
  for (let i = 0; i < 120; i += 1) field.step([{ hz: 432, energy: 1 }], 1 / 30, 1);
  const settled = field.intensity;
  const distance = (a, b) => a.reduce((sum, value, index) => sum + Math.abs(value - b[index]), 0) / a.length;
  assert.ok(distance(before, firstFrame) < distance(before, settled) * .15);
  assert.ok(distance(firstFrame, settled) > .1);
});

test('quiet and loud versions of one tone retain the same nodal geometry', () => {
  const quiet = new PhysicalPlateField(48);
  const loud = new PhysicalPlateField(48);
  quiet.step([{ hz: 216, energy: .12 }], 3, 1);
  loud.step([{ hz: 216, energy: .9 }], 3, 1);
  const difference = quiet.intensity.reduce((sum, value, index) =>
    sum + Math.abs(value - loud.intensity[index]), 0) / quiet.intensity.length;
  assert.ok(difference < .01);
  assert.ok(quiet.pixels[1] < loud.pixels[1]);
});
