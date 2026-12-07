import assert from 'node:assert/strict';
import test from 'node:test';
import { detectSpectralPeaks, ModalSurface, modeTargets } from '../src/modalSurface.ts';
import { chooseMaterialPalette } from '../src/materialPalette.ts';

const spectrum = (frequencies, sampleRate = 44100) => {
  const bins = new Uint8Array(4096);
  for (const hz of frequencies) {
    const center = hz * bins.length * 2 / sampleRate;
    for (let offset = -3; offset <= 3; offset += 1) {
      const index = Math.round(center) + offset;
      bins[index] = Math.max(bins[index], Math.round(235 * Math.exp(-offset * offset / 1.8)));
    }
  }
  return bins;
};

test('separate tones and a chord excite different nodal structures', () => {
  const single = detectSpectralPeaks(spectrum([108]), 44100);
  const higher = detectSpectralPeaks(spectrum([216]), 44100);
  const chord = detectSpectralPeaks(spectrum([108, 216, 370]), 44100);
  assert.ok(single.some((peak) => Math.abs(peak.hz - 108) < 6));
  assert.ok(higher.some((peak) => Math.abs(peak.hz - 216) < 6));
  assert.ok(chord.length >= 3);

  const nodalMask = (peaks) => {
    const surface = new ModalSurface(64);
    surface.amplitudes.set(modeTargets(peaks));
    surface.renderField();
    return surface.field.map((value) => Math.abs(value) < 0.16 ? 1 : 0);
  };
  const difference = (a, b) => a.reduce((total, value, index) => total + (value !== b[index] ? 1 : 0), 0) / a.length;
  assert.ok(difference(nodalMask(single), nodalMask(higher)) > 0.12);
  assert.ok(difference(nodalMask(single), nodalMask(chord)) > 0.12);
});

test('silent input releases modes smoothly', () => {
  const surface = new ModalSurface(16);
  const target = modeTargets([{ hz: 108, energy: 1 }]);
  surface.approach(target, 0.2);
  const excited = Math.max(...surface.amplitudes);
  surface.approach(modeTargets([]), 0.2);
  const released = Math.max(...surface.amplitudes);
  assert.ok(excited > 0.2);
  assert.ok(released > 0 && released < excited);
});

test('minority cover accents remain in full material roles', () => {
  const palette = ['#0294c3', '#fcba12', '#121313', '#cbc59b', '#01939c',
    '#019caa', '#028dbc', '#34a3cc', '#be2e25', '#03924c'];
  const proportions = [0.28, 0.17, 0.17, 0.11, 0.1, 0.07, 0.04, 0.025, 0.015, 0.01];
  const roles = chooseMaterialPalette({ palette, proportions });
  assert.equal(roles.accent, '#be2e25');
  assert.equal(roles.ground, '#121313');
  assert.ok(Object.values(roles.roles).includes(1));
  assert.ok(Object.values(roles.roles).includes(3));
  const monochrome = chooseMaterialPalette({ palette: ['#181818', '#dedede'], proportions: [0.8, 0.2] });
  assert.ok(Object.values(monochrome.roles).every((index) => index === 0 || index === 1));
});
