import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { createServer } from 'vite';
import { sampleFlow04Score, strokesFlow04Score } from '../src/flow04Score.ts';

test('strokesFlow04Score preserves 1:20–2:10 surge and requested palette', () => {
  const taut = sampleFlow04Score(strokesFlow04Score, 74);
  const launch = sampleFlow04Score(strokesFlow04Score, 82);
  const crest = sampleFlow04Score(strokesFlow04Score, 105);
  assert.equal(strokesFlow04Score.phases[taut.phase].name, 'TAUT');
  assert.equal(strokesFlow04Score.phases[launch.phase].name, 'LAUNCH');
  assert.equal(strokesFlow04Score.phases[crest.phase].name, 'ROLL HIGH');
  assert.ok(crest.state.bands > taut.state.bands);
  assert.ok(crest.state.forward > taut.state.forward);
  assert.ok(crest.state.flowSpeed > taut.state.flowSpeed);
});

test('Flow04Motion drives distinct behaviors from analysis.ts & replays deterministically', async () => {
  const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
  try {
    const { Flow04Motion, FLOW04_STEP } = await server.ssrLoadModule('/src/flow04Motion.ts');
    const cached = JSON.parse(
      fs.readFileSync(
        '../backend/cache/73dec642074ea0ea15a09fd86e079b23a90074d9a75036e63c91a143d5500ad1.json',
        'utf8',
      ),
    );

    const a = new Flow04Motion(cached);
    const b = new Flow04Motion(cached);
    a.replay(74);
    b.replay(74);

    // Step 12 seconds from 1:14 lead-in across the 1:20 LAUNCH surge.
    let sawAttackPinch = false;
    for (let i = 0; i < 12 * 60; i += 1) {
      a.step(1.2);
      b.step(1.2);
      if (a.pinch > 0.25 && a.wave.peakHeight() > 0.005) sawAttackPinch = true;
    }

    assert.ok(sawAttackPinch, 'musical attacks should trigger wave ripples and ribbon pinch');
    assert.ok(a.attackCount > 0 && a.beatCount > 0);
    assert.ok(a.energy > 0.2 && a.forward > 0.15, 'sustained energy should drive forward momentum');
    assert.equal(a.phaseName, 'LAUNCH');
    assert.equal(a.time, b.time);
    assert.equal(a.wave.peakHeight(), b.wave.peakHeight(), 'replay at 74s should be deterministic');
    assert.equal(a.grainX[0], b.grainX[0]);

    // Grains remain toroidally bounded inside [0, 1) during sustained forward flow.
    for (let i = 0; i < a.grainX.length; i += 1) {
      assert.ok(a.grainX[i] >= 0 && a.grainX[i] < 1);
      assert.ok(a.grainY[i] >= 0 && a.grainY[i] < 1);
    }

    // Quiet/idle damping settles wave ripples and pinch cleanly.
    const peakBeforeSettle = a.wave.peakHeight();
    for (let i = 0; i < 180; i += 1) a.stepIdle(FLOW04_STEP, null);
    assert.ok(a.wave.peakHeight() < peakBeforeSettle * 0.25, 'quiet settling should damp waves');
    assert.ok(a.pinch < 0.05, 'pinch should decay during quiet settling');

    // audioInfluence=0 suppresses audio attacks while keeping the artistic score timeline alive.
    const noAudio = new Flow04Motion(cached);
    noAudio.replay(74);
    for (let i = 0; i < 120; i += 1) noAudio.step(0);
    assert.equal(noAudio.attackCount, 0);
    assert.equal(noAudio.wave.peakHeight(), 0);
    assert.equal(noAudio.phaseName, 'TAUT');
  } finally {
    await server.close();
  }
});
