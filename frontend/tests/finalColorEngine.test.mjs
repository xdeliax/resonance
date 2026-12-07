import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('FinalColorEngine derives synesthesia hue for B&W covers, enforces motif clustering & min dwell, and gates rare rainbow peaks', async () => {
  const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
  try {
    const {
      FinalColorEngine,
      buildClusterSlots,
      hueFromToneAngle,
    } = await server.ssrLoadModule('/src/finalColorEngine.ts');

    const monochromePalette = {
      ground: '#101010',
      primary: '#7a7a7a',
      secondary: '#525252',
      accent: '#b4b4b4',
      light: '#e2e2e2',
      shadow: '#2a2a2a',
      roles: { ground: 0, primary: 1, secondary: 2, accent: 3, light: 4, shadow: 5 },
    };

    const builtBw = buildClusterSlots(monochromePalette, 0, hueFromToneAngle(Math.PI * 0.5), null);
    assert.equal(builtBw.isColorlessCover, true);
    const hsl = { h: 0, s: 0, l: 0 };
    builtBw.slots[1].getHSL(hsl);
    assert.ok(hsl.s > 0.35, `B&W cover should derive vivid synesthesia saturation, got ${hsl.s}`);

    // Vivid cover palette for recurring section motif + dwell + lead/follow verification
    const vividPalette = {
      ground: '#0a0e14',
      primary: '#1b6ca8',
      secondary: '#d4a024',
      accent: '#c93b2b',
      light: '#dfdcd2',
      shadow: '#14334d',
      roles: { ground: 0, primary: 1, secondary: 2, accent: 3, light: 4, shadow: 5 },
    };

    const signature = {
      version: 3,
      windowSeconds: 6,
      modeWeights: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
      method: 'test',
      sections: [
        { start: 0, end: 8, bands: [0.3, 0.4, 0.3], energy: 0.3, change: 0.1, toneAngle: 0.2, toneConfidence: 0.8, motif: 0 },
        { start: 8, end: 22, bands: [0.5, 0.3, 0.2], energy: 0.8, change: 0.75, toneAngle: 1.5, toneConfidence: 0.85, motif: 1 },
        { start: 22, end: 36, bands: [0.3, 0.4, 0.3], energy: 0.3, change: 0.70, toneAngle: 0.2, toneConfidence: 0.8, motif: 0 },
        { start: 36, end: 52, bands: [0.5, 0.3, 0.2], energy: 0.85, change: 0.75, toneAngle: 1.5, toneConfidence: 0.85, motif: 1 },
      ],
    };

    const engine = new FinalColorEngine(vividPalette);
    engine.reset(signature);

    // Recurring motif ID always maps deterministically to the same slot.
    assert.equal(engine.slotForMotif(0), engine.slotForMotif(0));
    assert.equal(engine.slotForMotif(1), engine.slotForMotif(1));
    assert.notEqual(engine.slotForMotif(0), engine.slotForMotif(1));

    // At t = 7.6s (within 1 beat of t = 8s chorus boundary), min dwell prevents immediate flicker if dwell < 12s,
    // after resetting dwell at t=0, initial reset had dwell=99, wait 14s or verify 1-beat lookahead triggers ink lead!
    engine.update(1 / 60, true, signature, 7.6, 0.5, 0.4, 0.5);
    assert.ok(engine.inkTransitionProgress < 1, 'creature ink should lead 1 beat before high-confidence section boundary');

    // Immediate jump at t = 9s (< 12s dwell) should NOT re-trigger rapid swap when another motif arrives too early.
    const progressBeforeFastJump = engine.inkTransitionProgress;
    engine.update(1 / 60, true, signature, 22.1, 0.4, 0.4, 0.5);
    assert.ok(engine.inkTransitionProgress >= progressBeforeFastJump, 'min dwell (12s) must suppress rapid back-to-back flips');

    // Room luminance must stay dark (<= 0.175 HSL lightness) so creature stays hero.
    const roomHsl = { h: 0, s: 0, l: 0 };
    engine.roomColor.getHSL(roomHsl);
    assert.ok(roomHsl.l <= 0.175, `room luminance must stay capped dark, got ${roomHsl.l}`);

    // Fast layer: normal onset (<0.72) keeps rainbowFlash = 0; big peak (>=0.72) unlocks brief full-spectrum sheen.
    engine.triggerFastHit(0.45);
    assert.equal(engine.rainbowFlash, 0);
    engine.triggerFastHit(0.92);
    assert.ok(engine.rainbowFlash > 0.5);
  } finally {
    await server.close();
  }
});
