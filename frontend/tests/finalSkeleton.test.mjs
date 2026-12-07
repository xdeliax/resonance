import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('ChromaSpringTracker normalizes sum(abs(amp)) = 1, anticipates 100ms ahead, and filters <120ms blips', async () => {
  const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
  try {
    const {
      CHROMA_MODES, ChromaSpringTracker, chladniMode,
      evaluateChladniField, evaluateChladniGradient, harmonicComplexity, harmonicTension,
    } = await server.ssrLoadModule('/src/finalSkeleton.ts');

    assert.equal(CHROMA_MODES.length, 12);

    // Build a synthetic song signature where an A4 (440 Hz -> pitch class 9) chord arrives at t = 1.05s.
    const signature = {
      version: 3,
      windowSeconds: 6,
      modeWeights: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
      sections: [],
      method: 'test',
      peakCurves: {
        times: [0, 0.5, 1.04, 1.4],
        peaks: [
          [{ hz: 261.63, energy: 0.9 }], // C4 (pitch class 0)
          [{ hz: 261.63, energy: 0.9 }],
          [{ hz: 440.0, energy: 0.95 }], // A4 (pitch class 9) arrives at 1.04s
          [{ hz: 440.0, energy: 0.95 }],
        ],
      },
    };

    const tracker = new ChromaSpringTracker();
    // At t = 0.96s, 100ms lookahead (1.06s) already anticipates the A4 arrival at 1.04s.
    let amps = tracker.update(1 / 60, true, signature, 0.96, []);
    const l1Before = amps.reduce((s, v) => s + Math.abs(v), 0);
    assert.ok(Math.abs(l1Before - 1) < 1e-5, 'L1 norm must remain 1');

    // A single 16ms blip on E4 (329.63 Hz -> pitch class 4) should be suppressed (<120ms filter).
    const beforeBlip = amps[4];
    amps = tracker.update(0.016, true, signature, 0.97, [{ hz: 329.63, energy: 1.0 }]);
    assert.ok(amps[4] < beforeBlip + 0.08, 'brief <120ms blip should not snap the skeleton');

    // Sustained A4 across 0.4s melts smoothly into pitch class 9.
    for (let i = 0; i < 24; i += 1) {
      amps = tracker.update(1 / 60, true, signature, 1.04 + i / 60, []);
    }
    const l1After = amps.reduce((s, v) => s + Math.abs(v), 0);
    assert.ok(Math.abs(l1After - 1) < 1e-5, 'L1 norm must remain 1 after morph');
    assert.ok(amps[9] > 0.4, `sustained A4 should dominate pitch class 9, got ${amps[9]}`);

    const val = chladniMode(1, 2, 0.25, 0.75);
    assert.ok(Number.isFinite(val));
    const f = evaluateChladniField(amps, 0.3, 0.6);
    const [gx, gy] = evaluateChladniGradient(amps, 0.3, 0.6);
    assert.ok(Number.isFinite(f) && Number.isFinite(gx) && Number.isFinite(gy));

    const pureTone = new Float32Array(12);
    pureTone[0] = 1;
    const richChord = new Float32Array(12);
    richChord[0] = 0.25;
    richChord[4] = 0.25;
    richChord[7] = 0.25;
    richChord[11] = 0.25;
    assert.ok(harmonicComplexity(pureTone) < 0.05);
    assert.ok(harmonicComplexity(richChord) > 0.5);

    // Step 3: B = 1 keeps x=y diagonal nodal line at zero; B != 1 breaks the diagonal.
    assert.ok(Math.abs(evaluateChladniField(amps, 0.32, 0.32, 1.0)) < 1e-6, 'B=1 must keep x=y diagonal zero');
    assert.ok(Math.abs(evaluateChladniField(amps, 0.32, 0.32, 1.25)) > 0.02, 'B!=1 breaks diagonal spine');

    const clashChord = new Float32Array(12);
    clashChord[0] = 0.5;
    clashChord[1] = 0.5; // semitone clash
    assert.ok(harmonicTension(clashChord).tension > harmonicTension(pureTone).tension + 0.4);
  } finally {
    await server.close();
  }
});
