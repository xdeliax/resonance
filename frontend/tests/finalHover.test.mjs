import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createServer } from 'vite';

test('skeleton lens follows the creature instead of the full-screen canvas', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: 'custom' });
  try {
    const { FinalArtwork } = await server.ssrLoadModule('/src/finalScene.ts');
    const art = Object.create(FinalArtwork.prototype);
    Object.assign(art, {
      host: { clientWidth: 1440, clientHeight: 900 },
      camera: new THREE.PerspectiveCamera(42, 1440 / 900, .1, 30),
      lensPos: new THREE.Vector2(), pointerInside: true, lensActive: 0,
      hoverOutline: Array.from({ length: 64 }, () => new THREE.Vector2()), hoverPoint: new THREE.Vector3(),
      elapsed: 8, bassMass: .4, breathScalePos: 1.02,
      bodyMaterial: { uniforms: { uLensActive: { value: 0 } } },
    });
    for (const [width, height, orbit] of [[1440, 900, 0], [1440, 900, .22], [390, 844, -.22]]) {
      art.host.clientWidth = width; art.host.clientHeight = height;
      art.camera.aspect = width / height; art.camera.updateProjectionMatrix();
      art.camera.position.set(Math.sin(orbit) * 5, -.25, Math.cos(orbit) * 5);
      art.camera.lookAt(0, -.1, 0);
      const move = (x, y) => { art.lensPos.set(x / width, y / height); art.updateLensHover(1 / 60); };
      move(width * .5, height * .5);
      assert.equal(art.lensTarget, 1, 'inside the creature activates the lens');
      const edge = art.hoverOutline.reduce((a, b) => a.x < b.x ? a : b);
      move(edge.x - 6, edge.y);
      assert.equal(art.lensTarget, 1, 'a pointer just beside the edge activates the lens');
      move(edge.x - 100, edge.y);
      assert.equal(art.lensTarget, 0, 'empty background beside the creature hides the lens');
      move(width * .5, height - 10);
      assert.equal(art.lensTarget, 0, 'player area below the creature hides the lens');
      art.pointerInside = false; art.updateLensHover(1);
      assert.equal(art.lensTarget, 0, 'leaving the canvas hides the lens');
      assert(art.lensActive < .001, 'lens fades away');
      art.pointerInside = true;
    }
  } finally { await server.close(); }
});
