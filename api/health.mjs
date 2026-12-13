import { sendJson } from './_lib/audius.mjs';

export default async function handler(_req, res) {
  sendJson(res, 200, { ok: true, service: 'resonance-api', mode: 'vercel' });
}
