import { AUDIUS_API, AUDIUS_APP, audiusJson, sendJson, TRACK_ID_RE } from '../_lib/audius.mjs';

export default async function handler(req, res) {
  try {
    const url = new URL(req.url || '/', 'http://localhost');
    const trackId = url.searchParams.get('id') || '';
    if (!TRACK_ID_RE.test(trackId)) {
      sendJson(res, 400, { error: 'Invalid track ID.' });
      return;
    }
    const payload = await audiusJson(`/tracks/${trackId}`, [], 8000);
    const track = payload?.data;
    const streamable = track?.access?.stream ?? track?.is_streamable ?? false;
    if (!streamable) {
      sendJson(res, 403, { error: 'This track is not available for streaming.' });
      return;
    }

    const streamUrl = `${AUDIUS_API}/tracks/${trackId}/stream?app_name=${encodeURIComponent(AUDIUS_APP)}`;
    let resolved = await fetch(streamUrl, {
      method: 'HEAD',
      redirect: 'follow',
      headers: { 'User-Agent': 'Resonance/0.1 (+web deployment)' },
      signal: AbortSignal.timeout(8000),
    });

    if (resolved.status === 405) {
      resolved = await fetch(streamUrl, {
        method: 'GET',
        redirect: 'follow',
        headers: {
          'User-Agent': 'Resonance/0.1 (+web deployment)',
          Range: 'bytes=0-0',
        },
        signal: AbortSignal.timeout(8000),
      });
    }

    if (resolved.status === 404) {
      sendJson(res, 424, { error: "This upload's audio stream is unavailable. You can load a local audio file for this cover." });
      return;
    }
    if (!resolved.ok && resolved.status !== 206) {
      sendJson(res, 502, { error: `Audius stream unavailable (HTTP ${resolved.status}).` });
      return;
    }

    sendJson(res, 200, { url: resolved.url }, 'no-store');
  } catch (err) {
    sendJson(res, 502, { error: `Audius is unavailable for this request: ${err?.message || err}` });
  }
}
