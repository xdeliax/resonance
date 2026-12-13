import { getFeaturedTracks, sendJson } from '../_lib/audius.mjs';

export default async function handler(_req, res) {
  try {
    const tracks = await getFeaturedTracks();
    if (!tracks.length) {
      sendJson(res, 502, { error: 'The featured Audius tracks are unavailable right now.' });
      return;
    }
    sendJson(res, 200, { tracks }, 'public, s-maxage=900, stale-while-revalidate=3600');
  } catch (err) {
    sendJson(res, 502, { error: `Audius is unavailable for this request: ${err?.message || err}` });
  }
}
