import type { AudioAnalysis } from './analysis';
import type { SpectralPeak } from './modalSurface';
import type { SongSection } from './songSignature';

const TARGET_SAMPLE_RATE = 22_050;
const FEATURE_FPS = 20;
const HOP = Math.round(TARGET_SAMPLE_RATE / FEATURE_FPS); // 1102
const N_FFT = 2_048;
const HALF_BINS = N_FFT / 2 + 1;

function percentile(sorted: Float64Array, p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function robustNormalize(values: Float64Array, active: Uint8Array): number[] {
  const activeVals: number[] = [];
  for (let i = 0; i < values.length; i += 1) {
    if (active[i] && Number.isFinite(values[i]) && values[i] > 0) {
      activeVals.push(values[i]);
    }
  }
  if (activeVals.length === 0) return new Array(values.length).fill(0);
  const sorted = Float64Array.from(activeVals).sort();
  const low = percentile(sorted, 2);
  const high = percentile(sorted, 98);
  const span = high - low;
  const out = new Array<number>(values.length);
  if (!Number.isFinite(span) || span <= Math.max(1e-12, Math.abs(high) * 1e-9)) {
    for (let i = 0; i < values.length; i += 1) out[i] = active[i] ? 0.5 : 0;
    return out;
  }
  for (let i = 0; i < values.length; i += 1) {
    if (!active[i] || !Number.isFinite(values[i])) {
      out[i] = 0;
    } else {
      const norm = Math.max(0, Math.min(1, (values[i] - low) / span));
      out[i] = Math.round(norm * 1e6) / 1e6;
    }
  }
  return out;
}

function createFftWorkspace(size: number) {
  const bitReverse = new Uint32Array(size);
  const bits = Math.round(Math.log2(size));
  for (let i = 0; i < size; i += 1) {
    let rev = 0;
    for (let b = 0; b < bits; b += 1) {
      if ((i >> b) & 1) rev |= 1 << (bits - 1 - b);
    }
    bitReverse[i] = rev;
  }
  const cosTable = new Float64Array(size / 2);
  const sinTable = new Float64Array(size / 2);
  for (let i = 0; i < size / 2; i += 1) {
    const angle = (-2 * Math.PI * i) / size;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }
  const re = new Float64Array(size);
  const im = new Float64Array(size);

  return function computeMagnitude(input: Float64Array, outMag: Float64Array) {
    for (let i = 0; i < size; i += 1) {
      re[bitReverse[i]] = input[i];
      im[bitReverse[i]] = 0;
    }
    for (let len = 2; len <= size; len <<= 1) {
      const half = len >> 1;
      const step = size / len;
      for (let i = 0; i < size; i += len) {
        for (let j = 0; j < half; j += 1) {
          const twIdx = j * step;
          const wr = cosTable[twIdx];
          const wi = sinTable[twIdx];
          const idx1 = i + j;
          const idx2 = idx1 + half;
          const tr = re[idx2] * wr - im[idx2] * wi;
          const ti = re[idx2] * wi + im[idx2] * wr;
          re[idx2] = re[idx1] - tr;
          im[idx2] = im[idx1] - ti;
          re[idx1] += tr;
          im[idx1] += ti;
        }
      }
    }
    for (let k = 0; k < HALF_BINS; k += 1) {
      outMag[k] = Math.hypot(re[k], im[k]);
    }
  };
}

function trackBeatsAndDownbeats(
  onsetNorm: number[],
  rmsNorm: number[],
  times: number[],
  duration: number,
): { beats: number[]; downbeats: number[] } {
  const n = onsetNorm.length;
  if (n < 16) return { beats: [], downbeats: [] };

  // Autocorrelation over 65–175 BPM (lag in 20 fps frames: ~7 to ~18).
  const minLag = Math.max(6, Math.round((60 / 175) * FEATURE_FPS));
  const maxLag = Math.min(n - 1, Math.round((60 / 65) * FEATURE_FPS));
  let bestLag = Math.round((60 / 120) * FEATURE_FPS);
  let bestCorr = -1;
  for (let lag = minLag; lag <= maxLag; lag += 1) {
    let sum = 0;
    for (let i = lag; i < n; i += 1) {
      sum += onsetNorm[i] * onsetNorm[i - lag];
    }
    const bpm = (60 * FEATURE_FPS) / lag;
    const prior = Math.exp(-0.5 * Math.pow(Math.log2(bpm / 118) / 0.45, 2));
    const score = (sum / Math.max(1, n - lag)) * prior;
    if (score > bestCorr) {
      bestCorr = score;
      bestLag = lag;
    }
  }

  // Ellis DP beat tracker on onset curve.
  const dp = new Float64Array(n);
  const back = new Int32Array(n).fill(-1);
  const lo = Math.max(4, Math.round(bestLag * 0.55));
  const hi = Math.min(n - 1, Math.round(bestLag * 1.8));
  const tightness = 3.2;

  for (let i = 0; i < n; i += 1) {
    const localOnset = onsetNorm[i] * 0.78 + rmsNorm[i] * 0.22;
    let bestPrev = -1;
    let bestScore = localOnset;
    for (let d = lo; d <= hi; d += 1) {
      const prev = i - d;
      if (prev < 0) break;
      const penalty = tightness * Math.pow(Math.log(d / bestLag), 2);
      const candidate = dp[prev] + localOnset - penalty;
      if (candidate > bestScore) {
        bestScore = candidate;
        bestPrev = prev;
      }
    }
    dp[i] = bestScore;
    back[i] = bestPrev;
  }

  let endIdx = n - 1;
  let maxEnd = -Infinity;
  for (let i = Math.max(0, n - bestLag * 2); i < n; i += 1) {
    if (dp[i] > maxEnd) {
      maxEnd = dp[i];
      endIdx = i;
    }
  }

  const beatIndices: number[] = [];
  let cursor = endIdx;
  while (cursor >= 0) {
    beatIndices.push(cursor);
    cursor = back[cursor];
  }
  beatIndices.reverse();

  const beats: number[] = [];
  let lastT = -1;
  for (const idx of beatIndices) {
    const t = Math.round(times[idx] * 1e6) / 1e6;
    if (t >= 0 && t < duration && t > lastT) {
      beats.push(t);
      lastT = t;
    }
  }

  // Choose downbeat phase (0..3) with strongest energy/onset accent.
  const downbeats: number[] = [];
  if (beats.length >= 4) {
    const phaseScores = [0, 0, 0, 0];
    for (let i = 0; i < beats.length; i += 1) {
      const f = Math.min(n - 1, Math.round(beats[i] * FEATURE_FPS));
      phaseScores[i % 4] += rmsNorm[f] * 0.55 + onsetNorm[f] * 0.45;
    }
    let bestPhase = 0;
    for (let p = 1; p < 4; p += 1) {
      if (phaseScores[p] > phaseScores[bestPhase]) bestPhase = p;
    }
    for (let i = bestPhase; i < beats.length; i += 4) {
      downbeats.push(beats[i]);
    }
  } else if (beats.length > 0) {
    downbeats.push(beats[0]);
  }

  return { beats, downbeats };
}

function downmixAndResample(buffer: AudioBuffer): Float32Array {
  const numChannels = Math.max(1, buffer.numberOfChannels);
  const srcLen = buffer.length;
  const mono = new Float32Array(srcLen);
  for (let ch = 0; ch < numChannels; ch += 1) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < srcLen; i += 1) mono[i] += data[i] / numChannels;
  }
  if (buffer.sampleRate === TARGET_SAMPLE_RATE) return mono;

  const ratio = buffer.sampleRate / TARGET_SAMPLE_RATE;
  const dstLen = Math.max(1, Math.floor(srcLen / ratio));
  const resampled = new Float32Array(dstLen);
  for (let i = 0; i < dstLen; i += 1) {
    const srcPos = i * ratio;
    const lo = Math.floor(srcPos);
    const hi = Math.min(srcLen - 1, lo + 1);
    const frac = srcPos - lo;
    resampled[i] = mono[lo] * (1 - frac) + mono[hi] * frac;
  }
  return resampled;
}

export async function analyzeAudioInBrowser(file: File, sha256: string): Promise<AudioAnalysis> {
  const AudioCtx = window.AudioContext;
  const ctx = new AudioCtx();
  let audioBuffer: AudioBuffer;
  try {
    const bytes = await file.arrayBuffer();
    audioBuffer = await ctx.decodeAudioData(bytes);
  } finally {
    await ctx.close().catch(() => {});
  }

  const audio = downmixAndResample(audioBuffer);
  if (audio.length === 0) {
    throw new Error('The selected audio file contains no decodable audio samples.');
  }

  const duration = audio.length / TARGET_SAMPLE_RATE;
  const frameCount = Math.max(1, Math.floor(audio.length / HOP));
  const frameRate = TARGET_SAMPLE_RATE / HOP;

  const hann = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i += 1) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / N_FFT));
  }

  const fft = createFftWorkspace(N_FFT);
  const windowed = new Float64Array(N_FFT);
  const mag = new Float64Array(HALF_BINS);
  const prevLog = new Float64Array(HALF_BINS);

  const hzPerBin = TARGET_SAMPLE_RATE / N_FFT;
  const frequencies = new Float64Array(HALF_BINS);
  const binChroma = new Int8Array(HALF_BINS).fill(-1);
  for (let k = 0; k < HALF_BINS; k += 1) {
    const hz = k * hzPerBin;
    frequencies[k] = hz;
    if (hz >= 65 && hz <= 2100) {
      const midi = Math.round(69 + 12 * Math.log2(hz / 440));
      binChroma[k] = ((midi % 12) + 12) % 12;
    }
  }

  const rmsRaw = new Float64Array(frameCount);
  const centroidRaw = new Float64Array(frameCount);
  const onsetRaw = new Float64Array(frameCount);
  const loudnessRaw = new Float64Array(frameCount);
  const changeRaw = new Float64Array(frameCount);
  const balance = [new Float64Array(frameCount), new Float64Array(frameCount), new Float64Array(frameCount)];
  const chroma = Array.from({ length: 12 }, () => new Float64Array(frameCount));
  const modalRaw = Array.from({ length: 6 }, () => new Float64Array(frameCount));
  const modalRanges: [number, number][] = [[65, 115], [115, 200], [200, 350], [350, 610], [610, 1070], [1070, 1900]];

  const sampleIndices: number[] = [];
  for (let f = 0; f < frameCount; f += 4) {
    if (f / frameRate <= duration) sampleIndices.push(f);
  }
  const sampleMagRows = new Map<number, Float64Array>();
  const sampleSet = new Set(sampleIndices);
  const peakMaxPerFrame = new Float64Array(frameCount);

  const halfN = N_FFT / 2;
  for (let f = 0; f < frameCount; f += 1) {
    const center = f * HOP;
    let sqSum = 0;
    for (let i = 0; i < N_FFT; i += 1) {
      const idx = center - halfN + i;
      const s = idx >= 0 && idx < audio.length ? audio[idx] : 0;
      sqSum += s * s;
      windowed[i] = s * hann[i];
    }
    rmsRaw[f] = Math.sqrt(sqSum / N_FFT);
    fft(windowed, mag);

    let magSum = 0;
    let freqMagSum = 0;
    let magSqSum = 0;
    let flux = 0;
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let peakMax = 0;

    for (let k = 0; k < HALF_BINS; k += 1) {
      const m = mag[k];
      const hz = frequencies[k];
      magSum += m;
      freqMagSum += hz * m;
      magSqSum += m * m;

      const logM = Math.log1p(m);
      if (f > 0 && logM > prevLog[k]) flux += logM - prevLog[k];
      prevLog[k] = logM;

      if (hz >= 30 && hz < 180) b0 += m;
      else if (hz >= 180 && hz < 1600) b1 += m;
      else if (hz >= 1600 && hz < 8500) b2 += m;

      const pc = binChroma[k];
      if (pc >= 0) chroma[pc][f] += m * m;

      if (hz >= 65 && hz <= 1900 && m > peakMax) peakMax = m;
    }

    centroidRaw[f] = magSum > 1e-9 ? freqMagSum / magSum : 0;
    onsetRaw[f] = flux / HALF_BINS;
    changeRaw[f] = flux / HALF_BINS;
    loudnessRaw[f] = Math.sqrt(magSqSum / HALF_BINS);
    peakMaxPerFrame[f] = peakMax;

    const bTotal = Math.max(b0 + b1 + b2, 1e-9);
    balance[0][f] = b0 / bTotal;
    balance[1][f] = b1 / bTotal;
    balance[2][f] = b2 / bTotal;

    for (let r = 0; r < 6; r += 1) {
      const [loHz, hiHz] = modalRanges[r];
      let sum = 0;
      let count = 0;
      for (let k = 0; k < HALF_BINS; k += 1) {
        if (frequencies[k] >= loHz && frequencies[k] < hiHz) {
          sum += mag[k];
          count += 1;
        }
      }
      modalRaw[r][f] = count > 0 ? sum / count : 0;
    }

    if (sampleSet.has(f)) {
      sampleMagRows.set(f, Float64Array.from(mag));
    }
  }

  let maxRms = 0;
  for (let f = 0; f < frameCount; f += 1) if (rmsRaw[f] > maxRms) maxRms = rmsRaw[f];
  const activeFloor = Math.max(maxRms * 1e-5, 1e-8);
  const active = new Uint8Array(frameCount);
  for (let f = 0; f < frameCount; f += 1) active[f] = rmsRaw[f] > activeFloor ? 1 : 0;

  const times = Array.from({ length: frameCount }, (_, f) => Math.round((f / frameRate) * 1e4) / 1e4);
  const rmsNorm = robustNormalize(rmsRaw, active);
  const brightNorm = robustNormalize(centroidRaw, active);
  const onsetNorm = robustNormalize(onsetRaw, active);

  // Normalize song-profile level and spectral change.
  const activeLoud: number[] = [];
  const changeVals = Array.from(changeRaw);
  for (let f = 0; f < frameCount; f += 1) {
    if (active[f]) activeLoud.push(loudnessRaw[f]);
  }
  const loudScale = Math.max(percentile(Float64Array.from(activeLoud).sort(), 90), 1e-9);
  const changeScale = Math.max(percentile(Float64Array.from(changeVals).sort(), 95), 1e-9);
  const level = new Float64Array(frameCount);
  const change = new Float64Array(frameCount);
  for (let f = 0; f < frameCount; f += 1) {
    level[f] = active[f] ? Math.max(0, Math.min(1, loudnessRaw[f] / loudScale)) : 0;
    change[f] = Math.max(0, Math.min(1, changeRaw[f] / changeScale));
  }

  // 6-second sections + Circle-of-Fifths key angle + motif clustering.
  const meanRange = (arr: Float64Array, first: number, last: number) => {
    if (last <= first) return 0;
    let s = 0;
    for (let i = first; i < last; i += 1) s += arr[i];
    return s / (last - first);
  };

  const windowSec = 6.0;
  const rawSections: Omit<SongSection, 'motif'>[] = [];
  for (let start = 0; start < duration; start += windowSec) {
    const end = Math.min(duration, start + windowSec);
    if (end <= start + 0.01 && rawSections.length > 0) break;
    const first = Math.min(frameCount, Math.floor(start * frameRate));
    const last = Math.min(frameCount, Math.max(first + 1, Math.floor(end * frameRate)));
    const mix: [number, number, number] = [
      Math.round(meanRange(balance[0], first, last) * 1e5) / 1e5,
      Math.round(meanRange(balance[1], first, last) * 1e5) / 1e5,
      Math.round(meanRange(balance[2], first, last) * 1e5) / 1e5,
    ];
    const pitch = new Float64Array(12);
    let pitchSum = 0;
    for (let pc = 0; pc < 12; pc += 1) {
      pitch[pc] = meanRange(chroma[pc], first, last);
      pitchSum += pitch[pc];
    }
    const denom = Math.max(pitchSum, 1e-9);
    let dirX = 0;
    let dirY = 0;
    for (let idx = 0; idx < 12; idx += 1) {
      const w = pitch[(7 * idx) % 12] / denom;
      const angle = (idx * 2 * Math.PI) / 12;
      dirX += w * Math.cos(angle);
      dirY += w * Math.sin(angle);
    }
    const magDir = Math.hypot(dirX, dirY);
    rawSections.push({
      start: Math.round(start * 1000) / 1000,
      end: Math.round(end * 1000) / 1000,
      bands: mix,
      energy: Math.round(meanRange(level, first, last) * 1e5) / 1e5,
      change: Math.round(meanRange(change, first, last) * 1e5) / 1e5,
      toneAngle: Math.round(Math.atan2(dirY, dirX) * 1e5) / 1e5,
      toneConfidence: Math.round(Math.min(1, magDir * 3) * 1e5) / 1e5,
    });
  }

  const vectors = rawSections.map((s) => [
    s.bands[0], s.bands[1], s.bands[2], s.energy, s.change,
    Math.cos(s.toneAngle) * s.toneConfidence * 0.3,
    Math.sin(s.toneAngle) * s.toneConfidence * 0.3,
  ]);
  const floors = [0.06, 0.06, 0.06, 0.12, 0.1, 0.12, 0.12];
  const means = new Array(7).fill(0);
  const stds = new Array(7).fill(0);
  for (const v of vectors) for (let d = 0; d < 7; d += 1) means[d] += v[d] / Math.max(1, vectors.length);
  for (const v of vectors) for (let d = 0; d < 7; d += 1) stds[d] += Math.pow(v[d] - means[d], 2) / Math.max(1, vectors.length);
  const spread = stds.map((v, d) => Math.max(Math.sqrt(v), floors[d]));
  const normVecs = vectors.map((v) => v.map((x, d) => (x - means[d]) / spread[d]));

  const centers: number[][] = [];
  const counts: number[] = [];
  const sections: SongSection[] = rawSections.map((sec, idx) => {
    let bestMotif = centers.length;
    let bestDist = Infinity;
    for (let c = 0; c < centers.length; c += 1) {
      let sq = 0;
      for (let d = 0; d < 7; d += 1) sq += Math.pow(normVecs[idx][d] - centers[c][d], 2);
      const dist = Math.sqrt(sq / 7);
      if (dist < bestDist) {
        bestDist = dist;
        bestMotif = c;
      }
    }
    if (centers.length === 0 || bestDist >= 0.9) {
      bestMotif = centers.length;
      centers.push([...normVecs[idx]]);
      counts.push(1);
    } else {
      counts[bestMotif] += 1;
      for (let d = 0; d < 7; d += 1) {
        centers[bestMotif][d] += (normVecs[idx][d] - centers[bestMotif][d]) / counts[bestMotif];
      }
    }
    return { ...sec, motif: bestMotif };
  });

  // Global modeWeights + 5 fps modeCurves.
  const globalMix = [0, 0, 0];
  let activeCount = 0;
  let globalChange = 0;
  const globalPitch = new Float64Array(12);
  let globalPitchSum = 0;
  for (let f = 0; f < frameCount; f += 1) {
    if (!active[f]) continue;
    activeCount += 1;
    globalMix[0] += balance[0][f];
    globalMix[1] += balance[1][f];
    globalMix[2] += balance[2][f];
    globalChange += change[f];
    for (let pc = 0; pc < 12; pc += 1) {
      globalPitch[pc] += chroma[pc][f];
      globalPitchSum += chroma[pc][f];
    }
  }
  if (activeCount > 0) {
    globalMix[0] /= activeCount;
    globalMix[1] /= activeCount;
    globalMix[2] /= activeCount;
    globalChange /= activeCount;
  } else {
    globalMix[0] = globalMix[1] = globalMix[2] = 1 / 3;
  }
  let gDirX = 0;
  let gDirY = 0;
  const gpDenom = Math.max(globalPitchSum, 1e-9);
  for (let idx = 0; idx < 12; idx += 1) {
    const w = globalPitch[(7 * idx) % 12] / gpDenom;
    const angle = (idx * 2 * Math.PI) / 12;
    gDirX += w * Math.cos(angle);
    gDirY += w * Math.sin(angle);
  }
  const tonalAxis = Math.atan2(gDirY, gDirX);
  const tonalRel = Math.min(1, Math.hypot(gDirX, gDirY) * 3);
  const modesRaw = Array.from({ length: 6 }, (_, i) => {
    const band = globalMix[i % 3];
    const harmonic = 0.5 + 0.5 * Math.cos(tonalAxis - (i * Math.PI) / 3);
    return 0.12 + 0.62 * band + 0.48 * tonalRel * harmonic + 0.15 * globalChange * (i % 2);
  });
  const modePeak = Math.max(...modesRaw, 1e-6);

  const modalRefs = modalRaw.map((row) => {
    const vals: number[] = [];
    for (let f = 0; f < frameCount; f += 1) if (active[f]) vals.push(row[f]);
    return vals.length ? percentile(Float64Array.from(vals).sort(), 60) : 0;
  });

  const activePeakMax: number[] = [];
  for (let f = 0; f < frameCount; f += 1) if (active[f]) activePeakMax.push(peakMaxPerFrame[f]);
  const refPeak = activePeakMax.length ? Math.max(percentile(Float64Array.from(activePeakMax).sort(), 90), 1e-8) : 1;

  const sampleTimes: number[] = [];
  const modeBands: number[][] = [];
  const peakRows: SpectralPeak[][] = [];

  for (const f of sampleIndices) {
    sampleTimes.push(Math.round((f / frameRate) * 1000) / 1000);
    let mMax = 1e-9;
    for (let r = 0; r < 6; r += 1) if (modalRaw[r][f] > mMax) mMax = modalRaw[r][f];
    modeBands.push(
      modalRaw.map((row, r) => {
        if (!active[f]) return 0;
        const shape = Math.sqrt(row[f] / mMax);
        const delta = (row[f] - modalRefs[r]) / Math.max(modalRefs[r] * 0.55, 1e-4);
        return Math.round(Math.max(0, Math.min(1, 0.15 + shape * 0.68 + delta * 0.17)) * 1e4) / 1e4;
      }),
    );

    const spec = sampleMagRows.get(f);
    if (!active[f] || !spec) {
      peakRows.push([]);
      continue;
    }
    const maxVal = Math.max(peakMaxPerFrame[f], 1e-8);
    const local: number[] = [];
    for (let k = 1; k < HALF_BINS - 1; k += 1) {
      const hz = frequencies[k];
      if (hz < 65 || hz > 1900) continue;
      if (spec[k] > spec[k - 1] && spec[k] >= spec[k + 1] && spec[k] > maxVal * 0.09) {
        local.push(k);
      }
    }
    local.sort((a, b) => spec[b] - spec[a]);
    const row: SpectralPeak[] = [];
    for (const k of local) {
      const hz = frequencies[k];
      if (row.some((prev) => Math.abs(Math.log(hz / prev.hz)) < 0.05)) continue;
      const strength = Math.sqrt(spec[k] / maxVal) * Math.min(1, Math.sqrt(maxVal / refPeak));
      row.push({ hz: Math.round(hz * 100) / 100, energy: Math.round(Math.min(1, strength) * 1e4) / 1e4 });
      if (row.length === 8) break;
    }
    peakRows.push(row);
  }

  const { beats, downbeats } = trackBeatsAndDownbeats(onsetNorm, rmsNorm, times, duration);
  const tempoEstimates: { timeSeconds: number; bpm: number }[] = [];
  for (let i = 0; i + 1 < beats.length; i += 1) {
    const span = beats[i + 1] - beats[i];
    if (span > 0) {
      tempoEstimates.push({
        timeSeconds: Math.round(((beats[i] + beats[i + 1]) / 2) * 1e6) / 1e6,
        bpm: Math.round((60 / span) * 1000) / 1000,
      });
    }
  }

  return {
    schemaVersion: 1,
    audio: {
      fileName: file.name,
      sha256,
      durationSeconds: Math.round(duration * 1e6) / 1e6,
      analysisSampleRate: TARGET_SAMPLE_RATE,
    },
    analysis: {
      model: 'Web Audio FFT',
      checkpoint: 'browser-dp',
      beatThisVersion: 'client',
      device: 'web-audio',
      librosaVersion: 'client',
    },
    beats,
    downbeats,
    tempoEstimates,
    features: {
      times,
      rms: rmsNorm,
      brightness: brightNorm,
      onsetStrength: onsetNorm,
    },
    songProfile: {
      version: 3,
      windowSeconds: windowSec,
      modeWeights: modesRaw.map((v) => Math.round((v / modePeak) * 1e5) / 1e5),
      sections,
      modeCurves: { times: sampleTimes, bands: modeBands },
      peakCurves: { times: sampleTimes, peaks: peakRows },
      method: 'in-browser 20 fps STFT/chroma summary; 5 fps spectral peak memory; 6s motif sections',
    },
  };
}
