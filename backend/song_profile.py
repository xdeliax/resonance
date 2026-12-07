"""Track-level visual score. This describes audio structure, not mood or lyrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22_050
HOP = round(SAMPLE_RATE / 20)


def _mean(values: np.ndarray, first: int, last: int) -> float:
    return float(np.mean(values[first:last])) if last > first else 0.0


def analyze_song_profile_file(path: Path) -> dict:
    import librosa

    audio, sample_rate = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    if not audio.size:
        raise ValueError("No decodable audio for the song profile.")
    magnitude = np.abs(librosa.stft(audio, n_fft=2048, hop_length=HOP))
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    band_limits = ((30, 180), (180, 1600), (1600, 8500))
    bands = np.stack([np.sum(magnitude[(frequencies >= low) & (frequencies < high)], axis=0)
                      for low, high in band_limits])
    total = np.maximum(np.sum(bands, axis=0), 1e-9)
    balance = bands / total
    loudness = np.sqrt(np.mean(magnitude * magnitude, axis=0))
    log_spec = np.log1p(magnitude)
    change = np.maximum(0, np.diff(log_spec, axis=1, prepend=log_spec[:, :1])).mean(axis=0)
    change_scale = max(float(np.percentile(change, 95)), 1e-9)
    change = np.clip(change / change_scale, 0, 1)
    chroma = librosa.feature.chroma_stft(S=magnitude * magnitude, sr=sample_rate, n_fft=2048)
    frames = min(balance.shape[1], chroma.shape[1], len(loudness), len(change))
    balance, chroma, loudness, change = balance[:, :frames], chroma[:, :frames], loudness[:frames], change[:frames]
    active = loudness > max(float(np.percentile(loudness, 95)) * 0.008, 1e-8)
    active_values = loudness[active]
    level_scale = max(float(np.percentile(active_values, 90)), 1e-9) if active_values.size else 1
    level = np.clip(loudness / level_scale, 0, 1)
    level[~active] = 0
    duration = len(audio) / sample_rate
    frame_rate = sample_rate / HOP

    def section(start: float, end: float) -> dict:
        first = min(frames, int(start * frame_rate))
        last = min(frames, max(first + 1, int(end * frame_rate)))
        mix = [_mean(balance[index], first, last) for index in range(3)]
        pitch = np.mean(chroma[:, first:last], axis=1) if last > first else np.zeros(12)
        pitch = pitch / max(float(np.sum(pitch)), 1e-9)
        # The fifths ordering makes nearby angles harmonically related; low
        # concentration means the tonal estimate should have little influence.
        fifths = pitch[np.array([(7 * index) % 12 for index in range(12)])]
        direction = np.sum(fifths * np.exp(1j * np.arange(12) * 2 * np.pi / 12))
        return {
            "start": round(start, 3), "end": round(end, 3),
            "bands": [round(value, 5) for value in mix],
            "energy": round(_mean(level, first, last), 5),
            "change": round(_mean(change, first, last), 5),
            "toneAngle": round(float(np.angle(direction)), 5),
            "toneConfidence": round(min(1.0, float(np.abs(direction)) * 3), 5),
        }

    # Fixed windows are only a summary interval, not an assumed meter.
    window = 6.0
    sections = [section(start, min(duration, start + window)) for start in np.arange(0, duration, window)]
    if not sections:
        sections = [section(0, duration)]
    vectors = np.asarray([[*item["bands"], item["energy"], item["change"],
                           math.cos(item["toneAngle"]) * item["toneConfidence"] * 0.3,
                           math.sin(item["toneAngle"]) * item["toneConfidence"] * 0.3]
                          for item in sections], dtype=float)
    spread = np.maximum(np.std(vectors, axis=0), [0.06, 0.06, 0.06, 0.12, 0.1, 0.12, 0.12])
    normalized = (vectors - np.mean(vectors, axis=0)) / spread
    centers: list[np.ndarray] = []
    counts: list[int] = []
    for index, item in enumerate(sections):
        distances = [float(np.sqrt(np.mean((normalized[index] - center) ** 2))) for center in centers]
        motif = int(np.argmin(distances)) if distances and min(distances) < 0.9 else len(centers)
        if motif == len(centers):
            centers.append(normalized[index].copy())
            counts.append(1)
        else:
            counts[motif] += 1
            centers[motif] += (normalized[index] - centers[motif]) / counts[motif]
        item["motif"] = motif

    global_mix = np.mean(balance[:, active], axis=1) if np.any(active) else np.array([1/3] * 3)
    global_change = float(np.mean(change[active])) if np.any(active) else 0.0
    global_pitch = np.mean(chroma[:, active], axis=1) if np.any(active) else np.zeros(12)
    global_pitch /= max(float(np.sum(global_pitch)), 1e-9)
    global_fifths = global_pitch[np.array([(7 * index) % 12 for index in range(12)])]
    tonal_vector = np.sum(global_fifths * np.exp(1j * np.arange(12) * 2 * np.pi / 12))
    tonal_axis = float(np.angle(tonal_vector))
    tonal_reliability = min(1.0, float(np.abs(tonal_vector)) * 3)
    modes = []
    for index in range(6):
        band = float(global_mix[index % 3])
        harmonic = 0.5 + 0.5 * math.cos(tonal_axis - index * math.pi / 3)
        modes.append(0.12 + 0.62 * band + 0.48 * tonal_reliability * harmonic
                     + 0.15 * global_change * (index % 2))
    peak = max(modes) or 1
    # Keep a compact, time-indexed spectral score. These six broad frequency
    # regions are a musical control signal, not calibrated plate resonances.
    modal_ranges = ((65, 115), (115, 200), (200, 350), (350, 610), (610, 1070), (1070, 1900))
    modal_raw = np.stack([np.mean(magnitude[(frequencies >= low) & (frequencies < high), :frames], axis=0)
                          for low, high in modal_ranges])
    modal_peak = np.maximum(np.max(modal_raw, axis=0), 1e-9)
    modal_shape = np.sqrt(modal_raw / modal_peak)
    modal_reference = np.percentile(modal_raw[:, active], 60, axis=1) if np.any(active) else np.zeros(6)
    modal_change = (modal_raw - modal_reference[:, None]) / np.maximum(modal_reference[:, None] * 0.55, 1e-4)
    modal_level = np.clip(0.15 + modal_shape * 0.68 + modal_change * 0.17, 0, 1)
    modal_level[:, ~active] = 0
    samples = np.arange(0, frames, 4, dtype=int)
    samples = samples[samples / frame_rate <= duration]
    peak_bins = np.flatnonzero((frequencies >= 65) & (frequencies <= 1900))
    peak_maxima = np.max(magnitude[peak_bins, :frames], axis=0)
    reference_peak = max(float(np.percentile(peak_maxima[active], 90)), 1e-8) if np.any(active) else 1
    peak_rows = []
    for frame in samples:
        if not active[frame]:
            peak_rows.append([])
            continue
        spectrum = magnitude[:, frame]
        maximum = max(float(peak_maxima[frame]), 1e-8)
        local = [int(index) for index in peak_bins if
                 spectrum[index] > spectrum[index - 1] and spectrum[index] >= spectrum[index + 1]
                 and spectrum[index] > maximum * 0.09]
        local.sort(key=lambda index: spectrum[index], reverse=True)
        row = []
        for index in local:
            hz = float(frequencies[index])
            if any(abs(math.log(hz / earlier["hz"])) < 0.05 for earlier in row):
                continue
            strength = math.sqrt(float(spectrum[index]) / maximum)
            strength *= min(1.0, math.sqrt(maximum / reference_peak))
            row.append({"hz": round(hz, 2), "energy": round(min(1.0, strength), 4)})
            if len(row) == 8:
                break
        peak_rows.append(row)
    return {
        "version": 3, "windowSeconds": window,
        "modeWeights": [round(value / peak, 5) for value in modes],
        "sections": sections,
        "modeCurves": {
            "times": [round(float(index / frame_rate), 3) for index in samples],
            "bands": [[round(float(modal_level[band, index]), 4) for band in range(6)] for index in samples],
        },
        "peakCurves": {"times": [round(float(index / frame_rate), 3) for index in samples],
                       "peaks": peak_rows},
        "method": "20 fps spectral/chroma summary; five fps spectral peak memory; six-second recurring timbre sections",
    }
