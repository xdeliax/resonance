"""Regression checks for the cached spectrum consumed by Resonance Study."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from song_profile import analyze_song_profile_file


class SongProfileTests(unittest.TestCase):
    def test_changing_pitch_and_returning_motif(self):
        sample_rate = 22_050
        time = np.arange(sample_rate * 6) / sample_rate
        passages = []
        for notes in ((108, 216), (432, 648), (108, 216)):
            passages.append(sum(0.3 / (index + 1) * np.sin(2 * np.pi * hz * time)
                                for index, hz in enumerate(notes)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motifs.wav"
            sf.write(path, np.concatenate(passages), sample_rate)
            profile = analyze_song_profile_file(path)

        self.assertEqual(profile["version"], 3)
        self.assertEqual([section["motif"] for section in profile["sections"]], [0, 1, 0])
        curves = profile["peakCurves"]
        self.assertEqual(len(curves["times"]), len(curves["peaks"]))

        def row_at(second):
            index = min(range(len(curves["times"])), key=lambda i: abs(curves["times"][i] - second))
            return curves["peaks"][index]

        first, middle, return_to_first = row_at(2), row_at(8), row_at(14)
        self.assertTrue(all(isinstance(peak, dict) and set(peak) == {"hz", "energy"}
                            for row in curves["peaks"] for peak in row))
        self.assertAlmostEqual(first[0]["hz"], 108, delta=5)
        self.assertAlmostEqual(middle[0]["hz"], 432, delta=8)
        self.assertAlmostEqual(return_to_first[0]["hz"], 108, delta=5)


if __name__ == "__main__":
    unittest.main()
