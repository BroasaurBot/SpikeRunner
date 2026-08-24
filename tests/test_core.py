from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from game.spiker_runner import parse_controller_commands
from live.signal_processing import decode_spiker_bytes, gaussian_low_pass
from neural_network.data import discover_recordings, split_recordings
from neural_network.model import CLASS_LABELS, EyeGestureMLP, decision_from_scores, load_model

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_checkpoint_loads_and_returns_four_probabilities(self) -> None:
        model = load_model(REPOSITORY_ROOT / "models" / "eye_gesture_mlp.pt")
        with torch.no_grad():
            scores = model(torch.zeros(80))
        self.assertEqual(tuple(scores.shape), (4,))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(math.isclose(float(scores.sum()), 1.0, rel_tol=1e-5))

    def test_command_mapping(self) -> None:
        self.assertEqual(CLASS_LABELS, ("N", "L", "R", "B"))
        for index, command in enumerate(CLASS_LABELS):
            scores = torch.zeros(4)
            scores[index] = 1.0
            self.assertEqual(decision_from_scores(scores)[0], command)

    def test_architecture_accepts_expected_window(self) -> None:
        self.assertEqual(tuple(EyeGestureMLP()(torch.zeros(80)).shape), (4,))


class SignalTests(unittest.TestCase):
    def test_spiker_byte_decoding(self) -> None:
        decoded = decode_spiker_bytes(bytes([0, 129, 2, 130, 3]))
        np.testing.assert_array_equal(decoded, np.asarray([130.0, 259.0]))

    def test_filter_preserves_length_and_finite_values(self) -> None:
        signal = np.sin(np.linspace(0, 10, 200))
        filtered = gaussian_low_pass(signal)
        self.assertEqual(filtered.shape, signal.shape)
        self.assertTrue(np.isfinite(filtered).all())

    def test_tcp_payload_parser(self) -> None:
        self.assertEqual(parse_controller_commands(b"NLRB\n\xff"), ["N", "L", "R", "B"])


class DatasetTests(unittest.TestCase):
    def test_split_has_no_overlap(self) -> None:
        files = [Path(f"{prefix}_{index:02d}.csv") for prefix in ("noise", "L_single", "R_single", "blink_double") for index in range(10)]
        training, testing = split_recordings(files, seed=7)
        self.assertFalse(set(training) & set(testing))
        self.assertEqual(len(training) + len(testing), len(files))

    def test_missing_private_data_has_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "data/README.md"):
                discover_recordings(directory)


if __name__ == "__main__":
    unittest.main()
