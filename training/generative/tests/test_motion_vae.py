import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from training.generative.motion_vae import MotionVAE, load_motion, make_windows, sample_motion, split_clips, train, vae_loss

ROOT = Path(__file__).resolve().parents[3]
MOTIONS = ROOT / 'UnityProject' / 'Assets' / 'Characters' / 'Footballer' / 'Motions'


class MotionVAETests(unittest.TestCase):
    def test_real_baked_asset_is_finite_and_windowed(self):
        clip = load_motion(MOTIONS / 'Walk.asset')
        self.assertEqual(clip['segments'], 14)
        self.assertEqual(clip['frames'].shape[1:], (14, 7))
        self.assertTrue(np.isfinite(clip['frames']).all())
        self.assertEqual(make_windows(clip, 8, 4).shape[1:], (8, 14, 7))
        np.testing.assert_allclose(make_windows(clip, 8, 4)[:, 0, 0, [0, 2]], 0, atol=1e-6)

    def test_split_rejects_clip_leakage(self):
        with self.assertRaises(ValueError):
            split_clips({'train': ['Walk'], 'validation': ['Walk'], 'test': ['Pass']})

    def test_split_rejects_identical_content_under_different_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            asset = (MOTIONS / 'Walk.asset').read_bytes()
            for name in ('a', 'b', 'c'):
                (folder / (name + '.asset')).write_bytes(asset)
            cfg = {'motion_dir': str(folder), 'split': {'train': ['a'], 'validation': ['b'], 'test': ['c']},
                   'segments': 14, 'frame_rate': 30, 'window': 8, 'stride': 4}
            path = folder / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                train(path, folder / 'out', 1)

    def test_refuses_existing_run_before_reading_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            existing = folder / 'run'
            existing.mkdir()
            marker = existing / 'keep.txt'
            marker.write_text('do not replace', encoding='utf8')
            with self.assertRaises(FileExistsError):
                train(folder / 'does_not_exist.yaml', existing, 1)
            self.assertEqual(marker.read_text(encoding='utf8'), 'do not replace')

    def test_model_loss_backpropagates_and_shapes_match(self):
        torch.manual_seed(12)
        model = MotionVAE(input_dim=8 * 14 * 7, hidden_dim=32, latent_dim=4)
        inputs = torch.randn(3, 8 * 14 * 7)
        recon, mu, logvar = model(inputs)
        loss, reconstruction, kl = vae_loss(recon, inputs, mu, logvar, 0.01)
        self.assertEqual(recon.shape, inputs.shape)
        self.assertEqual(mu.shape, (3, 4))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(kl), 0.0)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_generated_windows_have_valid_unit_quaternions(self):
        torch.manual_seed(5)
        model = MotionVAE(input_dim=8 * 14 * 7, hidden_dim=32, latent_dim=4)
        mean = np.zeros((1, 8 * 14 * 7), dtype=np.float32)
        std = np.ones_like(mean)
        samples = sample_motion(model, mean, std, 8, 14, 4, count=5, seed=7)
        self.assertEqual(samples.shape, (5, 8, 14, 7))
        self.assertTrue(np.isfinite(samples).all())
        np.testing.assert_allclose(np.linalg.norm(samples[..., 3:], axis=-1), 1, atol=1e-5)
        np.testing.assert_array_equal(samples, sample_motion(model, mean, std, 8, 14, 4, count=5, seed=7))

if __name__ == '__main__':
    unittest.main()
