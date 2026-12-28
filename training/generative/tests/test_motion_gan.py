import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from training.generative.motion_gan import Discriminator, Generator, sample_windows, train

ROOT = Path(__file__).resolve().parents[3]
GAN_CONFIG = ROOT / 'config' / 'generative' / 'gan.yaml'
VAE_CONFIG = ROOT / 'config' / 'generative' / 'vae.yaml'
DIM = 8 * 14 * 7


class MotionGANTests(unittest.TestCase):
    def test_rejects_duplicate_motion_sources_with_different_names(self):
        cfg = yaml.safe_load(GAN_CONFIG.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            asset = (ROOT / cfg['motion_dir'] / 'Walk.asset').read_bytes()
            for name in ('a', 'b', 'c'):
                (folder / (name + '.asset')).write_bytes(asset)
            cfg['motion_dir'] = str(folder)
            cfg['split'] = {'train': ['a'], 'validation': ['b'], 'test': ['c']}
            path = folder / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                train(path, folder / 'run', seed=1)

    def test_split_and_data_settings_match_vae(self):
        gan = yaml.safe_load(GAN_CONFIG.read_text(encoding='utf-8'))
        vae = yaml.safe_load(VAE_CONFIG.read_text(encoding='utf-8'))
        for key in ('split', 'motion_dir', 'frame_rate', 'segments', 'window', 'stride', 'std_floor', 'balanced_sampling'):
            self.assertEqual(gan[key], vae[key], key)

    def test_shapes_and_gradients(self):
        torch.manual_seed(3)
        g, d = Generator(DIM, 16, 4), Discriminator(DIM, 16)
        fake = g(torch.randn(5, 4))
        logits = d(fake)
        self.assertEqual(fake.shape, (5, DIM))
        self.assertEqual(logits.shape, (5,))
        logits.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters()))

    def test_sampling_is_deterministic_with_unit_quaternions(self):
        torch.manual_seed(5)
        g = Generator(DIM, 16, 4)
        mean, std = np.zeros((1, DIM), np.float32), np.ones((1, DIM), np.float32)
        a = sample_windows(g, mean, std, 8, 14, 4, count=6, seed=9)
        b = sample_windows(g, mean, std, 8, 14, 4, count=6, seed=9)
        self.assertEqual(a.shape, (6, 8, 14, 7))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(np.linalg.norm(a[..., 3:], axis=-1), 1, atol=1e-5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, sample_windows(g, mean, std, 8, 14, 4, count=6, seed=10)))

    def test_short_run_on_real_clips_saves_outputs_and_never_overwrites(self):
        cfg = yaml.safe_load(GAN_CONFIG.read_text(encoding='utf-8'))
        cfg.update(epochs=2, num_generated=8, hidden_dim=16, noise_dim=4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'gan.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            report = train(path, tmp / 'run', seed=1)
            for name in ('motion_gan.pt', 'generated_windows.npz', 'metrics.json'):
                self.assertTrue((tmp / 'run' / name).exists(), name)
            generated = np.load(tmp / 'run' / 'generated_windows.npz')['generated']
            self.assertEqual(generated.shape, (8, 8, 14, 7))
            np.testing.assert_allclose(np.linalg.norm(generated[..., 3:], axis=-1), 1, atol=1e-5)
            saved = json.loads((tmp / 'run' / 'metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['split'], cfg['split'])
            self.assertEqual(len(saved['history']), 2)
            self.assertIn('limitations', saved)
            self.assertTrue(report['generated_finite'])
            marker = (tmp / 'run' / 'metrics.json').read_bytes()
            with self.assertRaises(FileExistsError):
                train(path, tmp / 'run', seed=2)
            self.assertEqual(marker, (tmp / 'run' / 'metrics.json').read_bytes())

    def test_same_seed_reproduces_generated_windows(self):
        cfg = yaml.safe_load(GAN_CONFIG.read_text(encoding='utf-8'))
        cfg.update(epochs=2, num_generated=4, hidden_dim=16, noise_dim=4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'gan.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            train(path, tmp / 'a', seed=4)
            train(path, tmp / 'b', seed=4)
            a = np.load(tmp / 'a' / 'generated_windows.npz')['generated']
            b = np.load(tmp / 'b' / 'generated_windows.npz')['generated']
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
