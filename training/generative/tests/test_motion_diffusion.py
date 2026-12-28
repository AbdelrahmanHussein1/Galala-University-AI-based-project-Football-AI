import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from training.generative.motion_diffusion import (Denoiser, Schedule, diffusion_loss, q_sample, reverse_step,
                                                  sample_windows, time_embedding, train)

ROOT = Path(__file__).resolve().parents[3]
DIFF_CONFIG = ROOT / 'config' / 'generative' / 'diffusion.yaml'
VAE_CONFIG = ROOT / 'config' / 'generative' / 'vae.yaml'
DIM = 8 * 14 * 7


def tiny_config(**overrides):
    cfg = yaml.safe_load(DIFF_CONFIG.read_text(encoding='utf-8'))
    cfg.update(epochs=2, num_generated=4, hidden_dim=16, time_dim=8, timesteps=10, beta_end=0.5)
    cfg.update(overrides)
    return cfg


class MotionDiffusionTests(unittest.TestCase):
    def test_clipped_reverse_last_step_bounds_predicted_clean_motion(self):
        class ZeroModel(torch.nn.Module):
            def forward(self, x, t):
                return torch.zeros_like(x)
        schedule = Schedule(10, 0.0001, 0.1)
        x = torch.full((2, 7), 1000.0)
        out = reverse_step(ZeroModel(), x, 0, schedule, torch.zeros_like(x), clip_denoised=3.0)
        self.assertTrue(torch.all(out.abs() <= 3.0001))

    def test_split_and_data_settings_match_vae(self):
        diff = yaml.safe_load(DIFF_CONFIG.read_text(encoding='utf-8'))
        vae = yaml.safe_load(VAE_CONFIG.read_text(encoding='utf-8'))
        for key in ('split', 'motion_dir', 'frame_rate', 'segments', 'window', 'stride', 'std_floor', 'balanced_sampling'):
            self.assertEqual(diff[key], vae[key], key)

    def test_schedule_is_finite_and_rejects_invalid_values(self):
        cfg = yaml.safe_load(DIFF_CONFIG.read_text(encoding='utf-8'))
        s = Schedule(cfg['timesteps'], cfg['beta_start'], cfg['beta_end'])
        for name in ('betas', 'alphas', 'alpha_bar', 'posterior_variance'):
            self.assertTrue(np.isfinite(getattr(s, name)).all(), name)
        np.testing.assert_allclose(s.alpha_bar, np.cumprod(s.alphas))
        self.assertTrue(np.all(np.diff(s.alpha_bar) < 0))
        for bad in ((1, 1e-4, 0.1), (10, 0.0, 0.1), (10, 1e-4, 1.0), (10, 0.2, 0.1), (10, float('nan'), 0.1)):
            with self.assertRaises(ValueError):
                Schedule(*bad)

    def test_forward_endpoints(self):
        cfg = yaml.safe_load(DIFF_CONFIG.read_text(encoding='utf-8'))
        s = Schedule(cfg['timesteps'], cfg['beta_start'], cfg['beta_end'])
        torch.manual_seed(0)
        x0, noise = torch.randn(64, DIM), torch.randn(64, DIM)
        first = q_sample(x0, torch.zeros(64, dtype=torch.long), noise, s)
        last = q_sample(x0, torch.full((64,), s.T - 1, dtype=torch.long), noise, s)
        # t = 0 stays near the data; t = T-1 is almost pure noise (alpha_bar_T ~ 0).
        self.assertLess(float((first - x0).abs().max()), 0.05 * float(noise.abs().max()) + 1e-3)
        self.assertLess(s.alpha_bar[-1], 0.02)
        self.assertLess(float((last - noise).abs().mean()), 0.2)
        # Marginal std of x_T for unit-variance data is ~1.
        self.assertAlmostEqual(float(last.std()), 1.0, delta=0.05)

    def test_reverse_mean_equals_posterior_mean_for_exact_noise(self):
        """With eps_theta = true eps, the DDPM mean equals the closed-form q(x_{t-1} | x_t, x_0) mean."""
        s = Schedule(20, 1e-3, 0.2)
        torch.manual_seed(1)
        x0 = torch.randn(7, 12)
        noise = torch.randn(7, 12)

        class Oracle(torch.nn.Module):
            def forward(self, x, t):
                return self.noise

        model = Oracle()
        model.noise = noise
        for t in (1, 5, 19):
            x_t = q_sample(x0, torch.full((7,), t, dtype=torch.long), noise, s)
            got = reverse_step(model, x_t, t, s, torch.zeros_like(x_t))
            ab, abp, b, a = s.alpha_bar[t], s.alpha_bar_prev[t], s.betas[t], s.alphas[t]
            want = (math.sqrt(abp) * b / (1 - ab)) * x0 + (math.sqrt(a) * (1 - abp) / (1 - ab)) * x_t
            torch.testing.assert_close(got, want.float(), atol=1e-4, rtol=1e-4)
        # last step adds no noise whatever the noise argument is
        x1 = q_sample(x0, torch.zeros(7, dtype=torch.long), noise, s)
        np.testing.assert_array_equal(reverse_step(model, x1, 0, s, torch.randn(7, 12)).numpy(),
                                      reverse_step(model, x1, 0, s, torch.zeros(7, 12)).numpy())

    def test_time_embedding_shape_and_odd_dim_rejected(self):
        e = time_embedding(torch.arange(5), 8)
        self.assertEqual(e.shape, (5, 8))
        self.assertTrue(torch.isfinite(e).all())
        with self.assertRaises(ValueError):
            time_embedding(torch.arange(5), 7)

    def test_shapes_and_gradients(self):
        torch.manual_seed(3)
        s = Schedule(10, 1e-3, 0.3)
        model = Denoiser(DIM, 16, 8)
        x0 = torch.randn(5, DIM)
        eps = model(x0, torch.arange(5))
        self.assertEqual(eps.shape, (5, DIM))
        loss = diffusion_loss(model, x0, s, torch.Generator().manual_seed(1))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(any(float(p.grad.abs().sum()) > 0 for p in model.parameters()))

    def test_sampling_is_deterministic_with_unit_quaternions(self):
        torch.manual_seed(5)
        s = Schedule(10, 1e-3, 0.3)
        model = Denoiser(DIM, 16, 8)
        mean, std = np.zeros((1, DIM), np.float32), np.ones((1, DIM), np.float32)
        a = sample_windows(model, s, mean, std, 8, 14, count=6, seed=9)
        b = sample_windows(model, s, mean, std, 8, 14, count=6, seed=9)
        self.assertEqual(a.shape, (6, 8, 14, 7))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(np.linalg.norm(a[..., 3:], axis=-1), 1, atol=1e-5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, sample_windows(model, s, mean, std, 8, 14, count=6, seed=10)))
        with self.assertRaises(ValueError):
            sample_windows(model, s, mean, std, 8, 14, count=0)

    def test_rejects_duplicate_motion_sources_with_different_names(self):
        cfg = tiny_config()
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
            self.assertFalse((folder / 'run').exists())

    def test_rejects_clip_in_multiple_splits(self):
        cfg = tiny_config(split={'train': ['Idle'], 'validation': ['idle'], 'test': ['Shot']})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            with self.assertRaises(ValueError):
                train(path, Path(temp) / 'run', seed=1)

    def test_tiny_end_to_end_run_saves_outputs_and_never_overwrites(self):
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'diffusion.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            report = train(path, tmp / 'run', seed=1)
            for name in ('motion_diffusion.pt', 'config.yaml', 'stats.json', 'generated_windows.npz', 'metrics.json'):
                self.assertTrue((tmp / 'run' / name).exists(), name)
            generated = np.load(tmp / 'run' / 'generated_windows.npz')['generated']
            self.assertEqual(generated.shape, (4, 8, 14, 7))
            self.assertTrue(np.isfinite(generated).all())
            np.testing.assert_allclose(np.linalg.norm(generated[..., 3:], axis=-1), 1, atol=1e-5)
            saved = json.loads((tmp / 'run' / 'metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['split'], cfg['split'])
            self.assertEqual(len(saved['history']), 2)
            self.assertIn('limitations', saved)
            self.assertTrue(report['generated_finite'])
            self.assertTrue(math.isfinite(report['test_loss']))
            stats = json.loads((tmp / 'run' / 'stats.json').read_text(encoding='utf-8'))
            self.assertEqual(len(stats['mean']), DIM)
            self.assertGreaterEqual(min(stats['std']), cfg['std_floor'] - 1e-9)
            marker = (tmp / 'run' / 'metrics.json').read_bytes()
            with self.assertRaises(FileExistsError):
                train(path, tmp / 'run', seed=2)
            self.assertEqual(marker, (tmp / 'run' / 'metrics.json').read_bytes())

    def test_same_seed_reproduces_generated_windows(self):
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'diffusion.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            train(path, tmp / 'a', seed=4)
            train(path, tmp / 'b', seed=4)
            a = np.load(tmp / 'a' / 'generated_windows.npz')['generated']
            b = np.load(tmp / 'b' / 'generated_windows.npz')['generated']
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
