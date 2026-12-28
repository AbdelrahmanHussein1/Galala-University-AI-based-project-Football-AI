"""Offline DDPM baseline on baked Unity reference motion windows.

Forward process  q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I).
Reverse process  p(x_{t-1} | x_t) = N(mu_theta(x_t, t), beta_tilde_t I) with
                 mu_theta = (x_t - beta_t / sqrt(1 - abar_t) * eps_theta) / sqrt(alpha_t)
                 and beta_tilde_t = beta_t (1 - abar_{t-1}) / (1 - abar_t); no noise is added at the last step.
Training minimises E || eps - eps_theta(x_t, t) ||^2 on normalised windows.

This is an educational baseline on a tiny clip-disjoint dataset. It makes no claim of physical
realism and is not integrated with Unity. Train/validation/test partitions use disjoint source files.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

from training.generative.motion_vae import load_motion, make_windows, split_clips
from training.generative.balancing import clip_weights, weighted_stats

ROOT = Path(__file__).resolve().parents[2]


class Schedule:
    """Finite, validated linear-beta DDPM schedule (float64 arrays; index t = 0 .. T-1)."""

    def __init__(self, timesteps, beta_start, beta_end):
        if int(timesteps) < 2:
            raise ValueError('timesteps must be at least 2')
        betas = np.linspace(float(beta_start), float(beta_end), int(timesteps), dtype=np.float64)
        if not np.isfinite(betas).all() or betas.min() <= 0 or betas.max() >= 1:
            raise ValueError('betas must be finite and strictly inside (0, 1)')
        if np.any(np.diff(betas) < 0):
            raise ValueError('betas must be non-decreasing')
        self.T = int(timesteps)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = np.cumprod(self.alphas)
        self.alpha_bar_prev = np.concatenate([[1.0], self.alpha_bar[:-1]])
        self.posterior_variance = betas * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)
        for name in ('alphas', 'alpha_bar', 'posterior_variance'):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f'schedule {name} is not finite')

    def tensor(self, name, t, like):
        """Schedule value at integer timesteps t, shaped (B, 1) for broadcasting."""
        values = torch.as_tensor(getattr(self, name), dtype=like.dtype)
        return values[t].reshape(-1, 1)


def q_sample(x0, t, noise, schedule):
    """Forward diffusion in closed form: x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps."""
    ab = schedule.tensor('alpha_bar', t, x0)
    return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise


def time_embedding(t, dim):
    """Sinusoidal embedding of integer timesteps; dim must be even."""
    if dim % 2:
        raise ValueError('time_dim must be even')
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angles = t.float().reshape(-1, 1) * freqs.reshape(1, -1)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class Denoiser(nn.Module):
    """Predicts the noise eps added to a flattened normalised motion window."""

    def __init__(self, input_dim, hidden_dim=256, time_dim=32):
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(nn.Linear(input_dim + time_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, input_dim))

    def forward(self, x, t):
        return self.net(torch.cat([x, time_embedding(t, self.time_dim)], dim=1))


def diffusion_loss(model, x0, schedule, generator):
    """Epsilon-prediction MSE with timesteps and noise drawn from an explicit generator."""
    t = torch.randint(0, schedule.T, (x0.shape[0],), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    return (model(q_sample(x0, t, noise, schedule), t) - noise).pow(2).mean()


def reverse_step(model, x, t, schedule, noise, clip_denoised=None):
    """One ancestral step x_t -> x_{t-1}. ``t`` is a python int; ``noise`` is N(0, I) (ignored at t = 0)."""
    tt = torch.full((x.shape[0],), t, dtype=torch.long)
    eps = model(x, tt)
    alpha = float(schedule.alphas[t])
    mean = (x - float(schedule.betas[t]) / math.sqrt(1.0 - float(schedule.alpha_bar[t])) * eps) / math.sqrt(alpha)
    if clip_denoised is not None:
        if not math.isfinite(clip_denoised) or clip_denoised <= 0:
            raise ValueError('clip_denoised must be finite and positive')
        ab, prev, beta = float(schedule.alpha_bar[t]), float(schedule.alpha_bar_prev[t]), float(schedule.betas[t])
        clean = ((x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab)).clamp(-clip_denoised, clip_denoised)
        mean = (beta * math.sqrt(prev) / (1.0 - ab) * clean
                + (1.0 - prev) * math.sqrt(alpha) / (1.0 - ab) * x)
    if t == 0:
        return mean
    return mean + math.sqrt(float(schedule.posterior_variance[t])) * noise


def sample_windows(model, schedule, mean, std, window, segments, count=16, seed=1, clip_denoised=None):
    """Seeded ancestral sampling from x_T ~ N(0, I); returns (count, window, segments, 7) with unit quaternions."""
    if count < 1:
        raise ValueError('sample count must be positive')
    generator = torch.Generator().manual_seed(seed)
    dim = window * segments * 7
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x = torch.randn(count, dim, generator=generator)
        for t in range(schedule.T - 1, -1, -1):
            x = reverse_step(model, x, t, schedule, torch.randn(count, dim, generator=generator), clip_denoised)
    model.train(was_training)
    result = (x.cpu().numpy() * std + mean).reshape(count, window, segments, 7).astype(np.float32)
    q = result[..., 3:]
    lengths = np.linalg.norm(q, axis=-1, keepdims=True)
    bad = lengths[..., 0] < 1e-8
    q /= np.maximum(lengths, 1e-8)
    q[bad] = np.array([0, 0, 0, 1], dtype=np.float32)
    return result


def _motion_dir(cfg):
    path = Path(cfg['motion_dir'])
    return path if path.is_absolute() or path.exists() else ROOT / path


def train(config_path, out_dir, seed):
    config_path, out_dir = Path(config_path), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f'{out_dir} exists; runs are never overwritten')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    split = split_clips(cfg['split'])
    schedule = Schedule(cfg['timesteps'], cfg['beta_start'], cfg['beta_end'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data, metadata, seen_hashes, seen_sources, train_counts = {}, {}, set(), set(), []
    for name, clips in split.items():
        arrays = []
        for clip_name in clips:
            clip = load_motion(_motion_dir(cfg) / (clip_name + '.asset'))
            source = clip['source'].casefold()
            if clip['sha256'] in seen_hashes or source in seen_sources:
                raise ValueError(f'duplicate motion source or content: {clip_name}')
            seen_hashes.add(clip['sha256'])
            seen_sources.add(source)
            if clip['segments'] != cfg['segments']:
                raise ValueError(f'{clip_name}: incompatible skeleton segment count')
            if abs(clip['rate'] - cfg['frame_rate']) > 1e-6:
                raise ValueError(f'{clip_name}: incompatible frame rate')
            arrays.append(make_windows(clip, cfg['window'], cfg['stride']))
            if name == 'train':
                train_counts.append(len(arrays[-1]))
            metadata[clip_name] = {k: clip[k] for k in ('source', 'rate', 'segments', 'sha256')}
        data[name] = np.concatenate(arrays).reshape(-1, cfg['window'] * cfg['segments'] * 7)
    train_x = data['train']
    balanced = bool(cfg.get('balanced_sampling', False))
    weights = clip_weights(train_counts) if balanced else np.full(len(train_x), 1.0 / len(train_x))
    mean, std = weighted_stats(train_x, weights, cfg['std_floor'])
    normalized = {key: torch.from_numpy(((val - mean) / std).astype(np.float32)) for key, val in data.items()}
    model = Denoiser(train_x.shape[1], cfg['hidden_dim'], cfg['time_dim'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    loader_gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator().manual_seed(seed + 1)
    if balanced:
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(train_x), replacement=True, generator=loader_gen)
        loader = torch.utils.data.DataLoader(normalized['train'], batch_size=cfg['batch_size'], sampler=sampler)
    else:
        loader = torch.utils.data.DataLoader(normalized['train'], batch_size=cfg['batch_size'], shuffle=True, generator=loader_gen)

    def evaluate(x):
        # Fixed generator: the same timesteps and noise every call, so losses are comparable across epochs.
        model.eval()
        with torch.no_grad():
            return float(diffusion_loss(model, x, schedule, torch.Generator().manual_seed(seed + 2)))

    best, best_epoch, best_state, history = float('inf'), None, None, []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = diffusion_loss(model, batch, schedule, noise_gen)
            if not torch.isfinite(loss):
                raise ValueError('training produced non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val = evaluate(normalized['validation'])
        history.append({'epoch': epoch, 'validation_loss': val})
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_loss = evaluate(normalized['test'])
    samples = sample_windows(model, schedule, mean, std, cfg['window'], cfg['segments'],
                             count=cfg['num_generated'], seed=seed, clip_denoised=cfg.get('clip_denoised'))
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save({'model_state': best_state, 'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std),
                'config': cfg, 'seed': seed}, out_dir / 'motion_diffusion.pt')
    (out_dir / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (out_dir / 'stats.json').write_text(json.dumps({'mean': mean.reshape(-1).tolist(), 'std': std.reshape(-1).tolist(),
                                                    'std_floor': cfg['std_floor']}), encoding='utf-8')
    np.savez_compressed(out_dir / 'generated_windows.npz', generated=samples)
    report = {'seed': seed, 'best_epoch': best_epoch, 'clips': metadata, 'split': split,
              'windows': {k: len(v) for k, v in data.items()},
              'train_clip_window_counts': dict(zip(split['train'], train_counts)), 'balanced_sampling': balanced,
              'schedule': {'timesteps': schedule.T, 'beta_start': cfg['beta_start'], 'beta_end': cfg['beta_end'],
                           'alpha_bar_final': float(schedule.alpha_bar[-1])},
              'validation_loss': best, 'test_loss': test_loss,
              'generated_finite': bool(np.isfinite(samples).all()),
              'limitations': 'Small clip-disjoint dataset; no physical simulation, realism or Unity-usability claim.',
              'history': history}
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/generative/diffusion.yaml')
    parser.add_argument('--out', required=True, help='New output directory; never overwrites a run')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.out, args.seed), indent=2))


if __name__ == '__main__':
    main()
