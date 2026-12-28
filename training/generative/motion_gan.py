"""Train a small offline motion GAN on baked Unity reference clips.

Baseline for comparison with the motion VAE. It uses the same clip-disjoint
split and the same windowing helpers. It does not drive a Unity character, and
nothing here establishes that generated motion is realistic or usable.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

from training.generative.motion_vae import load_motion, make_windows, split_clips
from training.generative.balancing import clip_weights, weighted_stats

ROOT = Path(__file__).resolve().parents[2]


class Generator(nn.Module):
    def __init__(self, output_dim, hidden_dim=128, noise_dim=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(noise_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, output_dim))

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """Returns logits (real > 0)."""

    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LeakyReLU(0.2), nn.Linear(hidden_dim, hidden_dim),
                                 nn.LeakyReLU(0.2), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def to_windows(flat, window, segments):
    """Reshape flat vectors to (n, window, segments, 7) and renormalise quaternions to unit length."""
    w = np.asarray(flat, dtype=np.float32).reshape(-1, window, segments, 7).copy()
    q = w[..., 3:]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    # A near-zero quaternion has no direction; fall back to identity rather than dividing by ~0.
    bad = norm[..., 0] < 1e-8
    q = q / np.maximum(norm, 1e-8)
    q[bad] = np.array([0, 0, 0, 1], dtype=np.float32)
    w[..., 3:] = q
    return w


def sample_windows(generator, mean, std, window, segments, noise_dim, count, seed):
    """Deterministic given seed. Returns (count, window, segments, 7) with unit quaternions."""
    g = torch.Generator().manual_seed(int(seed))
    was_training = generator.training
    generator.eval()
    with torch.no_grad():
        z = torch.randn(count, noise_dim, generator=g)
        out = generator(z).numpy() * np.asarray(std) + np.asarray(mean)
    generator.train(was_training)
    return to_windows(out, window, segments)


def _nn_distance(a, b, exclude_self=False):
    d = torch.cdist(a, b)
    if exclude_self:
        d.fill_diagonal_(float('inf'))
    return d.min(dim=1).values


def train(config_path, out_dir, seed):
    config_path, out_dir = Path(config_path), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f'{out_dir} exists; refusing to overwrite a run')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    split = split_clips(cfg['split'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    motion_dir = Path(cfg['motion_dir'])
    if not motion_dir.is_absolute():
        motion_dir = ROOT / motion_dir
    data, metadata, seen_hashes, seen_sources, train_counts = {}, {}, set(), set(), []
    for name, clips in split.items():
        arrays = []
        for clip_name in clips:
            clip = load_motion(motion_dir / (clip_name + '.asset'))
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
    dim = data['train'].shape[1]
    balanced = bool(cfg.get('balanced_sampling', False))
    weights = clip_weights(train_counts) if balanced else np.full(len(data['train']), 1.0 / len(data['train']))
    mean, std = weighted_stats(data['train'], weights, cfg['std_floor'])
    norm = {k: torch.from_numpy(((v - mean) / std).astype(np.float32)) for k, v in data.items()}

    noise_dim = cfg['noise_dim']
    gen = Generator(dim, cfg['hidden_dim'], noise_dim)
    disc = Discriminator(dim, cfg['hidden_dim'])
    betas = (cfg['adam_beta1'], 0.999)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg['learning_rate'], betas=betas)
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg['learning_rate'], betas=betas)
    bce = nn.BCEWithLogitsLoss()
    shuffler = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator().manual_seed(seed + 1)
    train_x, bs = norm['train'], cfg['batch_size']
    real_label = 1.0 - cfg['label_smoothing']
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        gen.train()
        disc.train()
        order = (torch.multinomial(torch.as_tensor(weights, dtype=torch.double), len(train_x), replacement=True, generator=shuffler)
                 if balanced else torch.randperm(len(train_x), generator=shuffler))
        d_sum = g_sum = 0.0
        batches = 0
        for i in range(0, len(order), bs):
            real = train_x[order[i:i + bs]]
            n = len(real)
            z = torch.randn(n, noise_dim, generator=noise_gen)
            fake = gen(z)
            opt_d.zero_grad(set_to_none=True)
            d_loss = bce(disc(real), torch.full((n,), real_label)) + bce(disc(fake.detach()), torch.zeros(n))
            d_loss.backward()
            opt_d.step()
            opt_g.zero_grad(set_to_none=True)
            g_loss = bce(disc(fake), torch.ones(n))  # non-saturating generator loss
            g_loss.backward()
            opt_g.step()
            if not (torch.isfinite(d_loss) and torch.isfinite(g_loss)):
                raise ValueError('training produced non-finite loss')
            d_sum += float(d_loss)
            g_sum += float(g_loss)
            batches += 1
        history.append({'epoch': epoch, 'discriminator_loss': d_sum / batches, 'generator_loss': g_sum / batches})

    # No validation-based model selection: GAN losses are not a quality measure, so the final epoch is saved.
    gen.eval()
    disc.eval()
    count = cfg['num_generated']
    generated = sample_windows(gen, mean, std, cfg['window'], cfg['segments'], noise_dim, count, seed + 2)
    gen_norm = torch.from_numpy(((generated.reshape(count, -1) - mean) / std).astype(np.float32))
    with torch.no_grad():
        p_real = {k: float((disc(v) > 0).float().mean()) for k, v in norm.items()}
        p_fake = float((disc(gen_norm) > 0).float().mean())
    # Memorisation / diversity diagnostics in normalised space (L2 over the whole window).
    gen_to_train = _nn_distance(gen_norm, train_x)
    ref_val = _nn_distance(norm['validation'], train_x)
    ref_test = _nn_distance(norm['test'], train_x)
    diversity = torch.pdist(gen_norm).mean() if count > 1 else torch.tensor(0.0)
    real_diversity = torch.pdist(train_x).mean() if len(train_x) > 1 else torch.tensor(0.0)

    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save({'generator_state': gen.state_dict(), 'discriminator_state': disc.state_dict(),
                'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std), 'config': cfg, 'seed': seed},
               out_dir / 'motion_gan.pt')
    np.savez_compressed(out_dir / 'generated_windows.npz', generated=generated)
    report = {
        'seed': seed, 'clips': metadata, 'split': split, 'windows': {k: len(v) for k, v in data.items()},
        'train_clip_window_counts': dict(zip(split['train'], train_counts)), 'balanced_sampling': balanced,
        'epochs': cfg['epochs'], 'num_generated': count,
        'generated_finite': bool(np.isfinite(generated).all()),
        'generated_min_quaternion_norm': float(np.linalg.norm(generated[..., 3:], axis=-1).min()),
        'discriminator_fraction_called_real': {**{f'real_{k}': v for k, v in p_real.items()}, 'generated': p_fake},
        'nearest_train_window_distance_normalised': {
            'generated_mean': float(gen_to_train.mean()), 'generated_min': float(gen_to_train.min()),
            'validation_clip_reference_mean': float(ref_val.mean()), 'test_clips_reference_mean': float(ref_test.mean())},
        'mean_pairwise_distance_normalised': {'generated': float(diversity), 'train_real': float(real_diversity)},
        'limitations': ('Tiny clip-disjoint dataset (a handful of baked clips, single seed per run). Fully connected GAN on '
                        'flattened windows; no model selection, no FID-style or perceptual metric, no physical or '
                        'foot-contact check, and no Unity playback. Discriminator rates and distances are diagnostics only '
                        'and do not show realism, diversity beyond the training clips, or usability.'),
        'history': history}
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/generative/gan.yaml')
    parser.add_argument('--out', required=True, help='New output directory; never overwrites a run')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.out, args.seed), indent=2))


if __name__ == '__main__':
    main()
