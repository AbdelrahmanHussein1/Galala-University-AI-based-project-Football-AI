"""Train an offline motion VAE on baked Unity reference clips.

This educational experiment does not drive a Unity character or establish realism.
Train/validation/test partitions must contain disjoint source files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml
from training.generative.balancing import clip_weights, weighted_stats


class MotionVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))

    def forward(self, x, sample=True):
        h = self.encoder(x)
        mu, logvar = self.mean(h), self.logvar(h).clamp(-20, 20)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return self.decoder(z), mu, logvar


def vae_loss(reconstruction, target, mu, logvar, beta):
    reconstruction_loss = (reconstruction - target).pow(2).mean()
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
    return reconstruction_loss + beta * kl, reconstruction_loss, kl


def load_motion(path):
    path = Path(path)
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    # Unity's tagged document header is not standard safe YAML; parse only its mapping.
    try:
        document = yaml.safe_load('\n'.join(lines[3:]))['MonoBehaviour']
        n = int(document['segmentCount'])
        if n <= 0:
            raise ValueError('segment count must be positive')
        pos, rot = document['positions'], document['rotations']
        if len(pos) != len(rot) or len(pos) % n or len(pos) < 2 * n:
            raise ValueError('position and rotation lengths must match complete frames')
        positions = np.array([[p[k] for k in ('x', 'y', 'z')] for p in pos], dtype=np.float32).reshape(-1, n, 3)
        rotations = np.array([[q[k] for k in ('x', 'y', 'z', 'w')] for q in rot], dtype=np.float32).reshape(-1, n, 4)
        norms = np.linalg.norm(rotations, axis=-1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError('zero quaternion')
        rotations /= norms
        # Equivalent q and -q must not create artificial jumps between frames.
        for frame in range(1, len(rotations)):
            flip = (rotations[frame] * rotations[frame - 1]).sum(axis=-1) < 0
            rotations[frame, flip] *= -1
        frames = np.concatenate([positions, rotations], axis=-1)
        if not np.isfinite(frames).all():
            raise ValueError('non-finite motion')
        return {'name': path.stem, 'source': str(document['sourceFile']), 'rate': float(document['frameRate']),
                'segments': n, 'frames': frames, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValueError(f'invalid Unity motion asset {path}: {exc}') from exc


def make_windows(clip, window, stride):
    frames = clip['frames']
    if window < 2 or stride < 1 or len(frames) < window:
        raise ValueError(f"invalid window/stride for {clip['name']}")
    windows = []
    for start in range(0, len(frames) - window + 1, stride):
        w = frames[start:start + window].copy()
        # Remove only global horizontal translation; keep relative motion and height.
        w[:, :, 0] -= w[0, 0, 0]
        w[:, :, 2] -= w[0, 0, 2]
        windows.append(w)
    return np.stack(windows)


def split_clips(split):
    if set(split) != {'train', 'validation', 'test'} or any(not split[k] for k in split):
        raise ValueError('train, validation, and test need at least one clip each')
    all_names = [str(name).casefold() for names in split.values() for name in names]
    if len(set(all_names)) != len(all_names):
        raise ValueError('source clips must not occur in multiple splits')
    return split


def sample_motion(model, mean, std, window, segments, latent_dim, count=16, seed=1):
    """Decode a seeded sample from the unit normal; project quaternion outputs to unit length."""
    if count < 1:
        raise ValueError('sample count must be positive')
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        latent = torch.randn(count, latent_dim, generator=generator)
        decoded = model.decoder(latent).cpu().numpy() * std + mean
    result = decoded.reshape(count, window, segments, 7)
    q = result[..., 3:]
    lengths = np.linalg.norm(q, axis=-1, keepdims=True)
    bad = lengths[..., 0] < 1e-8
    q /= np.maximum(lengths, 1e-8)
    q[bad] = np.array([0, 0, 0, 1], dtype=np.float32)
    return result


def train(config_path, out_dir, seed):
    config_path, out_dir = Path(config_path), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f'{out_dir} exists; runs are never overwritten')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    split = split_clips(cfg['split'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data, metadata, seen_hashes, seen_sources, train_counts = {}, {}, set(), set(), []
    for name, clips in split.items():
        arrays = []
        for clip_name in clips:
            clip = load_motion(Path(cfg['motion_dir']) / (clip_name + '.asset'))
            source = clip['source'].casefold()
            if clip['sha256'] in seen_hashes or source in seen_sources:
                raise ValueError(f'duplicate motion source or content: {clip_name}')
            seen_hashes.add(clip['sha256'])
            seen_sources.add(source)
            if clip['segments'] != cfg['segments']:
                raise ValueError(f"{clip_name}: incompatible skeleton segment count")
            if abs(clip['rate'] - cfg['frame_rate']) > 1e-6:
                raise ValueError(f"{clip_name}: incompatible frame rate")
            arrays.append(make_windows(clip, cfg['window'], cfg['stride']))
            if name == 'train':
                train_counts.append(len(arrays[-1]))
            metadata[clip_name] = {k: clip[k] for k in ('source', 'rate', 'segments', 'sha256')}
        data[name] = np.concatenate(arrays).reshape(-1, cfg['window'] * cfg['segments'] * 7)
    train_x = data['train']
    balanced = bool(cfg.get('balanced_sampling', False))
    weights = clip_weights(train_counts) if balanced else np.full(len(train_x), 1.0 / len(train_x))
    mean, std = weighted_stats(train_x, weights, cfg['std_floor'])
    normalized = {key: torch.from_numpy((val - mean) / std) for key, val in data.items()}
    model = MotionVAE(train_x.shape[1], cfg['hidden_dim'], cfg['latent_dim'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    generator = torch.Generator().manual_seed(seed)
    if balanced:
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(train_x), replacement=True, generator=generator)
        loader = torch.utils.data.DataLoader(normalized['train'], batch_size=cfg['batch_size'], sampler=sampler)
    else:
        loader = torch.utils.data.DataLoader(normalized['train'], batch_size=cfg['batch_size'], shuffle=True, generator=generator)
    best, best_epoch, best_model, history = float('inf'), None, None, []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            rec, mu, logvar = model(batch)
            loss, _, _ = vae_loss(rec, batch, mu, logvar, cfg['beta'])
            if not torch.isfinite(loss):
                raise ValueError('training produced non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            x = normalized['validation']
            rec, mu, logvar = model(x, sample=False)
            val, val_rec, val_kl = vae_loss(rec, x, mu, logvar, cfg['beta'])
        row = {'epoch': epoch, 'validation_loss': float(val), 'validation_reconstruction': float(val_rec), 'validation_kl': float(val_kl)}
        history.append(row)
        if row['validation_loss'] < best:
            best, best_epoch = row['validation_loss'], epoch
            best_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():
        x = normalized['test']
        rec, mu, logvar = model(x, sample=False)
        test_loss, _, _ = vae_loss(rec, x, mu, logvar, cfg['beta'])
        reconstructed = (rec.numpy() * std + mean).reshape(-1, cfg['window'], cfg['segments'], 7)
        target = data['test'].reshape(-1, cfg['window'], cfg['segments'], 7)
        position_error = np.linalg.norm(reconstructed[..., :3] - target[..., :3], axis=-1)
        q = reconstructed[..., 3:]
        qnorm = np.linalg.norm(q, axis=-1, keepdims=True)
        q = q / np.maximum(qnorm, 1e-8)
        dot = np.clip(np.abs((q * target[..., 3:]).sum(axis=-1)), 0, 1)
        angle = 2 * np.arccos(dot) * (180 / np.pi)
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save({'model_state': best_model, 'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std),
                'config': cfg, 'seed': seed}, out_dir / 'motion_vae.pt')
    np.savez_compressed(out_dir / 'test_reconstructions.npz', reconstructed=reconstructed, target=target)
    samples = sample_motion(model, mean, std, cfg['window'], cfg['segments'], cfg['latent_dim'], seed=seed)
    np.savez_compressed(out_dir / 'generated_windows.npz', windows=samples)
    baseline = np.broadcast_to(mean, data['test'].shape).reshape(target.shape)
    baseline_position_error = np.linalg.norm(baseline[..., :3] - target[..., :3], axis=-1).mean()
    report = {'seed': seed, 'best_epoch': best_epoch, 'clips': metadata,
              'split': split, 'windows': {k: len(v) for k, v in data.items()},
              'train_clip_window_counts': dict(zip(split['train'], train_counts)), 'balanced_sampling': balanced,
              'validation_loss': best, 'test_loss': float(test_loss),
              'test_mean_segment_position_error_m': float(position_error.mean()),
              'test_mean_pose_baseline_position_error_m': float(baseline_position_error),
              'test_mean_quaternion_angle_error_deg': float(angle.mean()),
              'test_near_zero_predicted_quaternion_count': int((qnorm < 1e-8).sum()),
              'limitations': 'Small clip-disjoint dataset; no physical simulation, quality or usability claim.',
              'history': history}
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/generative/vae.yaml')
    parser.add_argument('--out', required=True, help='New output directory; never overwrites a run')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.out, args.seed), indent=2))


if __name__ == '__main__':
    main()
