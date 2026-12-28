"""Compare generated motion windows with training references; diagnostics, not a realism certification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from training.generative.motion_vae import load_motion, make_windows, split_clips

# HumanoidBuilder.Layout order: hips/spine/chest/head, left leg/arm, right leg/arm.
EDGES = ((1, 0), (2, 1), (3, 2), (4, 0), (5, 4), (6, 5), (7, 2), (8, 7),
         (9, 0), (10, 9), (11, 10), (12, 2), (13, 12))


def compare(samples, reference):
    samples = np.asarray(samples, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if samples.ndim != 4 or reference.ndim != 4 or samples.shape[1:] != reference.shape[1:] or samples.shape[2:] != (14, 7):
        raise ValueError('expected matching [batch,frames,14,7] windows')
    if len(samples) < 2 or len(reference) < 2 or not np.isfinite(samples).all() or not np.isfinite(reference).all():
        raise ValueError('at least two finite windows are required')
    ref_flat = reference.reshape(len(reference), -1)
    mean = ref_flat.mean(axis=0)
    scale = np.maximum(ref_flat.std(axis=0), 0.05)
    a = (samples.reshape(len(samples), -1) - mean) / scale
    b = (ref_flat - mean) / scale
    distances = np.sqrt(np.mean((a[:, None, :] - b[None, :, :]) ** 2, axis=-1))
    pair_dist = np.sqrt(np.mean((a[:, None, :] - a[None, :, :]) ** 2, axis=-1))
    tri = np.triu_indices(len(samples), 1)
    def lengths(data):
        pos = data[..., :3]
        return np.stack([np.linalg.norm(pos[:, :, child] - pos[:, :, parent], axis=-1) for child, parent in EDGES], axis=-1)
    reference_bones = np.median(lengths(reference), axis=(0, 1))
    bone_deviation = np.abs(lengths(samples) - reference_bones)
    feet = samples[:, :, [6, 11], :3]
    below = feet[..., 1] < 0
    low = (feet[:, :-1, :, 1] < 0.15) & (feet[:, 1:, :, 1] < 0.15)
    horizontal = np.sqrt((feet[:, 1:, :, 0] - feet[:, :-1, :, 0]) ** 2 + (feet[:, 1:, :, 2] - feet[:, :-1, :, 2]) ** 2)
    return {'num_samples': len(samples), 'nearest_train_rms_mean': float(distances.min(axis=1).mean()),
            'nearest_train_rms_min': float(distances.min()), 'pairwise_rms_mean': float(pair_dist[tri].mean()),
            'bone_length_deviation_m': float(bone_deviation.mean()), 'feet_below_ground_fraction': float(below.mean()),
            'low_foot_frame_pairs': int(low.sum()),
            'low_foot_horizontal_motion_m_per_frame': float(horizontal[low].mean()) if low.any() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='config/generative/vae.yaml')
    p.add_argument('--samples', nargs='+', required=True, help='generated_windows.npz files')
    p.add_argument('--count', type=int, default=16)
    p.add_argument('--out', required=True, help='new JSON path; will not overwrite')
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8-sig'))
    split = split_clips(cfg['split'])
    def windows(names):
        return np.concatenate([make_windows(load_motion(Path(cfg['motion_dir']) / (n + '.asset')), cfg['window'], cfg['stride']) for n in names])
    train, heldout = windows(split['train']), windows(split['test'])
    rows = {'reference_test_windows': compare(heldout[:args.count], train)}
    for path in args.samples:
        with np.load(path, allow_pickle=False) as z:
            key = 'windows' if 'windows' in z else 'generated'
            vals = z[key]
        if len(vals) < args.count:
            raise ValueError(f'{path}: fewer than {args.count} samples')
        rows[path] = compare(vals[:args.count], train)
    report = {'sample_count': args.count, 'metrics': rows,
              'limitations': 'Diagnostic only. Training-reference distances, skeleton-proxy lengths, and low-foot motion are not physical realism, real contact, perceptual quality or memorization proofs. Test windows overlap within clips.'}
    with Path(args.out).open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
