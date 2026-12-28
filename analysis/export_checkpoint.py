"""Export a trainer checkpoint (.pt) to ONNX for Unity, without retraining.

Why this exists: ML-Agents 1.1.0 exports the FIRST policy it registered but checkpoints the last. If two team ids
connect (e.g. a normal match ran before a drill took over), the exported .onnx can be an untrained policy while the
.pt holds the trained one. Every player now uses team id 0, so new runs register one policy, but this script recovers
models from runs made before that fix, and it lets you check that an export holds trained weights.

Usage (project root):
    .venv\\Scripts\\python.exe analysis\\export_checkpoint.py results\\<run-id>\\Football\\checkpoint.pt out.onnx
Options: --hidden 128 --layers 2 --obs 31 --actions 4 (must match the run's network_settings and the agent).
"""

from __future__ import annotations

import argparse
import os

import torch
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an ML-Agents checkpoint to ONNX.")
    parser.add_argument("checkpoint")
    parser.add_argument("output", help="output .onnx path")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--obs", type=int, default=31)
    parser.add_argument("--actions", type=int, default=4)
    args = parser.parse_args()

    spec = BehaviorSpec(
        [ObservationSpec((args.obs,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "VectorSensor")],
        ActionSpec(args.actions, ()),
    )
    policy = TorchPolicy(
        seed=0,
        behavior_spec=spec,
        network_settings=NetworkSettings(normalize=False, hidden_units=args.hidden, num_layers=args.layers),
        actor_cls=SimpleActor,
        actor_kwargs={"conditional_sigma": False, "tanh_squash": False},
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["Policy"]
    missing, unexpected = policy.actor.load_state_dict(state, strict=False)
    if missing:
        raise SystemExit(f"Checkpoint is missing weights the network needs: {missing}")
    output = args.output[:-5] if args.output.endswith(".onnx") else args.output
    ModelSerializer(policy).export_policy_model(output)
    print(f"Exported {output}.onnx from {os.path.relpath(args.checkpoint)}"
          + (f" (ignored extra keys: {unexpected})" if unexpected else ""))


if __name__ == "__main__":
    main()
