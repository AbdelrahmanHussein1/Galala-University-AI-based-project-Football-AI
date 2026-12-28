"""
The opt-in match changes (steadyActions, shotsInsideGoal, closeReceive), one arm each, in MatchEvalPlayer2
(HeadlessBuild.BuildMatchEval2). It drives evaluate_match.py's own functions without changing that file: with no flags it
plays exactly as evaluate_match.py does, only in the second player.

An arm is name=flags, the flags as MatchEvalRunner.ApplyFlags reads them: steady, shots=margin, reaim=0|1, passinstead,
close=slack/stop, smooth. "steady" also makes this program send each policy's mean action instead of a sample.

    python experiments\\continuous\\match_arms.py play --kicker results\\forever_kicker_r0022\\checkpoint.pt ^
        --walker results\\motor_steer_stand_v1\\checkpoint.pt --matches 60 --seed 8000001 ^
        --arm s_base=steady --arm s_close=steady,close=0.15/0.15
    python experiments\\continuous\\match_arms.py report s_base s_close          (arm_<name>_eval.json; a+b pools two)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_match as em  # noqa: E402

PLAYER2 = em.ROOT / "UnityProject" / "Builds" / "MatchEvalPlayer2" / "MatchEvalPlayer2.exe"
REPORTS = em.ROOT / "experiments" / "humanoid_match"


class MeanPolicy(em.Policy):
    """The policy's mean action (steadyActions), squashed as the game squashes it."""

    def act(self, obs, noise):
        with em.torch.no_grad():
            return em.to_game(self.actor.action_mean(em.torch.as_tensor(obs)).numpy()).astype(np.float32)


class RedPolicies:
    """
    The player, with the red team's decisions answered by its own checkpoints (the flag "split": red asks as "...?team=1").
    evaluate_match.py works out an action for every team with the white checkpoints; red's are replaced on the way out.
    """

    def __init__(self, env, policies: dict, seed: int, asked: dict):
        self.env, self.policies, self.asked, self.seen = env, policies, asked, {}
        self.noise = {name: em.torch.Generator().manual_seed(seed * 7 + i) for i, name in enumerate(em.BEHAVIORS)}

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_steps(self, name):
        steps = self.env.get_steps(name)
        if name.endswith("?team=1") and len(steps[0]):
            self.seen[name] = steps[0].obs[0]
        return steps

    def set_actions(self, name, action):
        if name.endswith("?team=1"):
            behavior = name.split("?")[0]
            action = em.ActionTuple(continuous=self.policies[behavior].act(self.seen[name], self.noise[behavior]))
            self.asked[behavior] = self.asked.get(behavior, 0) + 1
        self.env.set_actions(name, action)


def play(kicker, walker, label, flags, red=None, **options) -> list:
    """
    evaluate_match.evaluate with the player given -matchFlags, and mean actions when the flags say steady.
    red = (kicker, walker): the red team plays these checkpoints and white the first two; the flag "split" is added.
    """
    if red and "split" not in flags.split(","):
        flags = ",".join(f for f in (flags, "split") if f)
    names = [f.split("=")[0] for f in flags.split(",") if f]
    environment, policy, fingerprint = em.UnityEnvironment, em.Policy, em.fingerprint

    def flagged(*args, **kwargs):
        if flags:
            kwargs["additional_args"] = [*kwargs["additional_args"], "-matchFlags", flags]
        env = environment(*args, **kwargs)
        opened.append(env)
        return RedPolicies(env, theirs, kwargs["seed"], asked) if red else env

    mean, theirs, asked, opened, digest = "steady" in names, {}, {}, [], ""
    if red:
        kind = MeanPolicy if mean else policy
        theirs = {"HumanoidKick": kind(Path(red[0]).resolve()), "Humanoid": kind(Path(red[1]).resolve())}
        digest = "".join(hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in red)

    em.UnityEnvironment = flagged
    em.Policy = MeanPolicy if mean else policy
    if flags:                                              # a part played with other flags is another part
        em.fingerprint = lambda *a: hashlib.sha256((fingerprint(*a) + flags + digest).encode()).hexdigest()[:12]
    try:
        reports = em.evaluate(kicker, walker, label, player=options.pop("player", PLAYER2), **options)
        if red and opened and set(asked) != set(em.BEHAVIORS):        # no player opened: every part was there already
            raise RuntimeError(f"the red team's policies were not all asked: {asked}")
        return reports
    finally:
        em.UnityEnvironment, em.Policy, em.fingerprint = environment, policy, fingerprint


def players_now(wanted: int) -> int:
    """Two players at most while the supervisor's own evaluation runs."""
    for p in psutil.process_iter(["cmdline"]):
        line = " ".join(p.info["cmdline"] or [])
        if "evaluate_match.py" in line and "match_arms.py" not in line:
            return min(wanted, 2)
    return wanted


# ---------------------------------------------------------------------------------------- the report

def total(field):
    return lambda m: float(m[field])


GOALS = lambda m: float(m["whiteGoals"] + m["redGoals"])                                     # noqa: E731
ONE = lambda m: 1.0                                                                          # noqa: E731
# name: (numerator, denominator), both per match; the value over an arm is the ratio of the sums
MEASURES = {
    "goals/match": (GOALS, ONE),
    "shots on target (rate)": (total("shotsOnTarget"), total("shots")),
    "shots/match": (total("shots"), ONE),
    "shots on target/match": (total("shotsOnTarget"), ONE),
    "on target per (shots + carries)": (total("shotsOnTarget"), lambda m: float(m["shots"] + m["carries"])),
    "carries/match": (total("carries"), ONE),
    "pass completion": (total("passesCompleted"), total("passes")),
    "passes kept (of completed)": (total("passesKept"), total("passesFollowed")),
    "passes kept (of all passes)": (total("passesKept"), total("passes")),
    "passes/match": (total("passes"), ONE),
    "kicks/match": (total("kicks"), ONE),
    "touch rate": (total("kicksTouched"), total("kicks")),
    "kick score": (total("kickScoreSum"), total("kicksTouched")),
    "drop balls/match": (total("dropBalls"), ONE),
    "falls/player-min": (total("falls"), total("playerMinutes")),
    "own goals/match": (total("ownGoals"), ONE),
    "possession imbalance": (lambda m: abs(m["possessionWhite"] / max(1e-9, m["possessionWhite"] + m["possessionRed"]) - 0.5), ONE),
    "touches/match": (total("touches"), ONE),
    "longest untouched (mean of match max, s)": (total("longestWithoutTouch"), ONE),
    "shots re-aimed/match": (lambda m: float(m.get("shotsReaimed", 0)), ONE),
    "passes instead of shots/match": (lambda m: float(m.get("passesInsteadOfShots", 0)), ONE),
}


def load(name: str) -> list:
    """The matches of arm_<name>_eval.json (or _r1, _r2 ...); a+b+c pools several arms' reports."""
    matches = []
    for part in name.split("+"):
        files = [REPORTS / f"arm_{part}_eval.json"]
        if not files[0].exists():
            files = sorted(REPORTS.glob(f"arm_{part}_r*_eval.json"))
        if not files:
            raise SystemExit(f"no report for {part}")
        for f in files:
            matches += json.loads(f.read_text(encoding="utf-8-sig"))["perMatch"]
    return matches


def columns(matches: list, measure: str):
    top, bottom = MEASURES[measure]
    try:
        return np.array([top(m) for m in matches]), np.array([bottom(m) for m in matches])
    except KeyError:                                       # a statistic an old report does not have
        return np.zeros(len(matches)), np.zeros(len(matches))


def resample(n, d, draws, rng):
    i = rng.integers(0, len(n), (draws, len(n)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n[i].sum(1) / d[i].sum(1)


def gates(matches: list) -> str:
    """The project's gates over each block of 20 matches."""
    lines = []
    for start in range(0, len(matches), 20):
        block = matches[start:start + 20]
        value = {k: (lambda n, d: n.sum() / d.sum() if d.sum() else 0.0)(*columns(block, k)) for k in
                 ("touch rate", "kick score", "goals/match", "falls/player-min")}
        longest = max(m["longestWithoutTouch"] for m in block)
        ok = (value["touch rate"] >= 0.8, value["kick score"] >= 0.6, value["goals/match"] >= 1.0, value["falls/player-min"] <= 0.5,
              longest <= 21.0)
        lines.append(f"  block {start // 20 + 1} ({len(block)}): touch {value['touch rate']:.3f} score {value['kick score']:.3f} "
                     f"goals {value['goals/match']:.2f} falls {value['falls/player-min']:.3f} longest {longest:.1f} s -> "
                     + ("all pass" if all(ok) else "FAILS " + ", ".join(n for n, k in zip(("touch", "score", "goals", "falls", "longest"), ok) if not k)))
    return "\n".join(lines)


def report(names: list, draws: int = 20000) -> None:
    """Each arm with 95% intervals (matches resampled), and its difference from the first arm."""
    rng = np.random.default_rng(1)
    arms = {name: load(name) for name in names}
    base = names[0]
    print("matches: " + ", ".join(f"{n} {len(m)}" for n, m in arms.items()))
    for measure in MEASURES:
        print(f"\n{measure}")
        samples = {}
        for name, matches in arms.items():
            n, d = columns(matches, measure)
            if not d.sum():
                print(f"  {name:28s} -")
                continue
            samples[name] = resample(n, d, draws, rng)
            low, high = np.nanpercentile(samples[name], [2.5, 97.5])
            line = f"  {name:28s} {n.sum() / d.sum():8.3f}  [{low:.3f}, {high:.3f}]"
            if name != base and base in samples:
                bn, bd = columns(arms[base], measure)
                diff = samples[name] - samples[base]
                a, b = np.nanpercentile(diff, [2.5, 97.5])
                line += f"   vs {base}: {n.sum() / d.sum() - bn.sum() / bd.sum():+.3f} [{a:+.3f}, {b:+.3f}]" + ("  *" if a > 0 or b < 0 else "")
            print(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--kicker", required=True)
    p.add_argument("--walker", required=True)
    p.add_argument("--red-kicker", help="the red team's own kicker (with --red-walker): judged by who wins")
    p.add_argument("--red-walker", help="the red team's own walker")
    p.add_argument("--arm", action="append", required=True, help="name=flags")
    p.add_argument("--matches", type=int, default=60)
    p.add_argument("--seed", type=int, default=8_000_001)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--base-port", type=int, default=5600)
    p.add_argument("--work", required=True, help="folder for parts and logs (temporary)")
    p.add_argument("--env", default=str(PLAYER2))
    r = sub.add_parser("report")
    r.add_argument("arms", nargs="+")
    r.add_argument("--gates", help="an arm: the project's gates for each of its 20-match blocks")
    args = ap.parse_args(argv)
    if args.command == "report":
        report(args.arms)
        if args.gates:
            print(f"\ngates, {args.gates}\n" + gates(load(args.gates)))
        return 0
    if bool(args.red_kicker) != bool(args.red_walker):
        ap.error("--red-kicker and --red-walker go together (give the same file twice to change one only)")
    red = (args.red_kicker, args.red_walker) if args.red_kicker else None
    em.torch.set_num_threads(1)
    for spec in args.arm:
        name, _, flags = spec.partition("=")
        out = REPORTS / f"arm_{name}_eval.json"
        if out.exists():
            print(f"{name}: already played", flush=True)
            continue
        print(f"== {name}: {flags or '(no flags)'}", flush=True)
        play(Path(args.kicker), Path(args.walker), f"arm_{name}", flags, matches=args.matches, seed=args.seed,
             num_envs=players_now(args.num_envs), base_port=args.base_port, work=Path(args.work) / name, player=Path(args.env),
             resume=True, red=red)
    return 0


if __name__ == "__main__":
    sys.exit(main())
