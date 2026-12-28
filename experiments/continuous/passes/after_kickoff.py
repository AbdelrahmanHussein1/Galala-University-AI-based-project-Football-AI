"""
What comes after a kick-off pass? Reads recordings made by record_passes.py and follows every kick-off for 15 s (or to
the next goal): the next kick (shot, carry, pass, none), who takes it, when and from where, and the shots, shots on
target and goals of both teams. Split by completed / failed (and failed by cause, pass_diagnosis.py's). With two
recordings it also splits the difference in goals and shots on target per match into its parts.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\after_kickoff.py <base recording> [<new recording>]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import analyse_passes as ap  # noqa: E402
import pass_diagnosis as pd  # noqa: E402

WINDOW = 15.0                       # s after the kick-off pass leaves the foot


def kind_of(kick) -> str:
    """pass, carry or shot, told by the asked speed (the recording has no flag; see pass_diagnosis.is_pass)."""
    if pd.is_pass(kick):
        return "pass"
    speed = kick["asked"]
    if abs(speed - 6.7) < 0.005 or (abs(speed - 6.4) < 0.005 and kick["distance"] <= 4.01):
        return "carry"
    return "shot"


def goal_of(team):
    return np.array([0.0, ap.HALF_LENGTH if team == 0 else -ap.HALF_LENGTH])


def angle_between(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / n, -1, 1)))) if n > 1e-9 else 0.0


def moving(match, series, i, half=3):
    """Ground speed of a path (positions per sample) around sample i."""
    a, b = max(i - half, 0), min(i + half, len(match.t) - 1)
    return float(np.linalg.norm(series[b] - series[a]) / max(match.t[b] - match.t[a], 0.1))


def first_touch(match, kick, events, kicks, receiver):
    """The receiver's touch that completed the pass."""
    i, _, _ = ap.after(match, kick, events)
    team = kick["team"]
    at = match.pos[i, receiver]
    to_goal = goal_of(team) - at
    yaw = ap.direction(match.yaw[i, receiver])
    j = min(i + 1, len(match.t) - 1)
    k = min(i + 4, len(match.t) - 1)
    v = match.velocity(j, k)
    kicked = next((x for x in kicks if x["player"] == receiver and x["start"] >= i - 2 and match.t[x["start"]] - match.t[i] < WINDOW), None)
    out = np.abs(match.ball[i:min(i + 50, len(match.t))])
    return dict(speed=moving(match, match.pos[:, receiver], i), facing=angle_between(yaw, to_goal),
                ball_speed=float(np.linalg.norm(v)), ball_dir=angle_between(v, goal_of(team) - match.ball[i]),
                goal_distance=float(np.linalg.norm(to_goal)), wide=float(abs(at[0])),
                next_kick=float(match.t[kicked["start"]] - match.t[i]) if kicked else None,
                next_kind=kind_of(kicked) if kicked else "none",
                ball_out=bool((out[:, 0] > ap.HALF_WIDTH - 0.5).any() or (out[:, 1] > ap.HALF_LENGTH - 0.5).any()),
                ball_near_1s=float(np.linalg.norm(match.ball[min(i + 10, len(match.t) - 1)] - match.pos[min(i + 10, len(match.t) - 1), receiver])))


def load(folder):
    """One record per kick-off and one per match."""
    data, seen = ap.read(folder)
    ap.DECELERATION, _, _ = ap.fit_rolling(data)
    kickoffs, matches, totals = [], [], Counter()
    for number, (match, kicks) in enumerate(data):
        events = ap.dedupe(ap.touches(match), match)
        kicks = sorted(kicks, key=lambda k: k["start"])
        for k in kicks:
            k["kind"] = kind_of(k)
            k["pass_"] = k["kind"] == "pass"
            totals[k["kind"]] += 1
        for field in ("passes", "shots", "carries", "shotsOnTarget", "whiteGoals", "redGoals", "kickOffPasses", "kickOffPassesCompleted"):
            totals["game " + field] += match.stats[field]
        struck = [k for k in kicks if k["kickoff"] and k["pass_"] and k["touched"] and k["contact"] is not None]
        windows, opened = [], []
        for n, k in enumerate(struck):
            c, team = k["contact"], k["team"]
            t0 = match.t[c]
            goal = next(((t, s) for t, s in match.goals if t > t0), None)
            end = min(t0 + WINDOW, goal[0] + 0.05 if goal else np.inf, match.t[-1])
            if n + 1 < len(struck):
                end = min(end, match.t[struck[n + 1]["contact"]] - 0.05)
            windows.append((t0, end))
            info = pd.describe_pass(match, k, events)
            later = [x for x in kicks if x is not k and x["start"] > c and match.t[x["start"]] <= end]
            row = dict(match=number, team=team, cause=info.get("cause", "ball missed by the kicker"),
                       done=info["outcome"] == "completed", length=float(end - t0))
            for side, want in (("for", team), ("against", 1 - team)):
                mine = [x for x in later if x["team"] == want]
                row[f"shots_{side}"] = sum(x["kind"] == "shot" for x in mine)
                row[f"on_{side}"] = sum(x["kind"] == "shot" and x["on_target"] for x in mine)
                row[f"goal_{side}"] = int(bool(goal and goal[0] <= end and goal[1] == want))
            nxt = later[0] if later else None
            if nxt:
                mate = info["mate"]
                who = ("receiver" if nxt["player"] == mate else "passer" if nxt["player"] == k["player"] else "opponent")
                row.update(next_kind=nxt["kind"], next_who=who, next_after=float(match.t[nxt["start"]] - t0),
                           next_distance=nxt["goal_distance"], next_window=float(np.degrees(nxt["window"])),
                           next_x=float(abs(nxt["ball"][0])), next_up=float(nxt["ball"][1] * (1 if nxt["team"] == 0 else -1)),
                           next_on=bool(nxt["kind"] == "shot" and nxt["on_target"]))
            else:
                row.update(next_kind="none", next_who="nobody")
            if row["done"]:
                row["touch"] = first_touch(match, k, events, kicks, info["mate"])
            kickoffs.append(row)

        # what is left of the match: split into "after an open-play receive" and the rest
        for k in kicks:
            if not (k["pass_"] and not k["kickoff"] and k["touched"] and k["contact"] is not None):
                continue
            i, how, q = ap.after(match, k, events)
            if how == "touch" and q != k["player"] and match.teams[q] == k["team"]:
                goal = next((t for t, _ in match.goals if t > match.t[i]), np.inf)
                opened.append((match.t[i], min(match.t[i] + WINDOW, goal + 0.05)))

        def part(t):
            if any(a <= t <= b for a, b in windows):
                return "kickoff"
            return "open" if any(a <= t <= b for a, b in opened) else "later"

        row = Counter()
        for t, _ in match.goals:
            row["goals " + part(t)] += 1
        for x in kicks:
            if x["kind"] == "shot" and x["on_target"]:
                row["on " + part(match.t[x["start"]])] += 1
        row["kickoffs"] = len(windows)
        row["completed"] = sum(r["done"] for r in kickoffs if r["match"] == number)
        row["goals"], row["on"] = match.stats["whiteGoals"] + match.stats["redGoals"], match.stats["shotsOnTarget"]
        matches.append(row)
    return dict(kickoffs=kickoffs, matches=matches, totals=totals, seen=seen)


def med(values):
    return f"{np.median(values):.2f}" if len(values) else "-"


def mean(values):
    return f"{np.mean(values):.3f}" if len(values) else "-"


def outcome_table(rows):
    print("| kick-offs | n | next kick: shot / carry / pass / none | by receiver / passer / opponent | after s | from m to goal | "
          "open angle deg | next is a shot on target | per 100 kick-offs, 15 s: shots for / against | on target for / against | "
          "goals for / against |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    groups = [("all", rows), ("completed", [r for r in rows if r["done"]]), ("failed", [r for r in rows if not r["done"]])]
    causes = Counter(r["cause"] for r in rows if not r["done"])
    groups += [(f"  failed: {c}", [r for r in rows if not r["done"] and r["cause"] == c]) for c, _ in causes.most_common()]
    for name, group in groups:
        if not group:
            continue
        kinds, who = Counter(r["next_kind"] for r in group), Counter(r["next_who"] for r in group)
        have = [r for r in group if r["next_kind"] != "none"]
        per = lambda key: 100 * np.mean([r[key] for r in group])                                    # noqa: E731
        print(f"| {name} | {len(group)} | {kinds['shot']} / {kinds['carry']} / {kinds['pass']} / {kinds['none']} | "
              f"{who['receiver']} / {who['passer']} / {who['opponent']} | {med([r['next_after'] for r in have])} | "
              f"{med([r['next_distance'] for r in have])} | {med([r['next_window'] for r in have])} | "
              f"{sum(r['next_on'] for r in have)} | {per('shots_for'):.0f} / {per('shots_against'):.0f} | "
              f"{per('on_for'):.0f} / {per('on_against'):.0f} | {per('goal_for'):.1f} / {per('goal_against'):.1f} |")


def touch_table(rows):
    t = [r["touch"] for r in rows if r["done"]]
    print(f"first touches {len(t)}")
    for label, key in (("receiver's speed at the touch, m/s", "speed"), ("facing off the opponents' goal, deg", "facing"),
                       ("ball speed after the touch, m/s", "ball_speed"), ("ball direction off the goal, deg", "ball_dir"),
                       ("distance to the goal, m", "goal_distance"), ("distance from the middle line x=0, m", "wide"),
                       ("ball from the receiver 1 s later, m", "ball_near_1s")):
        v = [x[key] for x in t]
        print(f"| {label} | {' / '.join(f'{q:.2f}' for q in np.percentile(v, [25, 50, 75]))} |")
    kicked = [x["next_kick"] for x in t if x["next_kick"] is not None]
    kinds = Counter(x["next_kind"] for x in t)
    print(f"| receiver kicks again within 15 s | {len(kicked)}/{len(t)}; after s {' / '.join(f'{q:.2f}' for q in np.percentile(kicked, [25, 50, 75])) if kicked else '-'} |")
    print(f"| receiver's next kick: shot / carry / pass / none | {kinds['shot']} / {kinds['carry']} / {kinds['pass']} / {kinds['none']} |")
    print(f"| ball within 0.5 m of a line in the next 5 s | {sum(x['ball_out'] for x in t)}/{len(t)} |")


def decompose(base, new, key_kick, key_part, rng, draws=4000):
    """
    new - base per match of a count, split: (a) more completed kick-off passes at base's outcome per pass, (b) another
    outcome per completed (and per failed) pass, (c) kick-offs per match (more goals mean more of them), (d) after an
    open-play receive, (e) the rest of the time.
    """
    def parts(data, pick):
        matches = [data["matches"][i] for i in pick]
        rows = [r for i in pick for r in data["by"][i]]
        n = len(matches)
        k = len(rows) / n
        done, failed = [r for r in rows if r["done"]], [r for r in rows if not r["done"]]
        p = len(done) / len(rows)
        value = lambda g: np.mean([r[key_kick + "_for"] + r[key_kick + "_against"] for r in g])     # noqa: E731
        return k, p, value(done), value(failed), sum(m[key_part + " open"] for m in matches) / n, \
            sum(m[key_part + " later"] for m in matches) / n

    def split(bi, ni):
        k0, p0, c0, f0, o0, l0 = parts(base, bi)
        k1, p1, c1, f1, o1, l1 = parts(new, ni)
        a = k0 * (p1 - p0) * (c0 - f0)
        b_done = k0 * p1 * (c1 - c0)
        b_failed = k0 * (1 - p1) * (f1 - f0)
        more = (k1 - k0) * (p1 * c1 + (1 - p1) * f1)
        return np.array([a, b_done, b_failed, more, o1 - o0, l1 - l0])

    everyone = np.arange(len(base["matches"])), np.arange(len(new["matches"]))
    value = split(*everyone)
    boot = np.array([split(*(rng.integers(0, len(e), len(e)) for e in everyone)) for _ in range(draws)])
    boot = np.column_stack([boot, boot.sum(1)])
    value = np.append(value, value.sum())
    names = ("(a) more completed passes, base's outcome per pass", "(b) other outcome per completed pass",
             "(b') other outcome per failed pass", "kick-offs per match (follows from the goals)", "(d) after open-play receives",
             "(c) the rest of the time", "total")
    for name, v, column in zip(names, value, boot.T):
        low, high = np.percentile(column, [2.5, 97.5])
        print(f"| {name} | {v:+.3f} | [{low:+.3f}, {high:+.3f}] |")


def for_and_against(base, new, rng, draws=3000):
    """
    Per 100 kick-offs, what the kick-off team gets and gives away. The sum of both falls when it gives away less (both
    teams are the same brain), so the total alone does not say whether play got better.
    """
    n = len(base["matches"])
    picks = [rng.integers(0, n, n) for _ in range(draws)]                  # matches, the same seeds paired

    def per(data, pick, key):
        return 100 * np.mean([r[key] for i in pick for r in data["by"][i]])

    print("\n## the kick-off team, per 100 kick-offs\n| | base | new | difference | 95% |\n|---|---|---|---|---|")
    for label, key in (("goals for", "goal_for"), ("goals against", "goal_against"), ("shots on target for", "on_for"),
                       ("shots on target against", "on_against")):
        a, b = per(base, range(n), key), per(new, range(n), key)
        low, high = np.percentile([per(new, p, key) - per(base, p, key) for p in picks], [2.5, 97.5])
        print(f"| {label} | {a:.1f} | {b:.1f} | {b - a:+.1f} | [{low:+.1f}, {high:+.1f}] |")


def report(name, data):
    t = data["totals"]
    print(f"\n# {name}: {len(data['matches'])} matches; {data['seen']}")
    print(f"rebuilt / game: passes {t['pass']}/{t['game passes']}, shots {t['shot']}/{t['game shots']}, carries {t['carry']}/{t['game carries']}; "
          f"kick-off passes followed {len(data['kickoffs'])}/{t['game kickOffPasses']}, completed "
          f"{sum(r['done'] for r in data['kickoffs'])}/{t['game kickOffPassesCompleted']}")
    outcome_table(data["kickoffs"])
    print("\n## the first touch of a completed kick-off pass (25 / 50 / 75%)")
    touch_table(data["kickoffs"])
    m = data["matches"]
    n = len(m)
    print("\n## goals and shots on target per match, by when they came")
    print("| | all (game) | within 15 s of a kick-off | within 15 s of an open-play receive | later |")
    print("|---|---|---|---|---|")
    for label, key in (("goals", "goals"), ("shots on target", "on")):
        print(f"| {label} | {sum(x[key] for x in m) / n:.2f} | {sum(x[key + ' kickoff'] for x in m) / n:.2f} | "
              f"{sum(x[key + ' open'] for x in m) / n:.2f} | {sum(x[key + ' later'] for x in m) / n:.2f} |")
    print(f"kick-offs per match {sum(x['kickoffs'] for x in m) / n:.2f}")


def main(folders) -> int:
    loaded = []
    for folder in folders:
        data = load(folder)
        data["by"] = [[r for r in data["kickoffs"] if r["match"] == i] for i in range(len(data["matches"]))]
        loaded.append(data)
        report(Path(folder).name, data)
    if len(loaded) == 2:
        rng = np.random.default_rng(1)
        if len(loaded[0]["matches"]) == len(loaded[1]["matches"]):
            for_and_against(*loaded, rng)
        for label, key_kick, key_part in (("goals", "goal", "goals"), ("shots on target", "on", "on")):
            print(f"\n## {label} per match, {Path(folders[1]).name} - {Path(folders[0]).name}\n| part | difference | 95% |\n|---|---|---|")
            decompose(loaded[0], loaded[1], key_kick, key_part, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
