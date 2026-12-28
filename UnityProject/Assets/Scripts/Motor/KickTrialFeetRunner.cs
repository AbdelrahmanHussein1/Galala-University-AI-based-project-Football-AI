using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// Isolated left/right kick trial (controller: Editor/KickTrialFeet.cs). One player kicks a still ball at an asked speed from seeded starts, the other
    /// players stand in the corners and the match is off. Four conditions, the left ones the exact mirror image of the right ones (same seed, every angle
    /// and side negated, the mirrored clip):
    ///   A  right foot, from the kick clip's own pose (no walk-in), as training's non-walk-in episodes started (start time 0 to strikeTime/2, the ball at the
    ///      clip's ball position, the target 15 m away within +-25 degrees of the clip's facing)
    ///   B  left foot, the mirror image of A
    ///   C  right foot, the match hand-over: the walker walking inside the window CanKick accepts, then HumanoidPlayer.Kick (walk-in snap, hold, strike)
    ///   D  left foot, the mirror image of C (the walk clip half a cycle on, as the walk of a mirrored body)
    /// Plus A again for the first kicks (the noise floor of the trajectory comparison). The first kicks of A and B also record all 14 parts for 1 s.
    /// </summary>
    public class KickTrialFeetRunner : MonoBehaviour
    {
        public HumanoidMatch match;
        public int perCondition = 30, trajectories = 3;
        public string only = "";            // run only these conditions ("C,D"); empty: all
        public float ballSpeed = 7f, targetDistance = 15f;
        public bool Finished { get; private set; }
        public string Status { get; private set; } = "";
        public string ReportText { get; private set; } = "";

        class Cond { public string name, what; public bool left, walkIn, immediate, mirrorWalk; public float walkShift; public List<Trial> trials = new List<Trial>(); }

        class Trial
        {
            public bool started, rejected, touched, footFirst, measured, fell;
            public string part = "";
            public float touchTime = -1f, score, speed, angle, signed;
            public int gateSteps;
        }

        readonly List<Cond> conds = new List<Cond>();
        readonly Dictionary<string, List<Vector3[]>> traj = new Dictionary<string, List<Vector3[]>>();
        HumanoidPlayer player;
        HumanoidKickAgent kicker;
        BallTouch ball;
        float radius;
        Vector3 origin = Vector3.zero;

        static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
        static string F(float v, string f = "0.00") => v.ToString(f, Inv);

        public void Begin(HumanoidMatch m, int n)
        {
            match = m;
            perCondition = n;
            Finished = false;
            ReportText = "";
            StopAllCoroutines();
            StartCoroutine(Run());
        }

        IEnumerator Run()
        {
            match.enabled = false;
            player = match.players[0];
            kicker = player.kicker;
            ball = kicker.ball;
            radius = ball.GetComponent<SphereCollider>().radius * ball.transform.lossyScale.x;
            float spotZ = 10f * HumanoidPitch.HalfLength / 12f;
            var corners = new[] { new Vector3(-6f, 0f, -spotZ), new Vector3(6f, 0f, -spotZ), new Vector3(-6f, 0f, spotZ), new Vector3(6f, 0f, spotZ) };
            int c = 0;
            foreach (HumanoidPlayer p in match.players) if (p != player) p.Place(corners[c++ % corners.Length], 0f);

            conds.Clear(); traj.Clear();
            conds.Add(new Cond { name = "A", what = "RIGHT, clip start", left = false, walkIn = false });
            conds.Add(new Cond { name = "B", what = "LEFT,  clip start (mirror of A)", left = true, walkIn = false });
            conds.Add(new Cond { name = "C", what = "RIGHT, walk-in hand-over", left = false, walkIn = true });
            conds.Add(new Cond { name = "D", what = "LEFT,  walk-in hand-over (mirror of C)", left = true, walkIn = true, walkShift = 0.5f });
            // the same hand-over without the walker stepping first (the snap in UseKicker puts the body in the clip's pose anyway), and the left one with the mirrored walk clip
            conds.Add(new Cond { name = "C0", what = "RIGHT, walk-in, at once", left = false, walkIn = true, immediate = true });
            conds.Add(new Cond { name = "D0", what = "LEFT,  walk-in, at once, walk clip +half cycle", left = true, walkIn = true, immediate = true, walkShift = 0.5f });
            conds.Add(new Cond { name = "E0", what = "LEFT,  walk-in, at once, MIRRORED walk clip", left = true, walkIn = true, immediate = true, mirrorWalk = true });
            conds.Add(new Cond { name = "F0", what = "RIGHT, walk-in, at once, MIRRORED walk +half (mirror of D0)", left = false, walkIn = true, immediate = true, mirrorWalk = true, walkShift = 0.5f });
            // only a few conditions (a comma list of names, e.g. "C,D"): no trajectory comparison then
            bool subset = !string.IsNullOrEmpty(only);
            if (subset) conds.RemoveAll(k => System.Array.IndexOf(only.Split(','), k.name) < 0);
            try
            {
                foreach (Cond cond in conds)
                    for (int i = 0; i < perCondition; i++)
                    {
                        Status = $"{cond.name} {i + 1}/{perCondition}";
                        var t = new Trial();
                        cond.trials.Add(t);
                        List<Vector3[]> record = null;
                        if (!cond.walkIn && i < trajectories) traj[cond.name + i] = record = new List<Vector3[]>();
                        yield return cond.walkIn ? WalkInTrial(cond, i, t) : ClipTrial(cond, i, t, record);
                        yield return Park();
                    }
                // the noise floor: A again on the first starts
                var again = new Cond { name = "A2", left = false, walkIn = false };
                for (int i = 0; i < (subset ? 0 : trajectories); i++)
                {
                    Status = $"A repeat {i + 1}/{trajectories}";
                    var t = new Trial();
                    var record = traj["A2" + i] = new List<Vector3[]>();
                    yield return ClipTrial(again, i, t, record);
                    yield return Park();
                }
            }
            finally { HumanoidPlayer.Feet = HumanoidPlayer.FootMode.Right; }
            ReportText = BuildReport(subset);
            Status = "finished";
            Finished = true;
        }

        IEnumerator Park()
        {
            player.Place(new Vector3(0f, 0f, -(HumanoidPitch.HalfLength - 2f)), 0f);
            for (int i = 0; i < 5; i++) yield return new WaitForFixedUpdate();
        }

        static float U(System.Random rng, float lo, float hi) => lo + (float)rng.NextDouble() * (hi - lo);

        // ------------------------------------------------------------------------------------------------------------ A, B

        IEnumerator ClipTrial(Cond c, int i, Trial r, List<Vector3[]> record)
        {
            var rng = new System.Random(1000 + i);
            float s = c.left ? -1f : 1f;                                  // the mirror image: every angle and sideways offset negated
            float yawOff = U(rng, -25f, 25f), jx = U(rng, -0.05f, 0.05f), jz = U(rng, -0.05f, 0.05f), aimOff = U(rng, -25f, 25f), u = U(rng, 0f, 1f);
            MotionClip clip = kicker.ClipFor(ballSpeed, c.left);
            float t0 = u * clip.strikeTime * 0.5f;
            var reference = new MotionReference(clip, origin, s * yawOff, t0);
            Vector3 b = reference.ToWorld(clip.ballPosition) + new Vector3(s * jx, 0f, jz);
            b.y = radius;
            Vector3 aim = Quaternion.Euler(0f, s * (yawOff + aimOff), 0f) * Vector3.forward;
            Vector3 target = b + aim * targetDistance;

            player.Place(origin, 0f);
            kicker.PlaceBall(b, target);
            player.UseKicker(target, ballSpeed, false, c.left);           // the player's own bookkeeping (kick spot of the ball, kicker on)
            kicker.StartKick(target, ballSpeed, t0, false, c.left);       // the clip started at t0 ...
            kicker.Reference = reference;                                 // ... placed as training placed it (its facing, not the target's)
            kicker.body.SetPose(reference, 0f);
            r.started = true;
            yield return Track(r, record);
        }

        // ------------------------------------------------------------------------------------------------------------ C, D

        IEnumerator WalkInTrial(Cond c, int i, Trial r)
        {
            var rng = new System.Random(2000 + i);
            float s = c.left ? -1f : 1f;
            float kickYaw = s * U(rng, -25f, 25f), angle = s * U(rng, -25f, 25f), facing = s * U(rng, -20f, 20f), extra = U(rng, 0.6f, 1.3f), phase = U(rng, 0f, 1f);
            Vector3 b = new Vector3(0f, radius, 0f), flat = Vector3.zero;
            Vector3 target = b + Quaternion.Euler(0f, kickYaw, 0f) * Vector3.forward * targetDistance;
            MotionClip clip = kicker.ClipFor(ballSpeed, c.left);
            Vector3 spot = HumanoidKickAgent.KickSpot(clip, flat, kickYaw, HumanoidKickAgent.WalkInStartTime);
            Vector3 back = spot - flat;
            Vector3 at = flat + Quaternion.Euler(0f, angle, 0f) * back.normalized * (back.magnitude + extra);
            float yaw = Quaternion.LookRotation(flat - at).eulerAngles.y + facing;

            HumanoidPlayer.Feet = c.left ? HumanoidPlayer.FootMode.Left : HumanoidPlayer.FootMode.Right;
            player.Place(at, yaw);
            kicker.PlaceBall(b, target);
            MotionClip walk = c.mirrorWalk ? HumanoidMirror.Mirrored(player.walker.WalkClip) : player.walker.WalkClip;
            var reference = new MotionReference(walk, at, yaw, Mathf.Repeat(phase + c.walkShift, 1f) * walk.Length);
            player.body.SetPose(reference, 0f);
            player.walker.Reference = reference;
            player.walker.TargetSpeed = walk.Speed;
            player.walker.CommandYaw = player.walker.GoalYaw = yaw;

            // the brain asks CanKick at every decision (0.2 s); take the first yes within 0.2 s
            bool ok = false;
            if (c.immediate) ok = player.CanKick(b, target, ballSpeed);
            for (int step = 0; step < 10 && !ok && !c.immediate; step++)
            {
                yield return new WaitForFixedUpdate();
                r.gateSteps = step + 1;
                ok = step >= 1 && player.CanKick(b, target, ballSpeed);
            }
            if (!ok) { r.rejected = true; yield break; }
            r.started = true;
            player.Kick(target, ballSpeed, false);
            yield return Track(r, null);
        }

        // ------------------------------------------------------------------------------------------------------------ measuring

        IEnumerator Track(Trial r, List<Vector3[]> record)
        {
            float t0 = Time.fixedTime;
            int fallsBefore = player.Falls, step = 0;
            HumanoidBody body = player.body;
            while (true)
            {
                yield return new WaitForFixedUpdate();
                float t = Time.fixedTime - t0;
                if (record != null && step < 50)
                {
                    var frame = new Vector3[body.segments.Count];
                    for (int k = 0; k < frame.Length; k++) frame[k] = body.segments[k].rb.position;
                    record.Add(frame);
                }
                step++;
                if (body.Fallen) r.fell = true;
                if (!r.touched && ball.Touched && ball.body == body)
                {
                    r.touched = true; r.touchTime = t; r.part = ball.FirstPart.name; r.footFirst = ball.FirstPart.isFoot;
                }
                if (!r.measured && kicker.KickMeasured)
                {
                    r.measured = true;
                    r.score = Mathf.Max(0f, kicker.LastKickScore);
                    Vector3 v = ball.Rb.linearVelocity; v.y = 0f;
                    Vector3 want = kicker.ShotDirection; want.y = 0f;
                    r.speed = v.magnitude;
                    r.angle = v.sqrMagnitude > 1e-4f ? Vector3.Angle(v, want) : 180f;
                    r.signed = v.sqrMagnitude > 1e-4f ? Vector3.SignedAngle(want, v, Vector3.up) * (kicker.Mirrored ? -1f : 1f) : 0f;   // + = toward the kicking foot's own side
                }
                if ((!player.Kicking && (record == null || step >= 50)) || t > 9f) break;
            }
            if (player.Falls > fallsBefore) r.fell = true;
        }

        // ------------------------------------------------------------------------------------------------------------ report

        string BuildReport(bool subset = false)
        {
            var sb = new StringBuilder();
            sb.Append("Isolated left/right kick trial: asked ball speed ").Append(F(ballSpeed, "0")).Append(" m/s, ").Append(perCondition).Append(" seeded starts per condition (same seeds for the right and the mirrored left).\n");
            sb.Append("A, B: body in the kick clip's own pose at a start time in [0, strikeTime/2], ball at the clip's ball position (+-5 cm), target 15 m away within +-25 degrees of the clip's facing; HumanoidKickAgent.StartKick(walkIn false).\n");
            sb.Append("C, D: the walker walking inside the CanKick window (0.6 to 1.3 m behind the kick spot, up to 25 degrees off the kick line, facing the ball +-20 degrees, random stride phase), HumanoidPlayer.Kick (walk-in snap, hold, strike).\n\n");
            sb.Append("cond  what                                       started touched  foot-first  score(touched)  score(all)  ball m/s  |angle err|  signed*  fell   t first touch\n");
            foreach (Cond c in conds)
            {
                int started = 0, touched = 0, foot = 0, measured = 0, fell = 0, rejected = 0;
                float score = 0f, speed = 0f, angle = 0f, time = 0f, scoreAll = 0f, signed = 0f;
                var parts = new SortedDictionary<string, int>();
                foreach (Trial t in c.trials)
                {
                    if (t.rejected) { rejected++; continue; }
                    if (!t.started) continue;
                    started++;
                    if (t.touched) { touched++; time += t.touchTime; }
                    if (t.touched) { parts.TryGetValue(t.part, out int n); parts[t.part] = n + 1; }
                    if (t.touched && t.footFirst) foot++;
                    if (t.fell) fell++;
                    if (t.measured) { measured++; score += t.score; speed += t.speed; angle += t.angle; signed += t.signed; }
                    scoreAll += t.measured ? t.score : 0f;
                }
                int d = Mathf.Max(1, measured);
                sb.Append(c.name.PadRight(6)).Append(c.what.PadRight(47)).Append(started.ToString().PadLeft(5)).Append(touched.ToString().PadLeft(8)).Append(foot.ToString().PadLeft(10))
                  .Append(F(score / d).PadLeft(15)).Append(F(scoreAll / Mathf.Max(1, started)).PadLeft(13)).Append(F(speed / d).PadLeft(10)).Append((F(angle / d, "0.0") + " deg").PadLeft(14)).Append((F(signed / d, "0.0") + " deg").PadLeft(11))
                  .Append(fell.ToString().PadLeft(6)).Append((touched > 0 ? F(time / touched) + " s" : "-").PadLeft(15)).Append('\n');
                sb.Append("      first-touch parts: ").Append(parts.Count == 0 ? "none" : string.Join(", ", ToList(parts))).Append(c.walkIn ? $";  gate refused: {rejected}" : "").Append('\n');
            }
            sb.Append("\n* signed angle error, mean: positive = the ball leaves toward the kicking foot's own side (right foot: +x, left foot: -x).\n");
            sb.Append("C0, D0, E0, F0: the hand-over at once, without the walker stepping first. E0 puts the left foot's body in the mirrored walk clip at C0's phase (the exact mirror image of C0); F0 is the exact mirror image of D0: the RIGHT foot with a body in the mirrored walk clip half a cycle on (a walk pose of the other family).\n\n").Append(subset ? "" : Trajectories());
            return sb.ToString();
        }

        static IEnumerable<string> ToList(SortedDictionary<string, int> d) { foreach (var kv in d) yield return kv.Key + " " + kv.Value; }

        string Trajectories()
        {
            var sb = new StringBuilder("Trajectory divergence, first " + trajectories + " kicks of A against the mirror image of B (x negated, left/right parts swapped), and A against A run again (the noise floor). Largest distance in cm over the part group at 0.1 / 0.2 / 0.5 / 1.0 s, and the largest over the whole first second.\n");
            HumanoidBody body = player.body;
            int n = body.segments.Count;
            var feet = new List<int>(); int hips = 0;
            for (int k = 0; k < n; k++) if (body.segments[k].isFoot) feet.Add(k);
            int[] marks = { 4, 9, 24, 49 };
            foreach (string kind in new[] { "mirror (A vs B)", "control (A vs A again)" })
            {
                bool mirror = kind.StartsWith("mirror");
                sb.Append(kind).Append(":\n");
                for (int i = 0; i < trajectories; i++)
                {
                    var a = traj["A" + i]; var o = traj[(mirror ? "B" : "A2") + i];
                    int steps = Mathf.Min(a.Count, o.Count);
                    foreach (var (label, group) in new[] { ("hips", new List<int> { hips }), ("feet", feet), ("all 14 parts", AllParts(n)) })
                    {
                        sb.Append("  kick ").Append(i + 1).Append(' ').Append(label.PadRight(13));
                        float whole = 0f;
                        for (int k = 0; k < steps; k++) whole = Mathf.Max(whole, Deviation(a[k], o[k], group, mirror));
                        foreach (int m in marks) sb.Append(m < steps ? F(Deviation(a[m], o[m], group, mirror) * 100f, "0.0").PadLeft(8) : "       -");
                        sb.Append("   max ").Append(F(whole * 100f, "0.0")).Append(" cm\n");
                    }
                }
            }
            return sb.ToString();
        }

        static List<int> AllParts(int n) { var l = new List<int>(); for (int k = 0; k < n; k++) l.Add(k); return l; }

        static float Deviation(Vector3[] a, Vector3[] b, List<int> group, bool mirror)
        {
            float worst = 0f;
            foreach (int s in group)
            {
                Vector3 q = b[mirror ? HumanoidMirror.Partner(s) : s];
                if (mirror) q.x = -q.x;
                worst = Mathf.Max(worst, (a[s] - q).magnitude);
            }
            return worst;
        }
    }
}
