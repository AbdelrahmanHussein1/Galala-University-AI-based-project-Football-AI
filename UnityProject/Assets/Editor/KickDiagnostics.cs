using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using FootballArena.Motor;
using UnityEditor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Why do kicks miss in a match? Records, for every kick, the conditions when the brain started it (ball speed, hips-to-ball distance, the
    /// player's speed, walk-in or standing start, asked ball speed, pass or shot) and how it ended (touched, kick score, and the reason:
    /// kick over, fall, timeout, ball moved by someone else, the player's kick was abandoned). In Play mode with HumanoidMatch:
    ///   KickDiagnostics.Begin()    start recording (call after HumanoidMatchEvaluation.Begin)
    ///   KickDiagnostics.Report()   writes experiments/humanoid_match/kick_diagnostics.csv and returns a summary
    /// </summary>
    public static class KickDiagnostics
    {
        class Start { public float time, ballSpeed, ballDistance, playerSpeed, asked; public bool walkIn, pass; public float ballToTarget; public bool measured, foot; public float outSpeed = -1f, angleError = -1f, maxBallSpeed, firstTouchTime = -1f; public float clipToStrike = 99f, spotDist = -1f, speedAtTouch = -1f; public bool holdAtTouch; public string part = ""; }
        static readonly List<string> rows = new List<string>();
        static readonly List<string> traces = new List<string>();
        static readonly Dictionary<HumanoidPlayer, int> kickId = new Dictionary<HumanoidPlayer, int>();
        static readonly Dictionary<HumanoidPlayer, float> lastSample = new Dictionary<HumanoidPlayer, float>();
        static int nextId;
        static readonly Dictionary<HumanoidPlayer, Start> starts = new Dictionary<HumanoidPlayer, Start>();
        static readonly Dictionary<HumanoidPlayer, bool> wasKicking = new Dictionary<HumanoidPlayer, bool>();
        static readonly Dictionary<HumanoidPlayer, Action<IFootballPlayer, KickOutcome>> handlers = new Dictionary<HumanoidPlayer, Action<IFootballPlayer, KickOutcome>>();
        static HumanoidMatch match;
        const string Header = "kickId,player,time,walkIn,pass,askedSpeed,ballSpeedAtStart,ballDistanceAtStart,playerSpeedAtStart,ballToTargetAtStart,touched,score,reason,kickSeconds,measured,firstPartFoot,outSpeed,angleErrorDeg,maxBallSpeed,firstTouchSeconds,clipToStrike,spotDistAtTouch,holdAtTouch,playerSpeedAtTouch,firstPart";

        public static string Begin()
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            Stop();
            rows.Clear();
            traces.Clear();
            starts.Clear();
            kickId.Clear();
            lastSample.Clear();
            foreach (HumanoidPlayer p in match.players)
            {
                wasKicking[p] = false;
                HumanoidPlayer captured = p;
                Action<IFootballPlayer, KickOutcome> h = (_, outcome) => OnEnded(captured, outcome);
                handlers[p] = h;
                p.KickEnded += h;
            }
            EditorApplication.update += Poll;
            return $"Recording kicks of {match.players.Count} players.";
        }

        static void Stop()
        {
            EditorApplication.update -= Poll;
            foreach (var kv in handlers) if (kv.Key != null) kv.Key.KickEnded -= kv.Value;
            handlers.Clear();
        }

        static float Flat(Vector3 v) { v.y = 0f; return v.magnitude; }

        static void Poll()
        {
            if (match == null) return;
            foreach (HumanoidPlayer p in match.players)
            {
                bool k = p.Kicking;
                if (k && !wasKicking[p])
                {
                    Vector3 hips = p.Hips, ball = match.ball.transform.position;
                    ball.y = 0f;
                    Vector3 target = p.kicker.TargetPoint; target.y = 0f;
                    starts[p] = new Start
                    {
                        time = Time.fixedTime, ballSpeed = Flat(match.ball.Rb.linearVelocity), ballDistance = Vector3.Distance(hips, ball),
                        playerSpeed = Flat(p.Velocity), asked = p.kicker.DesiredBallSpeed, walkIn = p.kicker.WalkIn, pass = p.Passing,
                        ballToTarget = Vector3.Distance(ball, target)
                    };
                    kickId[p] = ++nextId;
                    lastSample[p] = -1f;
                }
                if (k && kickId.TryGetValue(p, out int id) && Time.fixedTime - lastSample[p] >= 0.2f)
                {
                    lastSample[p] = Time.fixedTime;
                    Vector3 hips = p.Hips, ball = match.ball.transform.position;
                    ball.y = 0f;
                    var refc = p.kicker.Reference;
                    float toSpot = refc != null ? Vector3.Distance(hips, new Vector3(refc.Positions[0].x, 0f, refc.Positions[0].z)) : -1f;
                    traces.Add(string.Join(",", id, (Time.fixedTime - starts[p].time).ToString("0.00", CultureInfo.InvariantCulture),
                        toSpot.ToString("0.00", CultureInfo.InvariantCulture), Vector3.Distance(hips, ball).ToString("0.00", CultureInfo.InvariantCulture),
                        Flat(p.Velocity).ToString("0.00", CultureInfo.InvariantCulture), p.kicker.HoldReference ? 1 : 0,
                        match.ball.Touched ? 1 : 0));
                }
                if (k && starts.TryGetValue(p, out Start live))
                {
                    Vector3 bv = match.ball.Rb.linearVelocity; bv.y = 0f;
                    if (bv.magnitude > live.maxBallSpeed) live.maxBallSpeed = bv.magnitude;
                    if (live.firstTouchTime < 0f && match.ball.Touched)
                    {
                        live.firstTouchTime = Time.fixedTime - live.time;
                        var rf = p.kicker.Reference;
                        live.clipToStrike = rf != null && rf.clip.isKick ? rf.Time - rf.clip.strikeTime : 99f;     // seconds relative to the clip's strike (negative = before it)
                        live.spotDist = rf != null ? Vector3.Distance(p.Hips, new Vector3(rf.Positions[0].x, 0f, rf.Positions[0].z)) : -1f;
                        live.holdAtTouch = p.kicker.HoldReference;
                        live.speedAtTouch = Flat(p.Velocity);
                        live.part = match.ball.FirstPart != null ? match.ball.FirstPart.name : "";
                    }
                }
                if (k && starts.TryGetValue(p, out Start ms) && !ms.measured && p.kicker.KickMeasured && match.ball.FirstPart != null)
                {
                    // the instant the kick is scored: was it a foot, how fast does the ball leave, how far off the target line
                    ms.measured = true;
                    ms.foot = match.ball.FirstPart.isFoot;
                    Vector3 v = match.ball.Rb.linearVelocity; v.y = 0f;
                    ms.outSpeed = v.magnitude;
                    Vector3 dir = p.kicker.ShotDirection; dir.y = 0f;
                    ms.angleError = v.magnitude > 0.05f ? Vector3.Angle(v, dir) : -1f;
                }
                wasKicking[p] = k;
            }
        }

        static void OnEnded(HumanoidPlayer p, KickOutcome outcome)
        {
            if (!starts.TryGetValue(p, out Start s)) return;
            string reason = p.Down ? "fell" : p.kicker.KickOver ? "over" : p.kicker.StuckWithoutTouch ? "no-touch-3.5s" : p.kicker.KickTime > HumanoidPlayer.KickTimeout ? "timeout" : outcome.touched ? "touched-early-end" : "abandoned-ball-moved";
            string F(float x) => x.ToString("0.00", CultureInfo.InvariantCulture);
            rows.Add(string.Join(",", kickId.TryGetValue(p, out int kid) ? kid : -1, p.name.Replace(",", "_"), F(s.time), s.walkIn ? 1 : 0, s.pass ? 1 : 0, F(s.asked), F(s.ballSpeed), F(s.ballDistance),
                F(s.playerSpeed), F(s.ballToTarget), outcome.touched ? 1 : 0, F(outcome.score), reason, F(p.kicker.KickTime), s.measured ? 1 : 0, s.foot ? 1 : 0, F(s.outSpeed), F(s.angleError), F(s.maxBallSpeed), F(s.firstTouchTime), F(s.clipToStrike), F(s.spotDist), s.holdAtTouch ? 1 : 0, F(s.speedAtTouch), s.part.Replace(",", "_")));
            starts.Remove(p);
        }

        public static string Report()
        {
            Stop();
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "humanoid_match"));
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "kick_diagnostics.csv");
            var sb = new StringBuilder(Header).AppendLine();
            foreach (string r in rows) sb.AppendLine(r);
            File.WriteAllText(path, sb.ToString());
            var tb = new StringBuilder("kickId,t,distToKickSpot,distToBall,playerSpeed,holding,ballTouched").AppendLine();
            foreach (string t in traces) tb.AppendLine(t);
            File.WriteAllText(Path.Combine(dir, "kick_traces.csv"), tb.ToString());
            int touched = 0;
            foreach (string r in rows) if (r.Split(',')[10] == "1") touched++;
            return $"{rows.Count} kicks, {touched} touched. Saved {path}";
        }
    }
}
