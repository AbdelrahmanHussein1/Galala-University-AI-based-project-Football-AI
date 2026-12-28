using System;

namespace FootballArena
{
    [Serializable]
    public class MilestoneDefinition
    {
        public string id;
        public string title;
        public string category;     // Reward, Ball, Attack, Teamwork, Tactic, Defense, Match, Mishap, Volume
        public string description;  // the exact rule, shown in the report
        public bool perTeam;        // tracked separately for Blue and Orange
    }

    /// <summary>
    /// Every milestone the journal can unlock, in display order. Tactics are detectable behaviors used as
    /// evidence of a tactic; they do not prove the agents intended it.
    /// </summary>
    public static class MilestoneCatalog
    {
        static MilestoneDefinition Team(string id, string title, string category, string description) =>
            new MilestoneDefinition { id = id, title = title, category = category, description = description, perTeam = true };

        static MilestoneDefinition Global(string id, string title, string description) =>
            new MilestoneDefinition { id = id, title = title, category = "Volume", description = description, perTeam = false };

        public static readonly MilestoneDefinition[] All =
        {
            Team("first_positive_reward", "First reward earned", "Reward", "A player of the team receives a positive reward for the first time."),
            Team("first_penalty", "First penalty", "Reward", "A player of the team receives a negative reward for the first time."),
            Team("first_touch", "First touch", "Ball", "A player of the team touches the ball, by body contact or a kick."),
            Team("first_kick", "First kick", "Ball", "A kick action connects with the ball."),
            Team("first_shot", "First shot", "Attack", "A kick that moves toward the opponent goal at 4 m/s or more, from within 20 m, on a path no more than 1.5 m wide of the goal mouth."),
            Team("first_shot_on_target", "First shot on target", "Attack", "A shot whose straight-line path crosses the goal line inside the goal mouth."),
            Team("first_goal", "First goal", "Attack", "The team scores a goal. Own goals by the opponent do not count."),
            Team("first_pass", "First completed pass", "Teamwork", "A kick received by a teammate within 4 s, after the ball traveled at least 3 m, with no opponent touch in between."),
            Team("first_assisted_goal", "First team goal", "Teamwork", "A goal by the receiver of a completed pass, before the opponent touched the ball."),
            Team("first_one_two", "First one-two", "Tactic", "Player A passes to B and B passes straight back to A."),
            Team("first_passing_move", "First passing move", "Tactic", "Three completed passes in a row without the opponent touching the ball."),
            Team("first_quick_strike", "First quick strike", "Tactic", "A goal within 5 s of a kickoff."),
            Team("first_long_range_goal", "First long-range goal", "Tactic", "A goal from a shot taken 12 m or more from the goal."),
            Team("first_counter_goal", "First counter-attack goal", "Tactic", "A goal within 6 s of winning the ball with an interception."),
            Team("first_interception", "First interception", "Defense", "A player touches the ball within 4 s of an opponent's kick, before any teammate of the kicker does."),
            Team("first_block", "First block", "Defense", "A player touches the ball within 3 s of an opponent's shot on target."),
            Team("first_win", "First match won", "Match", "The team wins a match."),
            Team("first_clean_sheet_win", "First win without conceding", "Match", "The team wins a match without conceding a goal."),
            Team("first_own_goal", "First own goal", "Mishap", "A player of the team was the last to touch the ball before it went into the team's own goal."),
            Global("goals_10", "10 goals", "Ten goals scored in this session, both teams together."),
            Global("goals_100", "100 goals", "One hundred goals scored in this session."),
            Global("goals_1000", "1,000 goals", "One thousand goals scored in this session."),
            Global("goals_10000", "10,000 goals", "Ten thousand goals scored in this session."),
            Global("passes_10", "10 passes", "Ten completed passes in this session, both teams together."),
            Global("passes_100", "100 passes", "One hundred completed passes in this session."),
            Global("passes_1000", "1,000 passes", "One thousand completed passes in this session."),
            Global("passes_10000", "10,000 passes", "Ten thousand completed passes in this session."),
            Global("matches_100", "100 matches", "One hundred matches finished in this session, all arenas together."),
            Global("matches_1000", "1,000 matches", "One thousand matches finished in this session."),
            Global("matches_10000", "10,000 matches", "Ten thousand matches finished in this session."),
        };

        public static int TotalUnlockable
        {
            get
            {
                int n = 0;
                foreach (var d in All) n += d.perTeam ? 2 : 1;
                return n;
            }
        }

        public static MilestoneDefinition Find(string id)
        {
            foreach (var d in All) if (d.id == id) return d;
            throw new ArgumentException("Unknown milestone id " + id);
        }

        public static string Key(string id, Team? team) => team.HasValue ? id + "_" + team.Value : id;
    }
}
