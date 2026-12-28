import json
import os
import tempfile
import unittest
from pathlib import Path

from coach import answer as ans
from coach import tools
from coach.retrieve import Hit, Index, chunk_text, tokenize


def make_root():
    d = Path(tempfile.mkdtemp())
    (d / "docs").mkdir()
    (d / "docs" / "RULES.md").write_text(
        "# Rules\n\nThe conceding team kicks off after a goal.\n\nA drop ball happens when nobody touches the ball for twenty seconds.",
        encoding="utf-8")
    (d / "docs" / "PPO.md").write_text("# PPO\n\nPPO uses a clipped surrogate objective with GAE advantages.", encoding="utf-8")
    (d / "experiments" / "humanoid_match").mkdir(parents=True)
    (d / "experiments" / "humanoid_match" / "demo_eval.json").write_text(
        json.dumps({"matches": 10, "passesCompleted": 1, "falls": 59}), encoding="utf-8")
    (d / "secret.json").write_text('{"x": 1}', encoding="utf-8")
    return d


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.root = make_root()
        self.index = Index.build(self.root)

    def test_relevant_chunk_ranks_first(self):
        self.assertEqual(self.index.search("who kicks off after a goal")[0].chunk.source, "docs/RULES.md")
        self.assertEqual(self.index.search("clipped objective GAE")[0].chunk.source, "docs/PPO.md")

    def test_simple_inflections_share_search_terms(self):
        self.assertEqual(tokenize('attacks goals matches'), tokenize('attack goal match'))

    def test_long_paragraph_does_not_reorder_previous_evidence(self):
        chunks = chunk_text('x.md', 'FIRST\n\n' + 'z' * 2000, limit=100)
        self.assertTrue(chunks[0].text.startswith('FIRST'))

    def test_match_reports_are_indexed(self):
        self.assertEqual(self.index.search("falls passesCompleted")[0].chunk.source,
                         "experiments/humanoid_match/demo_eval.json")

    def test_coach_benchmark_results_do_not_enter_its_own_corpus(self):
        folder = self.root / 'experiments' / 'generative'
        folder.mkdir()
        (folder / 'coach_evaluation.json').write_text('{"question":"unicornexamination"}', encoding='utf-8')
        self.assertEqual(Index.build(self.root).search('unicornexamination'), [])

    def test_ids_are_stable_and_deterministic(self):
        a = [c.id for c in Index.build(self.root).chunks]
        self.assertEqual(a, [c.id for c in Index.build(self.root).chunks])
        self.assertEqual(chunk_text("x.md", "hello\n\nworld")[0].id, chunk_text("x.md", "hello\n\nworld")[0].id)
        self.assertNotEqual(chunk_text("x.md", "hello")[0].id, chunk_text("x.md", "hellp")[0].id)

    def test_no_hit_abstains(self):
        r = ans.answer("quantum chromodynamics lagrangian", self.index)
        self.assertEqual(r.status, "abstained")
        self.assertEqual(r.citations, [])

    def test_generic_overlap_alone_does_not_answer_unrelated_question(self):
        r = ans.answer('What is the ball passport number?', self.index)
        self.assertEqual(r.status, 'abstained')


class Answering(unittest.TestCase):
    def setUp(self):
        self.index = Index.build(make_root())
        self.q = "who kicks off after a goal"

    def test_default_is_labelled_extractive_with_valid_citations(self):
        r = ans.answer(self.q, self.index)
        self.assertEqual((r.status, r.mode), ("ok", "extractive"))
        self.assertIn("extractive fallback (not an LLM", r.text)
        self.assertTrue(r.citations and all(c in self.index.by_id for c in r.citations))

    def test_extractive_answer_preserves_complete_retrieved_chunk(self):
        chunk = chunk_text('source.md', 'a' * 500 + ' critical outcome')[0]
        result = ans.extractive([Hit(chunk, 1.0)])
        self.assertIn('critical outcome', result.text)

    def test_llm_with_valid_citation_accepted(self):
        r = ans.answer(self.q, self.index, lambda q, hits: f"The conceding team. [[{hits[0].chunk.id}]]")
        self.assertEqual((r.status, r.mode), ("ok", "llm"))

    def test_llm_without_or_with_fake_citation_rejected(self):
        for out in ("The conceding team kicks off.", "Yes. [[docs/RULES.md#999-deadbeef]]"):
            r = ans.answer(self.q, self.index, lambda q, h, o=out: o)
            self.assertEqual(r.status, "rejected")
            self.assertEqual(r.mode, "extractive")
            self.assertIn("rejected", r.note)

    def test_llm_exception_rejected(self):
        def boom(q, h):
            raise RuntimeError("sensitive provider details")
        result = ans.answer(self.q, self.index, boom)
        self.assertEqual(result.status, "rejected")
        self.assertNotIn('sensitive provider details', result.note)

    def test_llm_not_called_without_evidence(self):
        called = []
        r = ans.answer("zzzz qqqq", self.index, lambda q, h: called.append(1) or "x")
        self.assertEqual((r.status, called), ("abstained", []))

    def test_validate_citations(self):
        self.assertEqual(ans.validate_citations("a [[x]] b [[x]]", ["x"]), ["x"])
        with self.assertRaises(ValueError):
            ans.validate_citations("none", ["x"])

    def test_explicit_run_summary_is_cited_read_only_evidence(self):
        root = make_root()
        result = ans.answer_with_run('Summarize this run', Index.build(root), 'demo', root=root)
        self.assertEqual(result.status, 'ok')
        self.assertIn('falls: 59', result.text)
        self.assertTrue(any(c.startswith('experiments/humanoid_match/demo_eval.json#') for c in result.citations))

    def test_run_summary_rejects_path_escape(self):
        with self.assertRaises(tools.ToolError):
            ans.answer_with_run('summarize', self.index, '../secret', root=make_root())


class Tools(unittest.TestCase):
    def setUp(self):
        self.root = make_root()

    def test_summary_output(self):
        r = tools.get_match_summary("demo", self.root)
        self.assertEqual(r["run_id"], "demo")
        self.assertEqual(r["file"], "experiments/humanoid_match/demo_eval.json")
        self.assertIn("falls: 59", r["fields"])

    def test_ambiguous_run_id_is_rejected(self):
        folder = self.root / 'experiments' / 'other'
        folder.mkdir()
        (folder / 'demo_eval.json').write_text('{"falls": 12}', encoding='utf8')
        with self.assertRaisesRegex(tools.ToolError, 'ambiguous'):
            tools.get_match_summary('demo', self.root)

    def test_path_traversal_blocked(self):
        for bad in ("../secret", "..", "a/b", "..\\secret", "/etc/passwd", "C:\\x", "", "demo/../../secret", None):
            with self.assertRaises(tools.ToolError, msg=repr(bad)):
                tools.get_match_summary(bad, self.root)

    def test_file_outside_experiments_not_served(self):
        with self.assertRaises(tools.ToolError):
            tools.get_match_summary("secret", self.root)      # exists, but outside experiments/

    def test_symlink_escape_blocked(self):
        link = self.root / "experiments" / "evil.json"
        try:
            os.symlink(self.root / "secret.json", link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(tools.ToolError):
            tools.get_match_summary("evil", self.root)

    def test_only_read_only_tools(self):
        self.assertEqual(set(tools.TOOLS), {"get_match_summary"})
        banned = ("write", "delete", "remove", "train", "launch", "run", "set", "update", "start", "commit")
        for name in tools.TOOLS:
            self.assertFalse(any(b in name for b in banned))
        before = sorted(p.as_posix() for p in self.root.rglob("*"))
        tools.get_match_summary("demo", self.root)
        self.assertEqual(before, sorted(p.as_posix() for p in self.root.rglob("*")))


if __name__ == "__main__":
    unittest.main()
