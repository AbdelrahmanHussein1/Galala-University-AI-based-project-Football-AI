import subprocess
import unittest
from unittest.mock import patch
from coach.llm_claude import ClaudeCLI
from coach.retrieve import Chunk, Hit


class ClaudeCLITests(unittest.TestCase):
    def test_model_is_opt_in_and_receives_only_question_and_retrieved_evidence(self):
        client = ClaudeCLI(executable='claude-test.exe')
        hits = [Hit(Chunk('doc.md#001-abc', 'doc.md', 1, 'The target is 60%.'), 2.0)]
        response = subprocess.CompletedProcess(args=[], returncode=0, stdout='60%. [[doc.md#001-abc]]', stderr='')
        with patch('coach.llm_claude.subprocess.run', return_value=response) as run:
            self.assertIn('60%', client('What is the target?', hits))
        args, kw = run.call_args
        self.assertEqual(args[0][0], 'claude-test.exe')
        self.assertEqual(args[0][args[0].index('--tools') + 1], '')
        self.assertIn('What is the target?', kw['input'])
        self.assertIn('The target is 60%', kw['input'])
        self.assertFalse(kw.get('shell', False))

    def test_cli_failure_is_generic(self):
        client = ClaudeCLI(executable='claude-test.exe')
        failed = subprocess.CompletedProcess(args=[], returncode=1, stdout='', stderr='sensitive error')
        with patch('coach.llm_claude.subprocess.run', return_value=failed):
            with self.assertRaisesRegex(RuntimeError, 'Claude CLI failed') as raised:
                client('q', [])
        self.assertNotIn('sensitive error', str(raised.exception))

if __name__ == '__main__': unittest.main()
