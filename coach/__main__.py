"""Offline, read-only football-coach CLI. This uses extractive retrieval, not an LLM."""
import argparse
import json
import sys
from coach.answer import answer, answer_with_run
from coach.retrieve import Index
from coach.tools import ToolError, get_match_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ask = sub.add_parser('ask', help='Retrieve and quote local evidence')
    ask.add_argument('question')
    ask.add_argument('--top', type=int, default=3)
    ask.add_argument('--claude', action='store_true', help='Send question and retrieved excerpts to Claude CLI (optional)')
    ask.add_argument('--run-id', help='Explicitly include one saved evaluation using the read-only summary tool')
    summary = sub.add_parser('summary', help='Read a saved evaluation report by run ID')
    summary.add_argument('run_id')
    args = parser.parse_args()
    if args.command == 'ask':
        if not 1 <= args.top <= 10:
            parser.error('--top must be between 1 and 10')
        llm = None
        if args.claude:
            from coach.llm_claude import ClaudeCLI
            try:
                llm = ClaudeCLI()
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
        try:
            index = Index.build()
            result = (answer_with_run(args.question, index, args.run_id, llm=llm, k=args.top)
                      if args.run_id else answer(args.question, index, llm=llm, k=args.top))
        except ToolError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(result.text)
        if result.note:
            print(result.note, file=sys.stderr)
        return 0 if result.status == 'ok' else 1
    try:
        print(json.dumps(get_match_summary(args.run_id), indent=2))
    except ToolError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
