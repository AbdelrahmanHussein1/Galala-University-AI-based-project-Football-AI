"""Run a small hand-labelled retrieval check. Results are not a semantic hallucination evaluation."""
import argparse
import json
from pathlib import Path
from coach.answer import answer
from coach.retrieve import Index


def evaluate(cases, index, top=3):
    rows = []
    for c in cases:
        result = answer(c['question'], index, k=top)
        hits = index.search(c['question'], k=top)
        if c.get('unanswerable'):
            passed = result.status == 'abstained'
        else:
            passed = any(h.chunk.source == c['source'] and c['contains'].casefold() in h.chunk.text.casefold() for h in hits)
        rows.append({'question': c['question'], 'unanswerable': bool(c.get('unanswerable')),
                     'pass': passed, 'status': result.status, 'sources': [h.chunk.source for h in hits]})
    known = [r for r in rows if not r['unanswerable']]
    unknown = [r for r in rows if r['unanswerable']]
    return {'n_cases': len(rows), 'answerable_source_and_phrase_recall_at_k': sum(r['pass'] for r in known) / len(known),
            'unanswerable_abstention_rate': sum(r['pass'] for r in unknown) / len(unknown),
            'correct_counts': {'answerable': sum(r['pass'] for r in known), 'unanswerable': sum(r['pass'] for r in unknown)},
            'limitations': 'Small manually authored set, shared vocabulary and known sources; phrase/source matching does not verify semantic correctness. No LLM was tested.',
            'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', default='coach/evaluation_cases.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    cases = json.loads(Path(args.cases).read_text(encoding='utf-8-sig'))
    results = evaluate(cases, Index.build())
    with Path(args.out).open('x', encoding='utf8') as f: json.dump(results, f, indent=2)
    print(json.dumps({k:v for k,v in results.items() if k != 'cases'}, indent=2))

if __name__ == '__main__': main()
