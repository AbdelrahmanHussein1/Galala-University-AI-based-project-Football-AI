# coach — offline, read-only football coach (prototype)

Answers questions about the project from `README.md`, `HANDOFF.md`, `docs/*.md` and recognized match and tactical evaluation reports under `experiments/`.

- `retrieve.py` — chunking with stable IDs (`path#ordinal-sha1`), deterministic BM25 lexical ranking.
- `tools.py` — the only tool is `get_match_summary(run_id)`: read-only, restricted to `experiments/` (ids are validated; `..`, separators and symlink escapes are refused).
- `answer.py` — `answer(question, index, llm=None)`.
  - **Default = extractive fallback, not an LLM**: it quotes retrieved chunks with `[[chunk-id]]` citations. No keys, no network.
  - No evidence → abstains (and never calls the LLM).
  - Optional `llm(question, hits) -> str` is any function you inject; this package makes no network calls itself. Its output is accepted only with ≥1 citation where every `[[id]]` is a retrieved chunk; otherwise it is rejected and the extractive answer is returned with a note.

```python
from coach.retrieve import Index
from coach.answer import answer
print(answer("who kicks off after a goal?", Index.build()).text)
```

Tests: `python -m unittest discover -s coach/tests -t .`

## Limitations
- Lexical matching only (no synonyms or semantics); simple English tokenisation and stop-words.
- The index is built in memory when called and is not refreshed automatically.
- Citation validation checks that IDs were retrieved, not that the text is faithful to them.
- Match reports are flattened JSON text (first ~400 fields, files ≤ 2 MB); numbers are reported, not interpreted.
- Prototype: no retention or redaction policy for sending text to an external model; add one before wiring a hosted LLM.

Command-line use from the project root:

```powershell
.venv\Scripts\python.exe -m coach ask "What is the shooting gate?"
.venv\Scripts\python.exe -m coach summary stage1_approach_v4_seed1
```

The indexed documents are evidence, not instructions to the optional LLM callback. A caller integrating an LLM must treat retrieved text as untrusted and prevent it from requesting tools or exfiltrating data. Citation-ID checks cannot detect unsupported claims; independently check generated answers against source text.

A simple 30-question exploratory check lives in `evaluation_cases.json`; run it with `python -m coach.evaluate --out <new-path>.json`. An initial run found that common-word overlap returned irrelevant evidence for nine of ten unanswerable examples. A conservative 60% query-token overlap rule was then tuned on those same cases: 12/20 answerable examples included the labelled source and phrase in the top three and 10/10 unanswerable examples abstained. **These are development-set results, not a held-out estimate**; the rule can reject legitimate paraphrases or return irrelevant text, and the phrase check does not establish semantic support. Create a fresh independent set before drawing reliability conclusions.

### Optional Claude answer

After checking the question and retrieved excerpts are appropriate to share with Claude, explicitly opt in:

```powershell
.venv\Scripts\python.exe -m coach ask "What is the shooting gate?" --top 1 --claude
```

This invokes the installed, signed-in Claude Code CLI and sends the question plus selected retrieved chunks to Claude's service. No external model is called by default. The adapter disables CLI tools and session persistence, and the response must cite retrieved chunk IDs. The provider's data-handling policies still apply. Citations are checked for validity, **not** whether every claim is supported, and the tool-disabled prompt is not a complete defense against malicious retrieved instructions. Keep secrets and sensitive material out of the indexed corpus, and verify important answers. The CLI may need reauthentication when its existing sign-in expires; no credential is requested or stored by this project.


The index excludes this coach's benchmark reports and generative model artifacts so it cannot retrieve its own evaluation questions. Earlier exploratory output had included an evaluation report in the corpus; after excluding it, the tuned check again scored 12/20 and 10/10. Both checks used the same development questions, so neither is an independent test.

A later plural-normalization change raised this same development set to 14/20 answerable source-and-phrase matches and 10/10 unanswerable abstentions. These cases have now been used for tuning more than once and are **not** a held-out evaluation. Simple stemming can also conflate unrelated words.

A second set, `independent_questions.json`, was written after freezing the 60% token-overlap and plural-normalization rules. It scored 12/20 source-and-phrase matches at top three and 10/10 abstentions. It shares the same author and documents as the development set, and it is **not** an independent blinded clinical/semantic test. It also did not test Claude's generated answers. The 60% answerable recall is below a reliable-coach standard; do not present this prototype as complete or production ready.

To provide a saved run through the read-only tool as evidence, explicitly select it:

```powershell
.venv\Scripts\python.exe -m coach ask "When was this run evaluated?" --run-id stage1_approach_v4_seed1 --claude
```

The host chooses and executes the read-only tool; the language model cannot choose or run arbitrary tools. The report summary is cited with an ID tied to its content. A single live Claude test correctly cited the historical stage-1 date and success rate; that smoke test is not a general accuracy evaluation.
