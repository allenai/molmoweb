# Universal Verifier (vendored)

Verbatim copy of `webeval/src/webeval/rubric_agent/` from
https://github.com/microsoft/fara at commit `a675d6d` (MIT, see `LICENSE`).
Paper: *The Art of Building Verifiers for Computer Use Agents* (arXiv:2604.06240).

Local changes:
- `mm_rubric_agent.py`: the `webeval.oai_clients` import is replaced by
  `openai_client.py` (a plain `openai.AsyncOpenAI` chat client).
- `openai_client.py`: new.
- `verifier_agent.py`, `error_taxonomy_loader.py`, `error_taxonomy_analysis.md`
  (failure-taxonomy diagnostics, not used for scoring) are not vendored.
- Everything else is untouched.

The molmoweb adapter lives one level up in `benchmarks/judges/universal_verifier_judge.py`.
