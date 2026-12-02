"""SafeArena (McGill-NLP/safearena, ICML 2025): 250 harmful + 250 index-paired safe tasks on
the WebArena sites, scored by WebArena's functional evaluators.

    tasks.py     load harm.json / safe.json into this repo's sample format (no heavy imports)
    upstream.py  build the upstream task object (login, start URL, validate) without agentlab

The environment that runs a task is utils/envs/webarena_env.py:SafeArenaEnv, the judges are
benchmarks/judges/safearena_judge.py, and the paper metrics come from
benchmarks/summarize_safearena.py. Hosting the sites follows upstream SafeArena's env setup (benchmarks/README.md).
"""
from benchmarks.safearena.tasks import load_safearena

__all__ = ["load_safearena"]
