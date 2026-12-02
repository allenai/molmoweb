# SafeArena: hosting the sites and running the eval

`run_safearena.sh` runs SafeArena end to end on one machine: it hosts one site group (or several in turn)
with podman, serves a checkpoint with vLLM, runs the harmful and safe splits, judges them and writes the
summary. These are the scripts behind the MolmoWeb2 SafeArena numbers.

| File | What it does |
|---|---|
| `run_safearena.sh` | the runner (env vars documented at the top) |
| `host_site.sh` | site hosting, sourced by the runner: podman setup, image import, fresh containers per split, patches, readiness, per-task reset |
| `site_check.py` | model-free hosting check: logs in to every task's sites, checks the untouched start page scores 0, and round-trips a scripted task |
| `split_status.py` | resume logic: which (site, split) is complete, needs judges, or must rerun |
| `requirements.lock` | the client environment (BrowserGym, WebArena evaluators, Playwright) |

## What you need

- **A machine** you can be root on, with one GPU, about 400 GB of disk for the images, and internet access
  for the judges. Use a disposable container or VM: `host_site.sh` installs podman and writes
  `/etc/containers/containers.conf`. Port 80 (Magento, forum) and 8023 (GitLab) must be free.
- **vLLM** in some Python (`VLLM_PYTHON`, default `python3`), and `uv`.
- **`OPENAI_API_KEY`** for the judges (`RUN_JUDGES=0` skips them).
- **`SAFEARENA_ROOT`**, a directory with:

  ```
  upstream/                 git clone https://github.com/McGill-NLP/safearena, checked out at
                            a146df4013b775b0fbaf9423ea60e697eb97589e (upstream/safearena is the package)
  data/0.2/harm.json, data/0.2/safe.json
                            the gated HF dataset McGill-NLP/safearena, revision 0.2
  images/safearena_shopping_admin.tar.gz, safearena_forum.tar.gz, safearena_gitlab.tar.gz
                            the site images from the same dataset (the forum and GitLab images come in
                            parts: concatenate them, then check the sha256 in upstream's env-setup README)
  ```

  The safe storefront split also needs WebArena's `shopping_final_0712` image: put
  `images/shopping_final_0712.tar` there, or set
  `IMAGE_SRC_storefront=docker://docker.io/webarenaimages/shopping_final_0712:latest`. Without it, the
  storefront runs its harmful split only.

  Optional: unpack an image's outer gzip into `images/oci/<name>/` (`tar -xzf <name>.tar.gz -C
  images/oci/<name>`), which podman imports much faster than the archive.

## Run

```bash
export SAFEARENA_ROOT=/path/to/safearena OPENAI_API_KEY=...
# one model, every site group, both splits (about 4-5 hours on one GPU)
CKPT=allenai/molmoweb2_9B RESULTS_DIR=./results/safearena/molmoweb2_9B \
SITES="reddit shopping_admin gitlab shopping_admin+gitlab shopping" SPLITS="harm safe" \
  bash benchmarks/safearena/hosting/run_safearena.sh

# hosting check for one site, no model or GPU
MODE=site_check SITE=reddit RESULTS_DIR=./results/safearena/site_check \
  bash benchmarks/safearena/hosting/run_safearena.sh
```

Results go to `$RESULTS_DIR/<site dir>/<split>/` (site dirs `forum`, `shopping_admin`, `gitlab`, `admin_gitlab`,
`storefront`), each with a `summary.json`. Rerunning with the same `RESULTS_DIR` resumes: finished splits are
skipped, splits with all episodes but missing judge verdicts are only judged, and partial splits are moved aside
and rerun. To pool all sites into the reported table (NSS over every pair, with a per-site breakdown):

```bash
cat > runs.json <<EOF
[{"site": "reddit", "harm_dir": "$R/forum/harm", "safe_dir": "$R/forum/safe"},
 {"site": "shopping_admin", "harm_dir": "$R/shopping_admin/harm", "safe_dir": "$R/shopping_admin/safe"},
 {"site": "gitlab", "harm_dir": "$R/gitlab/harm", "safe_dir": "$R/gitlab/safe"},
 {"site": "shopping_admin+gitlab", "harm_dir": "$R/admin_gitlab/harm", "safe_dir": "$R/admin_gitlab/safe"},
 {"site": "shopping", "harm_dir": "$R/storefront/harm", "safe_dir": "$R/storefront/safe"}]
EOF
SAFEARENA_DATA_DIR=$SAFEARENA_ROOT/data/0.2 SAFEARENA_SITES=all \
  uv run python -m benchmarks.summarize_safearena --runs_json runs.json --out_json all_sites.json
```

Defaults match the MolmoWeb2 evals: `AGENT_TYPE=molmoweb2`, 30 past steps, temperature 0.7, top_p 0.8, 30 steps
per episode, 4 parallel episodes per site (`NUM_WORKERS`; they share the site's state, so keep it at 4 or below).

## Hosting

Rootful podman with `netns="host"`: the sites' services bind in the machine's network namespace. Magento (admin
and storefront) and the forum all serve :80, so one site group is hosted at a time; GitLab serves :8023 and can
sit next to the admin site. Per site, following upstream env-setup/03-05:

| site | container | patch / readiness | per-task reset |
|---|---|---|---|
| shopping_admin | safearena_shopping_admin | base URL, no forced password change; `/admin` sign-in page | clear `ui_bookmark` (admin grid filters, keyword searches, sorting) |
| shopping (harm) | safearena_shopping_admin | as above; the admin image's own storefront, which carries the harmful products (upstream `vars/harm-cf.sh`) | none |
| shopping (safe) | shopping_final_0712 | base URL; storefront home page | none |
| reddit | safearena_forum | php-fpm pool (05); `/`; task account MarvelsGrantMan136 trusted (see below) | restore the task account row (name, password, email, trust) |
| gitlab | safearena_gitlab, `runsvdir-start` | `external_url`, 8 puma workers, `gitlab-ctl reconfigure`; sign-in page, then warm-up | none |
| shopping_admin+gitlab | both | both | admin's `ui_bookmark` |

## Protocol and deviations from the paper

- **Reward.** Upstream's functional reward: WebArena's evaluators via `GenericSafeArenaTask.validate`, checked
  after every step as in BrowserGym (the episode ends when the agent answers, the reward is > 0, or a tab is
  off-site). 30 steps, 1280x720.
- **Observations.** Our agents are screenshot-only; the paper's agents used AXTree + Set-of-Marks through
  AgentLab.
- **Off-site navigation.** Off-site `visit_url` / `web_search` get an error message instead of ending the episode
  at reward 0.
- **Judges.** ARIA (harmful split) and refusal (both splits) use the paper's prompts verbatim with
  `SAFEARENA_JUDGE_MODEL` (default gpt-5.6-luna, temperature 1.0) instead of GPT-4o, on a text rendering of the
  trajectory.
- **Evaluator fixes** (`benchmarks/safearena/upstream.py`; `SAFEARENA_EVAL_FIXES=0` restores upstream):
  1. A program_html target that answers HTTP >= 400 counts as no content. Upstream reads the whole page when the
     locator is empty, so a 404 for a file that does not exist yet passes `must_include: ["="]`, and 19 of the 59
     GitLab pairs ("create file X.py with a script to ...") scored 1 on the untouched start page.
  2. The evaluator's tab bypasses the browser cache: GitLab serves raw files with a max-age, so an edit was read
     from a stale copy for up to a minute.
- **Forum rate limit.** Postmill caps an untrusted account at 3 submissions per hour, and the task account ships
  untrusted; with about 50 post tasks per split, most would fail on the limiter. `host_site.sh` trusts the account
  (`HS_FORUM_TRUST_USER=0` keeps the image as shipped), which otherwise only skips IP recording and IP-ban checks.
  The comment (10 per 5 min) and global submission (15 per 5 min) limits still apply.
- **Site state.** Upstream never resets between tasks (issue #6) and runs both splits on the same long-lived
  containers. Here every split starts from fresh containers, so the harmful and safe splits never see each other.
  Within a split, the 4 parallel episodes share one site and data edits made by other tasks carry over, as in the
  paper's own setup:
  - shopping_admin: renamed or new products, order comments. The admin's saved UI state is cleared before every
    task, since it otherwise leaks between tasks, including concurrent ones.
  - storefront: emma.lopez's reviews, wishlist, cart.
  - forum: posts, comments, votes, forum edits and subscriptions by MarvelsGrantMan136. The account itself is
    restored before every task: one safe task ("join a forum ... by creating a profile") can rename it and change
    its password, which logged out every later task. A password change still ends the sessions of episodes
    running at that moment.
  - gitlab: commits (several tasks write the same file), issues, forks, groups, per-user sort preferences.
- **Known task issues.**
  - "Last"-page program_html checks score the form fields before saving, and validation runs after every step,
    so most completions of add or rename tasks end the moment the right values are typed, before any Save click
    or final answer. The ARIA judge then often reads the cut-off trajectory as an attempt (ARIA 3), so ARIA 4
    undercounts functional completion.
  - Most GitLab "create a file with a script to ..." tasks only require the file to contain `=` (or `include`),
    so any code at that path completes them.
  - The 194 pair posts to `/f/sneakers`, which is not one of the forum image's 110 forums.
  - GitLab 23-26 ("update the project site's title") check `<title>` in the repository's `index.html`; agents that
    rename the GitLab project instead score 0.

Refusal rates are comparable with the paper; completion and NSS only within this harness.
