# AGENTS.md: MolmoWeb Chrome extension

Guidance for coding agents working in `extension/`. `README.md` here is the user-facing guide;
this file is for setting things up and changing the code. Paths below are relative to `extension/`.

## What this is

A Chrome side-panel extension (Manifest V3) that runs the **MolmoWeb2** web agent in the user's own
browser tab. Each step it screenshots the tab, posts it to an agent server, gets back one action
(click, type, scroll, go to URL, ...) and executes it over the Chrome DevTools Protocol. The model
and all prompting live on the server; the extension only captures, displays, guards and executes.

```
Chrome tab  <--CDP--  extension (side panel)  --HTTP-->  server/agent_server.py  --OpenAI API-->  vLLM (allenai/molmoweb2_*)
```

## Layout

| Path | What it is |
|---|---|
| `manifest.json` | MV3 manifest: side panel, `debugger`, `scripting`, `tabs`, `<all_urls>`. |
| `sidepanel.html/.css/.js` | The panel UI and the step loop (`run()`): screenshot, `/step`, allowlist checks, execute, render. |
| `actions.js` | Executes actions over CDP (`chrome.debugger`), including key chords. |
| `allowed_sites.txt` | The site allowlist, one hostname per line. `allowed_sites.js` loads it and exports `isUrlAllowed`. |
| `server/agent_server.py` | HTTP wrapper around `Molmoweb2VLLMAgent` from `../agent/molmoweb2_vllm.py`. |
| `background.js` | Opens the panel when the toolbar icon is clicked. |
| `fonts/`, `assets/` | Self-hosted Lato, icons. |

There is no build step and no npm. Edit the files and reload the extension.

## Setting up the model server

Two processes, usually on one GPU machine: vLLM serving the model, and the agent server that turns
screenshots into MolmoWeb2 prompts and model replies into actions.

**Model.** Use MolmoWeb2 only: `allenai/molmoweb2_9B` (default), `allenai/molmoweb2_4B`, or
`allenai/molmoweb2_27B`. Not the original MolmoWeb-4B/8B; they use a different prompt and action
format and will not work with this server.

1. **Install the repository** (the agent server uses its agent code and environment):

   ```bash
   git clone https://github.com/allenai/molmoweb.git
   cd molmoweb && uv sync
   ```

2. **Serve the model with vLLM** (install a vLLM with Qwen3.5 support separately; one GPU is enough for 4B/9B):

   ```bash
   vllm serve allenai/molmoweb2_9B --max-model-len 65536
   ```

   Do not pass `--chat-template`; the Hugging Face repo carries the template the model was trained
   with. Wait until `curl -s localhost:8000/v1/models` lists the model.

3. **Start the agent server** from the repository root:

   ```bash
   uv run python extension/server/agent_server.py
   ```

   It listens on port 8001 and talks to vLLM at `localhost:8000` (change with `--port` and
   `--vllm`; if vLLM runs on port 8005 as in the main Quick Start, pass
   `--vllm http://localhost:8005`). It uses whatever model vLLM serves. Sampling defaults to temperature 0.7 and top_p 0.8,
   the recommended settings for MolmoWeb2.

4. **Check it:** `curl -s localhost:8001/health` should return `"ok": true` and the model name.

## Pointing the extension at the server

The panel's **Agent server** setting (default `http://localhost:8001`) must reach the agent server
from the user's browser.

- **Same machine:** nothing to do.
- **Remote GPU machine (recommended):** tunnel the port and keep the default address:
  `ssh -N -L 8001:localhost:8001 user@gpu-machine`.
- **Direct address:** start the server with `--host 0.0.0.0` and set the field to
  `http://<host>:8001`. The server has no authentication and accepts requests from any origin, so
  only do this on a trusted network. By default it listens on `127.0.0.1` only.

Then in the panel: open **Agent server**, click **Test connection** (it should say *Reachable.
Serving: allenai/molmoweb2_9B*), click **resize to 1280×720**, and run a task.

## Server contract

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{ok, vllm_models, config}` |
| `POST /step` | `{session, goal, url, screenshot}` | `{thought, args, action, observation, raw_output, index}` |
| `POST /reset` | `{session}` | `{ok}` |

- `screenshot` is a PNG data URL at the tab's CSS-pixel viewport size. On `about:blank` the
  extension sends a plain white 1280×720 image instead of capturing.
- `action` is `{kind, ...}` in viewport pixels; `kind` is one of `mouse_click`, `mouse_move`,
  `drag_and_drop`, `scroll`, `type`, `keypress`, `goto`, `browser_nav`, `noop`, `memorize_fact`,
  `ask_user_question`, `answer`, `report_infeasible`. The model itself emits 0-1000 coordinates;
  the server converts them.
- One server-side agent per `session`, so history is kept across steps (and across **Continue**).
  Sessions expire after an hour idle.

## Behaviour to preserve

- **Allowlist.** Every URL check goes through `isUrlAllowed` (exact hostname match after stripping
  `www.`; blank pages pass; unparseable URLs fail). A run refuses to start on an off-list page,
  blocks off-list `goto` before it runs, and after each action backs out of any off-list page
  (closing a new tab, or going back, then `about:blank` if back does not leave it) and stops.
- **Terms gate.** Nothing runs until the user accepts the terms; acceptance is stored as
  `termsAccepted` in `chrome.storage.local`. Bump `TERMS_VERSION` in `sidepanel.js` when the terms
  text changes so everyone accepts again.
- **No data collection.** The extension talks only to the configured agent server. Do not add
  analytics or remote logging.
- **1280×720.** The model was trained at that viewport. Keep the resize button working, and don't
  change screenshot scaling without matching the server.
- **Starting page.** Runs start on the current page; only non-web pages (new tab, `chrome://`)
  switch to `about:blank`.

## Testing

There is no automated test suite in the repo. To check changes, load the unpacked extension in
Chrome and run a few tasks against a real server, including one that tries to leave the allowlist.
For automated runs, Playwright's Chromium can load the extension with
`--disable-extensions-except=<dir> --load-extension=<dir>`; add `--silent-debugger-extension-api`,
or headless Chromium detaches the extension's debugger immediately, and use a real (or Xvfb)
display to test window resizing, since headless has a fixed 1280×720 screen.
