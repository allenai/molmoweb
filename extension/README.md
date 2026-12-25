# MolmoWeb for Chrome

MolmoWeb is a web agent: you tell it what you want done on a website, and it does it by looking
at the page and clicking, typing, and scrolling, one step at a time, like a person would.

This extension puts MolmoWeb in a side panel next to the page you're on. You type a task like
*"find a vegetarian lasagna recipe with at least 4 stars"*, press **Run**, and watch it work in
your own browser tab. Every step shows what the model was thinking, what it decided to do, and a
screenshot with the spot it clicked marked in red.

![The MolmoWeb side panel next to a web page](assets/screenshot.png)

## What you need

- **Google Chrome** (or another Chromium browser, like Edge or Brave).
- **A MolmoWeb server.** The extension doesn't contain the model. It sends screenshots to a server
  that runs the model and sends back the next action. You can run that server on your own GPU
  machine or anywhere you like, as long as your browser can reach it. By default the extension
  looks for it at `http://localhost:8001`. [`AGENTS.md`](AGENTS.md) walks through setting it up
  with MolmoWeb2 (`server/agent_server.py` plus vLLM).

If the server is on a remote machine, the easiest way to reach it is an SSH tunnel:

```bash
ssh -N -L 8001:localhost:8001 you@your-gpu-machine
```

Leave that running, and `http://localhost:8001` on your laptop will reach the server.

## Run both servers with Docker Compose

On a Linux GPU machine with Docker Compose and the NVIDIA Container Toolkit installed, Compose can
start vLLM and the extension's agent server together. From the repository root:

```bash
cp .env.example .env          # optional: edit MODEL, HF_TOKEN, or ports
docker compose up --build
```

The default is the smaller `allenai/molmoweb2_2B`; change `MODEL` in `.env` to a larger MolmoWeb2
checkpoint if your GPU has enough memory. The Hugging Face model cache is persisted in a Docker
volume. The agent server is available at `http://localhost:8001`; verify it with:

```bash
curl -s http://localhost:8001/health
```

To stop the servers, press Ctrl+C or run `docker compose down`. `docker compose down -v` also
removes the model cache. The agent port is bound to localhost by default; do not expose it directly
to an untrusted network because the server has no authentication.

## Installing

The extension isn't in the Chrome Web Store, so you load it by hand. It takes a minute.

1. Download the [MolmoWeb repository](https://github.com/allenai/molmoweb), either with `git clone` or
   **Code → Download ZIP** on GitHub (unzip it).
2. In Chrome, go to `chrome://extensions`.
3. Turn on **Developer mode** (the switch in the top-right corner).
4. Click **Load unpacked** and select the `extension` folder inside it.
5. Click the puzzle-piece icon in Chrome's toolbar and pin **MolmoWeb** so it's easy to find.

To update later, download the new version over the old one and click the reload arrow on the
MolmoWeb card in `chrome://extensions`.

## Using it

1. **Open the panel.** Click the MolmoWeb icon. The first time, you'll be asked to accept Ai2's
   Terms of Use. You only have to do this once.
2. **Connect to your server.** Open the **Agent server** section at the top, check the address,
   and click **Test connection**. It should say *Reachable*.
3. **Set the window size.** The model was trained on a 1280×720 view of the page. If the bar under
   the settings turns pink, click **resize to 1280×720**. Clicks land more accurately when the size
   matches.
4. **Go to a website** from the allowed list (see below), or stay on a blank tab and tell the
   model where to go.
5. **Describe the task** in the text box and press **Run** (or Ctrl+Enter / Cmd+Enter).

While it runs:

- **Stop** halts it right away, even in the middle of a step.
- **Continue** picks up a stopped run where it left off. The model remembers what it already did.
- **Clear** wipes the panel so you can start fresh.
- Click any step to expand it and see the model's reasoning, the exact action, and the screenshot
  it was looking at.

A run ends when the model gives you an answer, asks you a question it can't answer itself, or
hits the step limit (100 by default, adjustable in the settings).

While a task is running, Chrome shows a banner saying *"MolmoWeb started debugging this
browser."* That's expected: the extension clicks and types through Chrome's debugging interface
so websites treat the actions like real ones. If you close the banner, the extension just
reconnects on the next step.

## Allowed websites

For safety, MolmoWeb can only visit websites on an approved list. That list is in
[`allowed_sites.txt`](allowed_sites.txt) and covers about 550 common sites: shopping, news,
travel, recipes, reference, and so on.

- If you start a task on a site that isn't on the list, it won't run.
- If the model tries to go to a site that isn't on the list, the task stops before the page loads.
- If a click or redirect lands somewhere off the list anyway, the extension backs out of that page
  and stops the task.

To change the list, edit `allowed_sites.txt` (one website per line, `www.` doesn't matter) and
reload the extension in `chrome://extensions`. Subdomains count as different sites, so
`en.wikipedia.org` has to be listed separately from `wikipedia.org`.

## Privacy

Ai2 doesn't collect anything through this extension. Screenshots and your task only go to the
server you point it at.

## Please be careful

MolmoWeb acts as **you**, in **your** browser, with whatever accounts you're logged into. It can
make mistakes: click the wrong button, fill in the wrong field, or misread a page. So:

- Watch it while it works, and hit **Stop** if it's heading somewhere you don't want.
- Consider using a separate Chrome profile that's only logged into what the task needs.
- Don't leave it unattended on anything involving payments, messages, or deleting things.

## Troubleshooting

| What you see | What to try |
| --- | --- |
| *Could not reach the agent server* | Is the server running? Is your SSH tunnel up? Is the address in the settings right? |
| *Website not allowed* | The site isn't in `allowed_sites.txt`. Add it if it should be there, then reload the extension. |
| Clicks land in the wrong place | Click **resize to 1280×720**, and keep the page zoom at 100%. |
| Nothing happens on a page | Chrome doesn't let extensions control its own pages (`chrome://…`), the Web Store, or PDFs. |
| *Cannot attach to this target* | Close Chrome DevTools on that tab; only one debugger can be attached at a time. |

## For server developers

The extension talks to the server with three JSON endpoints:

| Endpoint | Request | Response |
| --- | --- | --- |
| `GET /health` | | `{ok, vllm_models}` |
| `POST /step` | `{session, goal, url, screenshot}` | `{thought, args, action, observation}` |
| `POST /reset` | `{session}` | `{ok}` |

`screenshot` is a PNG data URL at the page's CSS-pixel size; on `about:blank` it's a plain white
1280×720 image. `action` coordinates come back in the same pixel space.

## License

Apache 2.0. See [`LICENSE`](../LICENSE).
