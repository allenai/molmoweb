import { attach, execute, detachAll, showPointPreview, previewPoints } from './actions.js';
import { isUrlAllowed } from './allowed_sites.js';

const DEFAULTS = {
  endpoint: 'http://localhost:8001',
  maxSteps: 100,
};

// The viewport size MolmoWeb2 expects.
const MODEL_VIEWPORT = { width: 1280, height: 720 };

const URL_BLOCKED_MESSAGE = 'The agent attempted to navigate to a website that is not permitted. '
  + 'The current task has been stopped.';

// How long the action target is highlighted before acting.
const PREVIEW_MS = 700;

function actionLabel(a) {
  return {
    mouse_click: 'click', mouse_move: 'move', drag_and_drop: 'drag', scroll: 'scroll',
    type: 'type', keypress: 'key', goto: 'goto', browser_nav: 'nav', noop: 'wait',
    memorize_fact: 'memorize', ask_user_question: 'question', answer: 'answer',
    report_infeasible: 'infeasible',
  }[a.kind] ?? a.kind;
}

function serverUrl(endpoint, path) {
  return endpoint.replace(/\/+$/, '') + path;
}

async function postJson(url, body, signal) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error ?? `${url} returned ${res.status}`);
  return data;
}

const el = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let running = false;
let abortController = null;

// --- settings --------------------------------------------------------------

async function loadSettings() {
  const stored = await chrome.storage.local.get(DEFAULTS);
  for (const key of Object.keys(DEFAULTS)) el(key).value = stored[key];
  updateEndpointPeek();
}

function readSettings() {
  return {
    endpoint: el('endpoint').value.trim() || DEFAULTS.endpoint,
    maxSteps: Number(el('maxSteps').value) || DEFAULTS.maxSteps,
  };
}

function saveSettings() {
  chrome.storage.local.set(readSettings());
  updateEndpointPeek();
}

function updateEndpointPeek() {
  el('endpointPeek').textContent = el('endpoint').value.trim();
}

// --- tab + page ------------------------------------------------------------

async function activeTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) throw new Error('No active tab in this window.');
  return tab;
}

async function pageInfo(tab) {
  try {
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => ({
        width: window.innerWidth,
        height: window.innerHeight,
        title: document.title,
        url: location.href,
      }),
    });
    return result;
  } catch {
    // Pages that block scripting (about:blank, chrome://, PDFs): use the tab's
    // current size, re-read because the passed-in object may be stale.
    const t = (await chrome.tabs.get(tab.id).catch(() => null)) ?? tab;
    return { width: t.width, height: t.height, title: t.title ?? '', url: t.url ?? '' };
  }
}

/**
 * Captures the viewport as a PNG data URL at CSS-pixel size, the coordinate
 * space actions come back in. about:blank is sent as a plain white frame.
 */
async function captureViewport(tab, viewport) {
  if ((tab.pendingUrl || tab.url) === 'about:blank') {
    const blank = new OffscreenCanvas(MODEL_VIEWPORT.width, MODEL_VIEWPORT.height);
    const ctx = blank.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, MODEL_VIEWPORT.width, MODEL_VIEWPORT.height);
    return blobToDataUrl(await blank.convertToBlob({ type: 'image/png' }));
  }
  await attach(tab.id);
  const { data } = await chrome.debugger.sendCommand({ tabId: tab.id }, 'Page.captureScreenshot', { format: 'png' });
  const raw = `data:image/png;base64,${data}`;
  const bitmap = await createImageBitmap(await (await fetch(raw)).blob());
  const canvas = new OffscreenCanvas(viewport.width, viewport.height);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, viewport.width, viewport.height);
  bitmap.close();
  return blobToDataUrl(await canvas.convertToBlob({ type: 'image/png' }));
}

function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

/** Marks the action point on the screenshot shown in the step card. */
async function annotate(dataUrl, x, y, viewport) {
  const bitmap = await createImageBitmap(await (await fetch(dataUrl)).blob());
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d');
  ctx.drawImage(bitmap, 0, 0);
  const sx = bitmap.width / viewport.width;
  const sy = bitmap.height / viewport.height;
  bitmap.close();
  const cx = x * sx;
  const cy = y * sy;
  const r = 12 * sx;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(255, 0, 0, 0.55)';
  ctx.fill();
  ctx.lineWidth = 3 * sx;
  ctx.strokeStyle = '#ffffff';
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, r / 3, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(255, 0, 0, 0.86)';
  ctx.fill();
  return blobToDataUrl(await canvas.convertToBlob({ type: 'image/png' }));
}

async function waitForLoad(tabId, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const tab = await chrome.tabs.get(tabId).catch(() => null);
    if (!tab) return;
    if (tab.status === 'complete') return;
    await sleep(200);
  }
}

// --- rendering -------------------------------------------------------------

function clearSteps() {
  el('steps').replaceChildren();
  el('empty').style.display = 'none';
}

function setStatus(text, isRunning) {
  const node = el('status');
  node.textContent = text;
  node.classList.toggle('running', Boolean(isRunning));
}

function addStepCard(index) {
  const card = document.createElement('div');
  card.className = 'step running';
  card.innerHTML = `
    <div class="step-head">
      <span class="step-index">${index}</span>
      <span class="chip">thinking</span>
      <span class="step-summary">calling the model&hellip;</span>
      <span class="caret">▸</span>
    </div>
    <div class="step-body"></div>`;
  const head = card.querySelector('.step-head');
  head.addEventListener('click', () => {
    card.classList.toggle('open');
    card.querySelector('.caret').textContent = card.classList.contains('open') ? '▾' : '▸';
  });
  el('steps').appendChild(card);
  card.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return card;
}

function field(label, value, cls = '') {
  const wrap = document.createElement('div');
  wrap.className = 'field';
  const l = document.createElement('div');
  l.className = 'field-label';
  l.textContent = label;
  const v = document.createElement('div');
  v.className = `field-value ${cls}`.trim();
  v.textContent = value;
  wrap.append(l, v);
  return wrap;
}

function imageField(label, src) {
  const wrap = document.createElement('div');
  wrap.className = 'field';
  const l = document.createElement('div');
  l.className = 'field-label';
  l.textContent = label;
  const img = document.createElement('img');
  img.src = src;
  wrap.append(l, img);
  return wrap;
}

function fillStepCard(card, { label, summary, thought, toolCall, screenshot, url, state }) {
  card.className = `step ${state}`;
  card.querySelector('.chip').textContent = label;
  card.querySelector('.step-summary').textContent = summary;
  const body = card.querySelector('.step-body');
  body.replaceChildren();
  if (thought) body.appendChild(field('Thought', thought, 'thought'));
  if (toolCall) body.appendChild(field('Tool call', toolCall, 'code'));
  if (url) body.appendChild(field('URL', url));
  if (screenshot) body.appendChild(imageField('Screenshot', screenshot));
}

function outcome(kind, label, text) {
  const div = document.createElement('div');
  div.className = `outcome ${kind}`;
  const l = document.createElement('span');
  l.className = 'outcome-label';
  l.textContent = label;
  const p = document.createElement('div');
  p.textContent = text;
  div.append(l, p);
  el('steps').appendChild(div);
  div.scrollIntoView({ block: 'end', behavior: 'smooth' });
}

// --- viewport bar ----------------------------------------------------------

async function refreshViewport() {
  try {
    const tab = await activeTab();
    const info = await pageInfo(tab);
    el('viewportReadout').textContent = `viewport ${info.width}×${info.height}`;
    const off = Math.abs(info.width - MODEL_VIEWPORT.width) > 80 || Math.abs(info.height - MODEL_VIEWPORT.height) > 80;
    el('viewportReadout').parentElement.classList.toggle('warn', off);
  } catch {
    el('viewportReadout').textContent = 'viewport —';
  }
}

async function resizeToModelViewport() {
  const tab = await activeTab();
  // Adjust the window by the viewport difference, so browser UI is accounted
  // for. Repeat in case the first resize changes that UI (e.g. un-maximizing).
  for (let i = 0; i < 3; i += 1) {
    const info = await pageInfo(tab);
    if (info.width === MODEL_VIEWPORT.width && info.height === MODEL_VIEWPORT.height) break;
    const win = await chrome.windows.get(tab.windowId);
    await chrome.windows.update(tab.windowId, {
      width: win.width + (MODEL_VIEWPORT.width - info.width),
      height: win.height + (MODEL_VIEWPORT.height - info.height),
      state: 'normal',
    });
    // Wait for the resize to apply before measuring again.
    for (let w = 0; w < 20; w += 1) {
      await sleep(100);
      const now = await pageInfo(tab);
      if (now.width !== info.width || now.height !== info.height) break;
    }
    await sleep(150);
  }
  await refreshViewport();
}

// --- the loop --------------------------------------------------------------

// A stopped run that Continue can resume with the same server session.
let resumable = null;

async function run(goal, resume = null) {
  const cfg = readSettings();
  const session = resume ? resume.session : crypto.randomUUID();

  running = true;
  abortController = new AbortController();
  el('runBtn').disabled = true;
  el('continueBtn').disabled = true;
  el('stopBtn').disabled = false;
  if (!resume) clearSteps();

  let tab = await activeTab();
  // Start on the current page; non-web pages (new tab, chrome://) start from about:blank.
  if (!resume && !/^https?:/.test(tab.url ?? '')) {
    tab = await chrome.tabs.update(tab.id, { url: 'about:blank' });
    await waitForLoad(tab.id);
  }

  // Tabs this run owns, oldest first. A tab opened by an action is followed.
  const pages = [tab.id];
  let opened = null;
  const onCreated = (t) => {
    if (t.windowId !== tab.windowId || pages.includes(t.id)) return;
    pages.push(t.id);
    opened = t.id;
  };
  const onRemoved = (tabId) => {
    const i = pages.indexOf(tabId);
    if (i !== -1) pages.splice(i, 1);
  };
  chrome.tabs.onCreated.addListener(onCreated);
  chrome.tabs.onRemoved.addListener(onRemoved);

  const first = resume ? resume.step : 1;
  const last = first + cfg.maxSteps - 1;
  let step = first;
  let finished = false;
  try {
    if (!isUrlAllowed(tab.url)) {
      outcome('problem', 'Website not allowed', `MolmoWeb can only run on allowed sites, and this page is not one (${tab.url}).`);
      setStatus('Stopped: website not allowed.', false);
      finished = true;
      return;
    }
    for (; step <= last && running; step += 1) {
      setStatus(`Step ${step} of ${last}`, true);
      const card = addStepCard(step);

      tab = (await chrome.tabs.get(tab.id).catch(() => null)) ?? (await activeTab());
      const info = await pageInfo(tab);
      const viewport = { width: info.width, height: info.height };
      const screenshot = await captureViewport(tab, viewport);

      let decoded;
      try {
        decoded = await postJson(serverUrl(cfg.endpoint, '/step'), {
          session, goal, url: info.url, screenshot,
        }, abortController.signal);
      } catch (err) {
        if (!running) break;
        fillStepCard(card, {
          label: 'error', summary: 'model call failed', state: 'failed',
          thought: err.message, screenshot, url: info.url,
        });
        card.classList.add('open');
        outcome('problem', 'Could not reach the agent server', err.message);
        break;
      }

      const a = decoded.action;
      const hasPoint = a.x !== undefined && a.y !== undefined;
      const shotForCard = hasPoint
        ? await annotate(screenshot, a.x, a.y, viewport)
        : screenshot;

      fillStepCard(card, {
        label: actionLabel(a),
        summary: decoded.observation,
        state: 'completed',
        thought: decoded.thought,
        toolCall: Object.keys(decoded.args).length ? JSON.stringify(decoded.args) : '(no tool call)',
        screenshot: shotForCard,
        url: info.url,
      });

      if (!running) break;

      const points = previewPoints(a);
      if (points.length) {
        await showPointPreview(tab.id, points, PREVIEW_MS);
        await sleep(PREVIEW_MS);
        if (!running) break;
      }

      if (a.kind === 'goto' && !isUrlAllowed(a.url)) {
        outcome('problem', 'Website not allowed', `${URL_BLOCKED_MESSAGE} (${a.url})`);
        setStatus('Stopped: website not allowed.', false);
        finished = true;
        return;
      }

      let result;
      try {
        opened = null;
        result = await execute(tab.id, a, viewport, pages);
      } catch (err) {
        fillStepCard(card, {
          label: actionLabel(a), summary: `could not run: ${err.message}`, state: 'failed',
          thought: decoded.thought, toolCall: JSON.stringify(decoded.args),
          screenshot: shotForCard, url: info.url,
        });
        card.classList.add('open');
        outcome('problem', 'Action failed', err.message);
        break;
      }

      if (result.tabId && result.tabId !== tab.id) tab = await chrome.tabs.get(result.tabId);
      if (result.note) outcome('note', 'Memorized', result.note);

      if (result.terminal) {
        if (result.answer !== undefined) {
          outcome('answer', 'Answer', result.answer.replace(/^\[ANSWER\]\s*/, ''));
        } else if (result.question !== undefined) {
          outcome('note', 'Question for you', result.question);
        }
        setStatus(`Finished after ${step} step${step === 1 ? '' : 's'}.`, false);
        finished = true;
        return;
      }

      await waitForLoad(tab.id);
      await sleep(900);

      // Switch to a tab the action opened.
      if (opened !== null && opened !== tab.id) {
        const next = await chrome.tabs.update(opened, { active: true }).catch(() => null);
        if (next) {
          tab = next;
          await waitForLoad(tab.id);
        }
      }
      opened = null;

      // An action or redirect landed off the allowlist: leave the page and stop.
      const landed = await chrome.tabs.get(tab.id).catch(() => null);
      const landedUrl = landed?.pendingUrl || landed?.url;
      if (landed && !isUrlAllowed(landedUrl)) {
        if (pages.length > 1 && pages[0] !== tab.id) {
          await chrome.tabs.remove(tab.id).catch(() => {});
        } else {
          await chrome.tabs.goBack(tab.id).catch(() => {});
          await waitForLoad(tab.id);
          // Going back may not leave the site (Chrome skips some history entries).
          const back = await chrome.tabs.get(tab.id).catch(() => null);
          if (back && !isUrlAllowed(back.pendingUrl || back.url)) {
            await chrome.tabs.update(tab.id, { url: 'about:blank' }).catch(() => {});
          }
        }
        outcome('problem', 'Website not allowed', `${URL_BLOCKED_MESSAGE} (${landedUrl})`);
        setStatus('Stopped: website not allowed.', false);
        finished = true;
        return;
      }
    }

    if (step > last) {
      setStatus(`Stopped at the ${cfg.maxSteps}-step limit.`, false);
      outcome('problem', 'Step limit reached', `The model used all ${cfg.maxSteps} steps without answering.`);
    } else {
      setStatus(running ? 'Stopped after an error.' : 'Stopped.', false);
    }
  } finally {
    chrome.tabs.onCreated.removeListener(onCreated);
    chrome.tabs.onRemoved.removeListener(onRemoved);
    running = false;
    abortController = null;
    if (finished) {
      postJson(serverUrl(cfg.endpoint, '/reset'), { session }).catch(() => {});
      resumable = null;
    } else {
      resumable = { session, goal, step };
    }
    await detachAll();
    el('runBtn').disabled = false;
    el('continueBtn').disabled = !resumable;
    el('stopBtn').disabled = true;
    await refreshViewport();
  }
}

// --- terms of use ----------------------------------------------------------

// Bump when the terms change so users accept again.
const TERMS_VERSION = '2026-12-01';
let termsAccepted = false;

async function loadTerms() {
  const { termsAccepted: v } = await chrome.storage.local.get('termsAccepted');
  termsAccepted = v === TERMS_VERSION;
  el('terms').hidden = termsAccepted;
}

el('acceptTermsBtn').addEventListener('click', async () => {
  await chrome.storage.local.set({ termsAccepted: TERMS_VERSION });
  termsAccepted = true;
  el('terms').hidden = true;
  el('goal').focus();
});

// --- wiring ----------------------------------------------------------------

async function start(goal, resume = null) {
  if (!termsAccepted) return;
  saveSettings();
  try {
    await run(goal, resume);
  } catch (err) {
    setStatus('', false);
    outcome('problem', 'Run failed', err.message);
    running = false;
    await detachAll();
    el('runBtn').disabled = false;
    el('stopBtn').disabled = true;
  }
}

el('taskForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const goal = el('goal').value.trim();
  if (goal && !running) start(goal);
});

el('continueBtn').addEventListener('click', () => {
  if (resumable && !running) start(resumable.goal, resumable);
});

// Ctrl+Enter / Cmd+Enter runs the task.
el('goal').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    el('taskForm').requestSubmit();
  }
});

el('stopBtn').addEventListener('click', () => {
  running = false;
  if (abortController) abortController.abort();
  setStatus('Stopping…', false);
});

el('testBtn').addEventListener('click', async () => {
  const out = el('testResult');
  const cfg = readSettings();
  out.className = 'test-result';
  out.textContent = 'Testing…';
  try {
    const url = serverUrl(cfg.endpoint, '/health');
    const res = await fetch(url);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error ?? `${url} returned ${res.status}`);
    const served = (data.vllm_models ?? []).join(', ') || '(nothing)';
    out.className = data.ok ? 'test-result ok' : 'test-result bad';
    out.textContent = data.ok
      ? `Reachable. Serving: ${served}`
      : `Agent server is up, but vLLM serves ${served} - not "${data.config?.model_name}".`;
  } catch (err) {
    out.className = 'test-result bad';
    out.textContent = err.message;
  }
  saveSettings();
});

el('resizeBtn').addEventListener('click', () => resizeToModelViewport().catch(() => {}));

el('resetBtn').addEventListener('click', async () => {
  if (running) {
    running = false;
    if (abortController) abortController.abort();
  }
  await detachAll();
  resumable = null;
  el('continueBtn').disabled = true;
  el('steps').replaceChildren();
  el('empty').style.display = '';
  el('goal').value = '';
  el('testResult').textContent = '';
  el('testResult').className = 'test-result';
  setStatus('', false);
  el('runBtn').disabled = false;
  el('stopBtn').disabled = true;
  el('goal').focus();
});

for (const id of Object.keys(DEFAULTS)) el(id).addEventListener('change', saveSettings);
el('endpoint').addEventListener('input', updateEndpointPeek);

chrome.tabs.onActivated.addListener(() => { if (!running) refreshViewport(); });
chrome.tabs.onUpdated.addListener(() => { if (!running) refreshViewport(); });

loadTerms();
loadSettings().then(refreshViewport);
