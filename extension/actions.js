// Executes agent actions in a tab over the Chrome DevTools Protocol (CDP).
// CDP input events are trusted, so pages handle them like real user input.

const BUTTON_MASK = { left: 1, right: 2, middle: 4 };

// "ControlOrMeta" means Meta on macOS and Control elsewhere.
const IS_MAC = navigator.userAgent.includes('Mac');

function resolveModifier(name) {
  if (name === 'ControlOrMeta') return IS_MAC ? 'Meta' : 'Control';
  return name;
}

// On macOS, Meta shortcuts need the editing command named explicitly.
const MAC_EDITING_COMMANDS = { a: 'selectAll', c: 'copy', v: 'paste', x: 'cut' };

const MODIFIER_BITS = { Alt: 1, Control: 2, Meta: 4, Shift: 8 };

// Key names (as in "Control+a" or "Shift+Tab") mapped to CDP key event fields.
const NAMED_KEYS = {
  Enter: { windowsVirtualKeyCode: 13, code: 'Enter', key: 'Enter', text: '\r' },
  Escape: { windowsVirtualKeyCode: 27, code: 'Escape', key: 'Escape' },
  Backspace: { windowsVirtualKeyCode: 8, code: 'Backspace', key: 'Backspace' },
  Tab: { windowsVirtualKeyCode: 9, code: 'Tab', key: 'Tab' },
  Delete: { windowsVirtualKeyCode: 46, code: 'Delete', key: 'Delete' },
  Insert: { windowsVirtualKeyCode: 45, code: 'Insert', key: 'Insert' },
  Home: { windowsVirtualKeyCode: 36, code: 'Home', key: 'Home' },
  End: { windowsVirtualKeyCode: 35, code: 'End', key: 'End' },
  PageUp: { windowsVirtualKeyCode: 33, code: 'PageUp', key: 'PageUp' },
  PageDown: { windowsVirtualKeyCode: 34, code: 'PageDown', key: 'PageDown' },
  ArrowUp: { windowsVirtualKeyCode: 38, code: 'ArrowUp', key: 'ArrowUp' },
  ArrowDown: { windowsVirtualKeyCode: 40, code: 'ArrowDown', key: 'ArrowDown' },
  ArrowLeft: { windowsVirtualKeyCode: 37, code: 'ArrowLeft', key: 'ArrowLeft' },
  ArrowRight: { windowsVirtualKeyCode: 39, code: 'ArrowRight', key: 'ArrowRight' },
  CapsLock: { windowsVirtualKeyCode: 20, code: 'CapsLock', key: 'CapsLock' },
  ' ': { windowsVirtualKeyCode: 32, code: 'Space', key: ' ', text: ' ' },
  Backslash: { windowsVirtualKeyCode: 220, code: 'Backslash', key: '\\', text: '\\' },
  Divide: { windowsVirtualKeyCode: 111, code: 'NumpadDivide', key: '/', text: '/' },
  Control: { windowsVirtualKeyCode: 17, code: 'ControlLeft', key: 'Control' },
  Shift: { windowsVirtualKeyCode: 16, code: 'ShiftLeft', key: 'Shift' },
  Alt: { windowsVirtualKeyCode: 18, code: 'AltLeft', key: 'Alt' },
  Meta: { windowsVirtualKeyCode: 91, code: 'MetaLeft', key: 'Meta' },
};

function keyDescriptor(name) {
  if (NAMED_KEYS[name]) return { ...NAMED_KEYS[name] };
  if (/^F\d{1,2}$/.test(name)) {
    const n = Number(name.slice(1));
    return { windowsVirtualKeyCode: 111 + n, code: name, key: name };
  }
  if (name.length === 1) {
    const upper = name.toUpperCase();
    const isAlpha = upper >= 'A' && upper <= 'Z';
    const isDigit = name >= '0' && name <= '9';
    return {
      windowsVirtualKeyCode: upper.charCodeAt(0),
      code: isAlpha ? `Key${upper}` : isDigit ? `Digit${name}` : undefined,
      key: name,
      text: name,
    };
  }
  return { windowsVirtualKeyCode: 0, code: name, key: name };
}

// Tabs the debugger is attached to. Chrome detaches when the user dismisses the
// debugging banner; the next action re-attaches.
const attached = new Set();
chrome.debugger.onDetach.addListener(({ tabId }) => attached.delete(tabId));

export async function attach(tabId) {
  if (attached.has(tabId)) return;
  await chrome.debugger.attach({ tabId }, '1.3');
  attached.add(tabId);
}

export async function detachAll() {
  for (const tabId of [...attached]) {
    try { await chrome.debugger.detach({ tabId }); } catch { /* tab already gone */ }
    attached.delete(tabId);
  }
}

function send(tabId, method, params = {}) {
  return chrome.debugger.sendCommand({ tabId }, method, params);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function mouseClick(tabId, x, y, button, clickType) {
  const buttons = BUTTON_MASK[button] ?? 1;
  const counts = { single: 1, double: 2, triple: 3 }[clickType] ?? 1;
  await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons: 0 });
  for (let i = 1; i <= counts; i += 1) {
    await send(tabId, 'Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button, buttons, clickCount: i });
    await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button, buttons: 0, clickCount: i });
  }
}

async function pressKey(tabId, chord) {
  const parts = String(chord).split('+').filter((p) => p !== '');
  // A trailing "+" is the plus key itself.
  if (parts.length === 0) parts.push('+');
  const keyName = parts[parts.length - 1];
  const modifierNames = parts.slice(0, -1).map(resolveModifier);
  let modifiers = 0;
  for (const m of modifierNames) modifiers |= MODIFIER_BITS[m] ?? 0;

  const def = keyDescriptor(keyName);
  // A key pressed with modifiers inserts no text.
  if (modifiers !== 0) delete def.text;
  const base = { ...def, modifiers, nativeVirtualKeyCode: def.windowsVirtualKeyCode };

  const command = MAC_EDITING_COMMANDS[String(keyName).toLowerCase()];
  if (IS_MAC && modifierNames.includes('Meta') && command) {
    base.commands = [command];
  }

  for (const m of modifierNames) {
    const md = keyDescriptor(m);
    await send(tabId, 'Input.dispatchKeyEvent', {
      type: 'rawKeyDown', key: md.key, code: md.code,
      windowsVirtualKeyCode: md.windowsVirtualKeyCode,
      nativeVirtualKeyCode: md.windowsVirtualKeyCode, modifiers,
    });
  }
  await send(tabId, 'Input.dispatchKeyEvent', { type: base.text ? 'keyDown' : 'rawKeyDown', ...base });
  await send(tabId, 'Input.dispatchKeyEvent', { ...base, type: 'keyUp', text: undefined, commands: undefined });
  for (const m of [...modifierNames].reverse()) {
    const md = keyDescriptor(m);
    await send(tabId, 'Input.dispatchKeyEvent', {
      type: 'keyUp', key: md.key, code: md.code,
      windowsVirtualKeyCode: md.windowsVirtualKeyCode,
      nativeVirtualKeyCode: md.windowsVirtualKeyCode, modifiers: 0,
    });
  }
}

/**
 * Briefly highlights where the agent is about to act. The overlay ignores
 * pointer events and removes itself before the next screenshot.
 */
export async function showPointPreview(tabId, points, ms) {
  if (!points.length || ms <= 0) return;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      args: [points, ms],
      func: (pts, duration) => {
        const ID = '__molmoweb_preview__';
        document.getElementById(ID)?.remove();

        const root = document.createElement('div');
        root.id = ID;
        root.style.cssText = 'position:fixed;inset:0;z-index:2147483647;pointer-events:none;';

        const style = document.createElement('style');
        style.textContent = `
          @keyframes __mw_pulse {
            0%   { transform: translate(-50%, -50%) scale(0.35); opacity: 0; }
            35%  { transform: translate(-50%, -50%) scale(1);    opacity: 1; }
            100% { transform: translate(-50%, -50%) scale(1.12); opacity: 0.85; }
          }
          @keyframes __mw_ring {
            0%   { transform: translate(-50%, -50%) scale(0.4); opacity: 0.9; }
            100% { transform: translate(-50%, -50%) scale(2.1); opacity: 0; }
          }`;
        root.appendChild(style);

        if (pts.length === 2) {
          const [a, b] = pts;
          const line = document.createElement('div');
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          line.style.cssText = `position:fixed;left:${a.x}px;top:${a.y}px;width:${Math.hypot(dx, dy)}px;`
            + `height:3px;background:linear-gradient(90deg,rgba(240,82,156,0.25),rgba(240,82,156,0.85));`
            + `transform-origin:0 50%;transform:rotate(${Math.atan2(dy, dx)}rad);border-radius:2px;`;
          root.appendChild(line);
        }

        for (const p of pts) {
          const ring = document.createElement('div');
          ring.style.cssText = `position:fixed;left:${p.x}px;top:${p.y}px;width:72px;height:72px;`
            + `border-radius:50%;border:3px solid rgba(240,82,156,0.75);`
            + `animation:__mw_ring ${duration}ms ease-out forwards;`;
          const blob = document.createElement('div');
          blob.style.cssText = `position:fixed;left:${p.x}px;top:${p.y}px;width:44px;height:44px;`
            + `border-radius:50%;background:rgba(240,82,156,0.32);`
            + `box-shadow:0 0 0 2px rgba(240,82,156,0.85), 0 0 18px 6px rgba(240,82,156,0.35);`
            + `animation:__mw_pulse ${Math.round(duration * 0.6)}ms ease-out forwards;`;
          const dot = document.createElement('div');
          dot.style.cssText = `position:fixed;left:${p.x}px;top:${p.y}px;width:8px;height:8px;`
            + `border-radius:50%;background:#f0529c;transform:translate(-50%,-50%);`;
          root.append(ring, blob, dot);
        }

        document.documentElement.appendChild(root);
        setTimeout(() => document.getElementById(ID)?.remove(), duration);
      },
    });
  } catch {
    // Some pages (chrome://, the Web Store, PDFs) block injection; skip the preview.
  }
}

/** Points to highlight for an action, in viewport pixels. */
export function previewPoints(r) {
  if (r.kind === 'mouse_click' || r.kind === 'mouse_move') return [{ x: r.x, y: r.y }];
  if (r.kind === 'drag_and_drop') return [{ x: r.fromX, y: r.fromY }, { x: r.toX, y: r.toY }];
  return [];
}

/**
 * Executes one action. `pages` lists the run's tabs, oldest first.
 * Returns { terminal, tabId, answer?, question?, note? }; terminal ends the run.
 */
export async function execute(tabId, r, viewport, pages = [tabId]) {
  switch (r.kind) {
    case 'mouse_click':
      await attach(tabId);
      await mouseClick(tabId, r.x, r.y, r.button, r.clickType);
      return { terminal: false, tabId };

    case 'mouse_move':
      await attach(tabId);
      await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x: r.x, y: r.y, button: 'none', buttons: 0 });
      return { terminal: false, tabId };

    case 'drag_and_drop':
      await attach(tabId);
      await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x: r.fromX, y: r.fromY, button: 'none', buttons: 0 });
      await send(tabId, 'Input.dispatchMouseEvent', { type: 'mousePressed', x: r.fromX, y: r.fromY, button: 'left', buttons: 1, clickCount: 1 });
      await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x: r.toX, y: r.toY, button: 'left', buttons: 1 });
      await send(tabId, 'Input.dispatchMouseEvent', { type: 'mouseReleased', x: r.toX, y: r.toY, button: 'left', buttons: 0, clickCount: 1 });
      return { terminal: false, tabId };

    case 'scroll':
      await attach(tabId);
      await send(tabId, 'Input.dispatchMouseEvent', {
        type: 'mouseWheel',
        x: Math.floor(viewport.width / 2),
        y: Math.floor(viewport.height / 2),
        deltaX: r.deltaX,
        deltaY: r.deltaY,
      });
      return { terminal: false, tabId };

    case 'type':
      await attach(tabId);
      await send(tabId, 'Input.insertText', { text: r.text });
      return { terminal: false, tabId };

    case 'keypress':
      await attach(tabId);
      await pressKey(tabId, r.key);
      return { terminal: false, tabId };

    case 'goto':
      await chrome.tabs.update(tabId, { url: r.url });
      return { terminal: false, tabId };

    case 'browser_nav': {
      if (r.navType === 'go_back') {
        await chrome.tabs.goBack(tabId).catch(() => {});
        return { terminal: false, tabId };
      }
      if (r.navType === 'new_tab') {
        const tab = await chrome.tabs.create({ url: 'about:blank', active: true });
        if (!pages.includes(tab.id)) pages.push(tab.id);
        return { terminal: false, tabId: tab.id };
      }
      // tab_focus: switch to one of the run's tabs; out-of-range does nothing.
      if (r.index >= 0 && r.index < pages.length) {
        const target = pages[r.index];
        await chrome.tabs.update(target, { active: true });
        return { terminal: false, tabId: target };
      }
      return { terminal: false, tabId };
    }

    case 'noop':
      await sleep(5000);
      return { terminal: false, tabId };

    case 'memorize_fact':
      return { terminal: false, tabId, note: r.fact };

    case 'answer':
      return { terminal: true, answer: r.msg, tabId };

    case 'ask_user_question':
      return { terminal: true, question: r.question, tabId };

    // Not terminal: the agent sees the reason and tries again.
    case 'report_infeasible':
      return { terminal: false, tabId };

    default:
      throw new Error(`Unknown action kind: ${r.kind}`);
  }
}
