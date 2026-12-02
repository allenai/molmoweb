// Site allowlist, loaded from allowed_sites.txt. Hostnames match exactly after
// stripping "www."; subdomains must be listed separately.

function stripWww(host) {
  while (host.startsWith('www.')) host = host.slice(4);
  return host;
}

const text = await (await fetch(chrome.runtime.getURL('allowed_sites.txt'))).text();
const ALLOWED_HOSTS = new Set(
  text.split('\n')
    .map((line) => line.replace(/#.*/, '').trim().toLowerCase())
    .filter(Boolean)
    .map(stripWww),
);

/** Blank pages and URLs without a host are allowed; unparseable URLs are not. */
export function isUrlAllowed(url) {
  if (!url || url === 'about:blank' || url === 'about:newtab') return true;
  let host;
  try { host = new URL(url).hostname; } catch { return false; }
  if (!host) return true;
  return ALLOWED_HOSTS.has(stripWww(host));
}
