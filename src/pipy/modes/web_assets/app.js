// pipy web UI: chat, file explorer, CodeMirror editor and review of the agent's edits.
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const basename = (p) => String(p).split(/[\\/]/).filter(Boolean).pop() || String(p);

// ===================================================================== server access
let TOKEN = sessionStorage.getItem("pipy-token") || "";
const hashTok = new URLSearchParams(location.hash.slice(1)).get("token");
if (hashTok) { TOKEN = hashTok; sessionStorage.setItem("pipy-token", hashTok); history.replaceState(null, "", location.pathname); }

async function request(path, body) {
  const opts = { headers: { "X-Pipy-Token": TOKEN } };
  if (body !== undefined) { opts.method = "POST"; opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  if (res.status === 403) { $("locked").style.display = "grid"; throw new Error("forbidden"); }
  const data = await res.json().catch(() => ({}));
  return { res, data };
}
async function api(path, body) {
  const { res, data } = await request(path, body);
  if (!res.ok) { const e = new Error(data.error || res.statusText); e.status = res.status; e.data = data; throw e; }
  return data;
}
const q = (params) => "?" + new URLSearchParams(params).toString();

// ===================================================================== markdown (escape first, safe subset)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s);
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, t, u) => `<a href="${u}" target="_blank" rel="noopener noreferrer">${t}</a>`);
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, (_, p, u) => `${p}<a href="${u}" target="_blank" rel="noopener noreferrer">${u}</a>`);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/__([^_]+)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\s][^*]*?)\*/g, "$1<em>$2</em>").replace(/~~([^~]+)~~/g, "<del>$1</del>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${esc(codes[+i])}</code>`);
}
function codeBlock(code, lang) {
  return `<div class="codeblock">${lang ? `<span class="lang">${esc(lang)}</span>` : ""}<button class="copy">Copy</button><pre><code>${esc(code)}</code></pre></div>`;
}
function md(src) {
  const lines = String(src || "").replace(/\r\n/g, "\n").split("\n");
  let out = "", i = 0, para = [];
  const flush = () => { if (para.length) { out += `<p>${inline(para.join("\n")).replace(/\n/g, "<br>")}</p>`; para = []; } };
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/);
    if (fence) {
      flush(); const body = []; i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++]);
      i++; out += codeBlock(body.join("\n"), fence[2]); continue;
    }
    const h = line.match(/^(#{1,4})\s+(.*)/);
    if (h) { flush(); out += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`; i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out += "<hr>"; i++; continue; }
    if (/^\s*>/.test(line)) {
      flush(); const qt = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) qt.push(lines[i++].replace(/^\s*>\s?/, ""));
      out += `<blockquote>${md(qt.join("\n"))}</blockquote>`; continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      flush();
      const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let t = "<table><thead><tr>" + cells(line).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) t += "<tr>" + cells(lines[i++]).map((c) => `<td>${c}</td>`).join("") + "</tr>";
      out += t + "</tbody></table>"; continue;
    }
    const li = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)/);
    if (li) {
      flush(); const ordered = /\d/.test(li[2]); const items = [];
      while (i < lines.length) {
        const m = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)/);
        if (m && m[1].length <= li[1].length + 1) { items.push(m[3]); i++; }
        else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) { items[items.length - 1] += "\n" + lines[i].trim(); i++; }
        else break;
      }
      const tag = ordered ? "ol" : "ul";
      out += `<${tag}>` + items.map((t) => `<li>${inline(t).replace(/\n/g, "<br>")}</li>`).join("") + `</${tag}>`; continue;
    }
    if (!line.trim()) { flush(); i++; continue; }
    para.push(line); i++;
  }
  flush();
  return out;
}

// ===================================================================== tool cards
const ICONS = { bash: "$", read: "R", write: "W", edit: "E", grep: "G", find: "F", ls: "L" };
function describe(name, a) {
  a = a || {};
  switch (name) {
    case "bash": return `$ ${a.command || ""}`;
    case "read": return `read ${a.path || ""}${a.offset || a.limit ? ` [${a.offset || 1}:${a.limit || ""}]` : ""}`;
    case "edit": { const n = (a.edits || []).length + (a.oldText != null ? 1 : 0); return `edit ${a.path || ""} (${n} change${n === 1 ? "" : "s"})`; }
    case "write": return `write ${a.path || ""} (${String(a.content || "").split("\n").length} lines)`;
    case "grep": return `grep "${a.pattern || ""}" in ${a.path || "."}`;
    case "find": return `find ${a.pattern || ""} in ${a.path || "."}`;
    case "ls": return `ls ${a.path || "."}`;
    default: return `${name} ${JSON.stringify(a)}`;
  }
}
function diffHtml(oldT, newT) {
  const a = String(oldT).split("\n"), b = String(newT).split("\n");
  let p = 0; while (p < a.length && p < b.length && a[p] === b[p]) p++;
  let s = 0; while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s++;
  const row = (cls, sign, t) => `<div class="${cls}">${sign} ${esc(t)}</div>`;
  let h = "";
  if (p > 2) h += `<div class="gap">… ${p - 2} unchanged line${p - 2 === 1 ? "" : "s"}</div>`;
  a.slice(Math.max(0, p - 2), p).forEach((t) => (h += row("c", " ", t)));
  a.slice(p, a.length - s).forEach((t) => (h += row("d", "-", t)));
  b.slice(p, b.length - s).forEach((t) => (h += row("a", "+", t)));
  a.slice(a.length - s, a.length - s + 2).forEach((t) => (h += row("c", " ", t)));
  if (s > 2) h += `<div class="gap">… ${s - 2} unchanged line${s - 2 === 1 ? "" : "s"}</div>`;
  return `<div class="diff">${h}</div>`;
}
function toolInput(name, a) {
  a = a || {};
  if (name === "edit") {
    const items = [...(Array.isArray(a.edits) ? a.edits : []), ...(a.oldText != null ? [{ oldText: a.oldText, newText: a.newText }] : [])];
    if (items.length) return items.map((e) => diffHtml(e.oldText || "", e.newText || "")).join("");
  }
  if (name === "write") {
    const lines = String(a.content || "").split("\n"), shown = lines.slice(0, 300);
    return `<div class="diff">${shown.map((t) => `<div class="a">+ ${esc(t)}</div>`).join("")}${lines.length > 300 ? `<div class="gap">… ${lines.length - 300} more lines</div>` : ""}</div>`;
  }
  return "";
}
const cards = new Map();
function toolCard(id, name, args) {
  if (cards.has(id)) return cards.get(id);
  const el = document.createElement("details");
  el.className = "tool";
  el.innerHTML = `<summary><span class="ico">${esc(ICONS[name] || "•")}</span><span class="desc"></span><span class="st"><span class="spin"></span></span><span class="chev">▶</span></summary><div class="body"><div class="in"></div><div class="out"></div></div>`;
  el.querySelector(".desc").textContent = describe(name, args);
  el.querySelector(".desc").title = describe(name, args);
  el.querySelector(".in").innerHTML = toolInput(name, args);
  const card = { el, name, args, started: Date.now() };
  cards.set(id, card);
  appendToTurn(el);
  return card;
}
function finishCard(id, name, result, isError, args) {
  const card = cards.get(id) || toolCard(id, name, args);
  const st = card.el.querySelector(".st");
  const secs = (Date.now() - card.started) / 1000;
  st.className = "st " + (isError ? "err" : "ok");
  st.textContent = (isError ? "✕ failed" : "✓") + (card.live && secs >= 1 ? ` ${secs.toFixed(1)}s` : "");
  const text = String(result || "");
  const fileTool = card.name === "edit" || card.name === "write";
  if ((!fileTool || isError) && text) card.el.querySelector(".out").innerHTML = `${card.el.querySelector(".in").innerHTML ? '<div class="label">Result</div>' : ""}<pre>${esc(text)}</pre>`;
  if (isError) { card.el.classList.add("err"); card.el.open = true; }
  if (fileTool && !isError && card.args?.path) {
    const b = document.createElement("button");
    b.className = "rvw"; b.textContent = "Review"; b.title = "Open this file's changes in the editor";
    b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); openReview(card.args.path); };
    st.before(b);
  }
  if (!text && !card.el.querySelector(".in").innerHTML) card.el.querySelector(".body").remove();
}

// ===================================================================== chat rendering
const log = $("log");
let turnEl = null, textEl = null, textBuf = "", renderPending = false;
function scrollDown(force) {
  const sc = $("scroll");
  if (force || sc.scrollHeight - sc.scrollTop - sc.clientHeight < 160) sc.scrollTop = sc.scrollHeight;
}
function showEmpty(show) { $("empty").style.display = show ? "block" : "none"; }
function addUser(text) {
  showEmpty(false);
  const d = document.createElement("div");
  d.className = "msg user";
  d.innerHTML = `<div class="who">You</div><div class="bubble"></div>`;
  const b = d.querySelector(".bubble");
  b.textContent = text;
  if (text.length > 700 || text.split("\n").length > 10) { b.classList.add("long"); b.onclick = () => b.classList.remove("long"); }
  log.appendChild(d); turnEl = null; textEl = null; scrollDown(true);
}
function ensureTurn() {
  if (!turnEl) {
    turnEl = document.createElement("div");
    turnEl.className = "msg assistant";
    turnEl.innerHTML = `<div class="who">pipy</div>`;
    log.appendChild(turnEl);
  }
  return turnEl;
}
function appendToTurn(node) { ensureTurn().appendChild(node); textEl = null; scrollDown(); }
function renderText(final) {
  renderPending = false;
  if (!textEl) return;
  textEl.innerHTML = md(textBuf);
  if (final) textEl.classList.remove("cursor");
  scrollDown();
}
function setText(text, final) {
  if (!text) { if (final && textEl) { textEl.classList.remove("cursor"); if (!textBuf) textEl.remove(); textEl = null; } return; }
  if (!textEl) { textEl = document.createElement("div"); textEl.className = "md cursor"; textBuf = ""; ensureTurn().appendChild(textEl); }
  textBuf = text;
  if (final) { renderText(true); textEl = null; }
  else if (!renderPending) { renderPending = true; requestAnimationFrame(() => renderText(false)); }
}
function renderCost(u) {
  const btn = $("costbtn");
  btn.hidden = !u || !u.calls;
  if (!u || !u.calls) return;
  btn.textContent = u.costText;
  btn.title = `This chat: ${u.text} (${u.calls} model call${u.calls === 1 ? "" : "s"}). Costs are estimates. Click for details.`;
}
$("costbtn").addEventListener("click", () => { if (running) return; input.value = "/usage"; submit(); });
function addUsage(run) {
  if (!run || !run.calls) return;
  const d = document.createElement("div");
  d.className = "usage"; d.textContent = run.text;
  (turnEl || log).appendChild(d); scrollDown();
}
function addNotice(text, level) {
  const d = document.createElement("div");
  d.className = "notice " + (level || ""); d.textContent = text;
  (turnEl || log).appendChild(d); scrollDown();
}
// A risky action waits for the user: Allow once / Always allow this kind / Deny.
const approvals = new Set();
function addApproval(ev) {
  const box = document.createElement("div");
  box.className = "approval";
  box.innerHTML = '<div class="ap-title"></div><pre class="ap-cmd"></pre><div class="ap-why"></div>' +
    '<div class="ap-btns"><button class="btn primary" data-d="yes">Allow once</button>' +
    '<button class="btn" data-d="always"></button><button class="btn danger" data-d="no">Deny</button></div>';
  const what = ev.tool === "bash" ? "command" : "action";
  box.querySelector(".ap-title").textContent = ev.title || "Allow this command?";
  box.querySelector(".ap-cmd").textContent = ev.command;
  box.querySelector(".ap-why").textContent = ev.explanation || `This command ${ev.reason}.`;
  box.querySelector('[data-d="always"]').textContent = `Always allow “${ev.rule}”`;
  box.querySelector('[data-d="always"]').title = "Allow this kind of action until pipy exits (/confirm reset undoes it)";
  const btns = box.querySelector(".ap-btns");
  const settle = (cls, text) => { approvals.delete(box); box.classList.add(cls); btns.textContent = text; };
  box.expire = () => settle("denied", `Not answered: the run stopped, so the ${what} did not happen.`);
  const answer = async (decision) => {
    btns.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      const r = await api("/api/approve", { id: ev.id, decision });
      if (!r.ok) settle("denied", "This request is no longer waiting.");
      else if (decision === "no") settle("denied", `Denied. The ${what} did not happen.`);
      else settle("allowed", decision === "always" ? `Allowed “${ev.rule}” until pipy exits.` : "Allowed once.");
    } catch (e) {
      btns.querySelectorAll("button").forEach((b) => { b.disabled = false; });
      toast(e.message);
    }
  };
  btns.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => answer(b.dataset.d)));
  approvals.add(box);
  ensureTurn().appendChild(box); scrollDown();
  toast("pipy is waiting for your approval");
}
function expireApprovals() { [...approvals].forEach((box) => box.expire()); }

function addError(text) {
  const d = document.createElement("div"); d.className = "errbox"; d.textContent = text;
  ensureTurn().appendChild(d); scrollDown();
}
function addCommandOutput(text) {
  showEmpty(false);
  const d = document.createElement("div"); d.className = "cmdout"; d.textContent = text;
  log.appendChild(d); turnEl = null; scrollDown(true);
}
function renderHistory(items) {
  log.innerHTML = ""; cards.clear(); turnEl = null; textEl = null;
  const results = new Map(items.filter((m) => m.role === "tool").map((m) => [m.callId, m]));
  for (const m of items) {
    if (m.role === "user") addUser(m.text);
    else if (m.role === "notice") addNotice(m.text);
    else if (m.role === "assistant") {
      if (m.text) setText(m.text, true);
      for (const c of m.toolCalls || []) {
        toolCard(c.id, c.name, c.args);
        const r = results.get(c.id);
        finishCard(c.id, c.name, r ? r.result : "(no result: the run was interrupted)", r ? r.isError : true, c.args);
      }
    }
  }
  showEmpty(!items.length);
  scrollDown(true);
}

// ===================================================================== state, sessions
let state = null, models = null, running = false, runStarted = 0, runTimer = null;
const fmtK = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "k" : String(n));
const where = (provider) => (["ollama", "lmstudio", "llamacpp", "vllm"].includes(provider) ? "local" : (models?.providers?.[provider]?.where || "cloud"));

function applyState(s) {
  const folderChanged = state && state.cwd !== s.cwd;
  state = s;
  $("ver").textContent = "v" + s.version;
  $("foldername").textContent = s.rootName; $("folderbtn").title = `${s.cwd}\nOpen another folder (Ctrl+O)`;
  $("treetitle").textContent = s.rootName; $("treetitle").title = s.cwd;
  document.title = `${s.rootName} · pipy`;
  $("mname").textContent = s.model;
  const w = where(s.provider);
  $("mbadge").className = "badge " + w; $("mbadge").textContent = w;
  $("chattitle").textContent = s.session.name || "Chat";
  if (s.contextTokens != null) {
    const pct = Math.min(100, (100 * s.contextTokens) / s.contextWindow);
    $("ctxbar").style.width = pct + "%";
    $("ctxbar").style.background = pct > 85 ? "var(--err)" : pct > 65 ? "var(--warn)" : "var(--accent)";
    $("ctxt").textContent = `${fmtK(s.contextTokens)} / ${fmtK(s.contextWindow)}`;
  }
  renderCost(s.usage);
  if (!running) setStatus(s.modelError ? `⚠ ${s.modelError}` : `${s.tools.length} tools · ${s.session.saved ? "saved chat" : "not saved"}`, !!s.modelError);
  renderEmpty();
  renderTrust();
  renderSandbox();
  if (folderChanged) loadTree();
}
function renderSandbox() {
  const sb = state.sandbox, btn = $("sandboxbtn");
  btn.classList.toggle("on", !!sb);
  $("sandboxtext").textContent = sb ? "Sandbox" : "No sandbox";
  btn.title = sb
    ? `Shell commands run in a Docker container (${sb.image}, network ${sb.network === "none" ? "off" : "on"}) that sees only this folder` +
      (sb.hidden.length ? `. Hidden from it: ${sb.hidden.join(", ")}` : "") + ". Click to turn it off."
    : "Shell commands run directly on this computer. Click to run them in a Docker container instead.";
}
$("sandboxbtn").addEventListener("click", async () => {
  const on = !state.sandbox;
  if (!on && !confirm("Turn the sandbox off? Shell commands will then run directly on this computer.")) return;
  if (on) toast("Starting the Docker sandbox…", 4000);
  try {
    const r = await api("/api/sandbox", { on });
    applyState(r.state);
    toast(r.message, 7000);
  } catch (e) { toast(e.message); }
});
function renderTrust() {
  const files = state.untrusted || [];
  $("trustbar").hidden = !files.length;
  const list = $("trustfiles"); list.textContent = "";
  files.slice(0, 6).forEach((name, i) => {
    if (i) list.append(", ");
    const code = document.createElement("code"); code.textContent = name; list.append(code);
  });
  if (files.length > 6) list.append(` and ${files.length - 6} more`);
}
$("trustbtn").addEventListener("click", async () => {
  if (running) return toast("Wait for the agent to finish first");
  const names = (state.untrusted || []).join("\n  ");
  if (!confirm(`Trust ${state.cwd}?\n\npipy will use:\n  ${names}\n\nThe model follows AGENTS.md, and .pipy/settings.json and .env can change settings, API endpoints and the environment of every command. Only trust folders whose files you wrote or checked.`)) return;
  try {
    const r = await api("/api/trust", { trust: true });
    applyState(r.state);
    toast(r.message, 6000);
  } catch (e) { toast(e.message); }
});
function renderEmpty() {
  if (!state) return;
  const ctx = state.contextFiles.length ? ` · reads ${state.contextFiles.join(", ")}` : "";
  const ideas = ["Explain how this project is structured", "Find TODOs and summarise them", "Run the tests and fix any failures", "Review the most recently changed file"];
  $("empty").innerHTML = `<h1>What should we work on?</h1><p>In <b>${esc(state.rootName)}</b> with ${esc(state.model)}${esc(ctx)}</p><div class="chips">${ideas.map((t) => `<button class="chip">${esc(t)}</button>`).join("")}</div>`;
  $("empty").querySelectorAll(".chip").forEach((c) => (c.onclick = () => { input.value = c.textContent; autoGrow(); input.focus(); updateSend(); }));
}
function setStatus(text, warn) {
  $("status").innerHTML = "";
  if (running) $("status").insertAdjacentHTML("afterbegin", '<span class="spin"></span>');
  const span = document.createElement("span"); span.textContent = text;
  if (warn) span.style.color = "var(--warn)";
  $("status").appendChild(span);
}
async function refreshSessions() {
  const list = await api("/api/sessions");
  const nav = $("sessions"); nav.innerHTML = "";
  if (!list.length) nav.innerHTML = `<div style="padding:8px 10px;color:var(--faint);font-size:12.5px">No saved chats in this folder yet.</div>`;
  for (const s of list) {
    const row = document.createElement("div");
    row.className = "srow" + (s.current ? " cur" : "");
    const b = document.createElement("button");
    b.className = "sess";
    const when = new Date(s.modified);
    b.innerHTML = `<div class="t"></div><div class="m">${when.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${when.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })} · ${s.messages} msgs</div>`;
    b.querySelector(".t").textContent = s.title; b.title = s.title;
    b.onclick = () => openSession(s.id);
    row.appendChild(b);
    if (s.messages) row.appendChild(deleteButton(s));
    nav.appendChild(row);
  }
}
const TRASH = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><path d="M2.5 4.5h11M6.5 4.5V3a1 1 0 0 1 1-1h1a1 1 0 0 1 1 1v1.5M4 4.5l.7 8.6a1 1 0 0 0 1 .9h4.6a1 1 0 0 0 1-.9l.7-8.6M6.8 7v4.5M9.2 7v4.5"/></svg>';
function deleteButton(s) {
  // First click arms the button ("Delete?"); a second click within 4 s deletes.
  const del = document.createElement("button");
  del.className = "del"; del.innerHTML = TRASH;
  del.title = "Delete this chat"; del.setAttribute("aria-label", `Delete chat: ${s.title}`);
  let timer = null;
  const disarm = () => { clearTimeout(timer); del.classList.remove("armed"); del.innerHTML = TRASH; };
  del.onclick = async (e) => {
    e.stopPropagation();
    if (!del.classList.contains("armed")) {
      del.classList.add("armed"); del.textContent = "Delete?";
      timer = setTimeout(disarm, 4000);
      return;
    }
    disarm();
    try {
      const r = await api("/api/session/delete", { id: s.id });
      if (r.wasCurrent) renderHistory([]);
      applyState(r.state); await refreshSessions(); toast("Chat deleted");
    } catch (err) { toast(err.message, 4000); }
  };
  del.onblur = disarm;
  return del;
}
async function openSession(id) {
  if (running) return toast("Stop the agent first");
  try { const r = await api("/api/session/open", { id }); applyState(r.state); renderHistory(r.history); refreshSessions(); }
  catch (e) { toast(e.message); }
}
async function newSession() {
  if (running) return toast("Stop the agent first");
  const r = await api("/api/session/new", {}); applyState(r.state); renderHistory([]); refreshSessions(); input.focus();
}

// ===================================================================== running a prompt
const input = $("input"), send = $("send");
const SEND_ICON = '<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 2.5 3 7.6l1.1 1.1L7.2 5.6V14h1.6V5.6l3.1 3.1L13 7.6z"/></svg>';
const STOP_ICON = '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true"><rect width="12" height="12" rx="2"/></svg>';
function updateSend() {
  send.disabled = !running && !input.value.trim() && !refs.length;
  send.classList.toggle("stop", running);
  send.title = running ? "Stop (Esc)" : "Send (Enter)";
  send.innerHTML = running ? STOP_ICON : SEND_ICON;
}
function setRunning(on) {
  running = on; updateSend();
  clearInterval(runTimer);
  if (on) {
    runStarted = Date.now();
    const tick = () => setStatus(approvals.size ? "Waiting for your approval…"
      : `Working… ${Math.round((Date.now() - runStarted) / 1000)}s`, approvals.size > 0);
    tick(); runTimer = setInterval(tick, 1000);
  } else {
    expireApprovals();
    if (state) applyState(state);
  }
}
async function stop() { if (running) { setStatus("Stopping after the current step…"); await api("/api/abort", {}).catch(() => {}); } }

function handleEvent(ev) {
  switch (ev.type) {
    case "text_delta": setText((textEl ? textBuf : "") + ev.text, false); break;
    case "assistant_message": setText(ev.text || "", true); break;
    case "tool_start": { const c = toolCard(ev.callId, ev.name, ev.args); c.live = true; c.started = Date.now(); break; }
    case "tool_end": {
      finishCard(ev.callId, ev.name, ev.result, ev.isError);
      const card = cards.get(ev.callId);
      if (!ev.isError && card && (ev.name === "edit" || ev.name === "write")) agentEdited(card.args?.path);
      if (["edit", "write", "bash"].includes(ev.name)) scheduleTreeRefresh();
      break;
    }
    case "notice": addNotice(ev.text, ev.level === "error" ? "error" : "warn"); break;
    case "approval": addApproval(ev); break;
    case "usage": addUsage(ev.run); renderCost(ev.session); break;
    case "agent_end":
      setText("", true);
      expireApprovals();
      if (ev.reason === "error") addError(ev.error || "Something went wrong.");
      else if (ev.reason === "aborted") addNotice("Stopped.", "warn");
      else if (ev.reason === "max_turns") addNotice("Stopped: reached the turn limit (maxTurns). Send another message to continue.", "warn");
      break;
    case "command":
      if (ev.cleared) renderHistory([]);
      if (ev.output) addCommandOutput(ev.output);
      if (ev.prefill) { input.value = ev.prefill; autoGrow(); updateSend(); }
      if (ev.cleared || ev.quit) refreshSessions();
      if (ev.quit) toast("Close this tab and press Ctrl+C in the terminal to stop pipy.");
      break;
    case "state": applyState(ev.state); break;
  }
}

function composeMessage(text) {
  if (!refs.length) return text;
  const parts = refs.map((r) => r.text != null
    ? `From \`${r.rel}\` (lines ${r.from}-${r.to}):\n\`\`\`${r.lang}\n${r.text}\n\`\`\``
    : `File: \`${r.rel}\``);
  return [text || "Look at this:", ...parts].join("\n\n");
}
async function submit() {
  if (running) return stop();
  const typed = input.value.trim();
  if (!typed && !refs.length) return;
  hideSlash();
  const text = composeMessage(typed);
  input.value = ""; autoGrow(); refs = []; renderRefs();
  const isCommand = text.startsWith("/") && state && state.commands.some((c) => text.slice(1).split(" ")[0] === c.name);
  if (!isCommand) addUser(text);
  setRunning(true);
  try {
    const res = await fetch("/api/prompt", { method: "POST", headers: { "X-Pipy-Token": TOKEN, "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (!res.ok) { const d = await res.json().catch(() => ({})); throw new Error(d.error || res.statusText); }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (line.trim()) { try { handleEvent(JSON.parse(line)); } catch (e) { console.error(e, line); } }
      }
    }
  } catch (e) {
    addError(e.message === "Failed to fetch" ? "Lost connection to pipy. Is it still running in the terminal?" : e.message);
  } finally {
    setText("", true);
    setRunning(false);
    refreshSessions().catch(() => {});
    afterRun();
    input.focus();
  }
}

// ===================================================================== composer: autogrow, slash menu, references
function autoGrow() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 240) + "px"; }
let slashItems = [], slashSel = 0;
function slashOptions() {
  if (!state) return [];
  return [
    ...state.commands.map((c) => ({ name: c.name, help: c.help })),
    ...state.templates.map((t) => ({ name: t.name, help: t.help || "prompt template" })),
    ...state.skills.map((s) => ({ name: "skill:" + s.name, help: s.help })),
  ];
}
function updateSlash() {
  const m = input.value.match(/^\/(\S*)$/);
  if (!m) return hideSlash();
  const qy = m[1].toLowerCase();
  slashItems = slashOptions().filter((o) => o.name.toLowerCase().startsWith(qy)).slice(0, 30);
  if (!slashItems.length) return hideSlash();
  slashSel = Math.min(slashSel, slashItems.length - 1);
  const box = $("slash");
  box.innerHTML = slashItems.map((o, i) => `<div class="it${i === slashSel ? " sel" : ""}" data-i="${i}"><b>/${esc(o.name)}</b><span>${esc(o.help || "")}</span></div>`).join("");
  box.style.display = "block";
  box.querySelectorAll(".it").forEach((el) => (el.onmousedown = (e) => { e.preventDefault(); pickSlash(+el.dataset.i); }));
  box.querySelector(".sel")?.scrollIntoView({ block: "nearest" });
}
function hideSlash() { $("slash").style.display = "none"; slashItems = []; slashSel = 0; }
function pickSlash(i) { input.value = "/" + slashItems[i].name + " "; hideSlash(); autoGrow(); updateSend(); input.focus(); }
input.addEventListener("input", () => { autoGrow(); updateSend(); updateSlash(); });
input.addEventListener("keydown", (e) => {
  if (slashItems.length) {
    if (e.key === "ArrowDown") { slashSel = (slashSel + 1) % slashItems.length; updateSlash(); e.preventDefault(); return; }
    if (e.key === "ArrowUp") { slashSel = (slashSel - 1 + slashItems.length) % slashItems.length; updateSlash(); e.preventDefault(); return; }
    if (e.key === "Tab") { pickSlash(slashSel); e.preventDefault(); return; }
    if (e.key === "Enter" && !e.shiftKey && input.value.trim() !== "/" + slashItems[slashSel].name) { pickSlash(slashSel); e.preventDefault(); return; }
    if (e.key === "Escape") { hideSlash(); e.preventDefault(); return; }
  }
  if (e.key === "Backspace" && !input.value && refs.length) { refs.pop(); renderRefs(); return; }
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!running) submit(); }
});
send.onclick = submit;

let refs = [];
function renderRefs() {
  const box = $("refs"); box.innerHTML = "";
  refs.forEach((r, i) => {
    const chip = document.createElement("span");
    chip.className = "ref";
    chip.title = r.text != null ? r.text.slice(0, 400) : r.rel;
    chip.innerHTML = `<span></span><button title="Remove">×</button>`;
    chip.firstChild.textContent = r.text != null ? `${basename(r.rel)}:${r.from}${r.to !== r.from ? "-" + r.to : ""}` : basename(r.rel);
    chip.querySelector("button").onclick = () => { refs.splice(i, 1); renderRefs(); };
    box.appendChild(chip);
  });
  updateSend();
}

// ===================================================================== editor (CodeMirror)
const CMOK = typeof window.CM === "object";
const themeComp = CMOK ? new CM.Compartment() : null;
const darkMQ = matchMedia("(prefers-color-scheme: dark)");
const themeExt = () => (darkMQ.matches ? CM.oneDark : []);
const ed = { tabs: [], active: null, view: null };
const tabFor = (rel) => ed.tabs.find((t) => t.rel === rel);

function langName(name) {
  const ext = (name.match(/\.([^.]+)$/) || [])[1] || "";
  return { py: "python", js: "javascript", ts: "typescript", tsx: "tsx", jsx: "jsx", rs: "rust", md: "markdown", yml: "yaml" }[ext] || ext;
}
function makeState(tab, doc) {
  const exts = [
    CM.keymap.of([
      { key: "Mod-s", preventDefault: true, run: () => { saveTab(tab); return true; } },
      { key: "Mod-l", preventDefault: true, run: () => { askSelection(); return true; } },
      { key: "Mod-k", preventDefault: true, run: () => { askSelection(); return true; } },
      CM.indentWithTab,
    ]),
    CM.basicSetup,
    CM.languageFor(tab.name),
    themeComp.of(themeExt()),
    CM.EditorView.updateListener.of((u) => onEditorUpdate(tab, u)),
  ];
  if (tab.readonly) exts.push(CM.EditorState.readOnly.of(true));
  if (tab.review) exts.push(CM.unifiedMergeView({ original: tab.original, mergeControls: true, highlightChanges: true, gutter: true, syntaxHighlightDeletions: true }));
  return CM.EditorState.create({ doc, extensions: exts });
}
function onEditorUpdate(tab, u) {
  if (u.docChanged) {
    if (tab.review) scheduleReviewSave(tab);
    else if (!tab.dirty) { tab.dirty = true; renderTabs(); }
  }
  if (u.selectionSet || u.docChanged) updateAskBtn();
  if (tab.review && (u.docChanged || u.transactions.some((tr) => tr.effects.length))) setTimeout(() => checkReviewDone(tab), 0);
}
function ensureView(stateObj) {
  if (!ed.view) { ed.view = new CM.EditorView({ state: stateObj, parent: $("edhost") }); }
  else ed.view.setState(stateObj);
  $("edempty").style.display = "none";
}
function activate(tab) {
  if (ed.active && ed.view && ed.active !== tab) ed.active.state = ed.view.state;
  ed.active = tab;
  ensureView(tab.state);
  ed.view.dispatch({ effects: themeComp.reconfigure(themeExt()) });
  tab.state = ed.view.state;
  renderTabs(); renderEditorBars(); markTreeSelection(); updateAskBtn();
  ed.view.focus();
}
function setTabState(tab, stateObj) {
  tab.state = stateObj;
  if (ed.active === tab && ed.view) { ed.view.setState(stateObj); ed.view.dispatch({ effects: themeComp.reconfigure(themeExt()) }); tab.state = ed.view.state; }
}
function currentState(tab) { return ed.active === tab && ed.view ? ed.view.state : tab.state; }
function renderTabs() {
  const bar = $("tabs"); bar.innerHTML = "";
  for (const t of ed.tabs) {
    const el = document.createElement("div");
    el.className = "tab" + (t === ed.active ? " on" : "") + (t.dirty ? " dirty" : "");
    el.title = t.rel + (t.readonly ? " (read-only)" : "");
    el.innerHTML = `${t.review ? '<span class="rv" title="Has changes by pipy to review"></span>' : ""}<span class="nm"></span><button class="x" title="Close"><span class="d">●</span><span class="c">×</span></button>`;
    el.querySelector(".nm").textContent = t.name + (t.readonly ? " 🔒" : "");
    el.onclick = () => activate(t);
    el.onauxclick = (e) => { if (e.button === 1) closeTab(t); };
    el.querySelector(".x").onclick = (e) => { e.stopPropagation(); closeTab(t); };
    bar.appendChild(el);
    if (t === ed.active) setTimeout(() => el.scrollIntoView({ block: "nearest", inline: "nearest" }), 0);
  }
}
function renderEditorBars() {
  const t = ed.active;
  $("crumbs").classList.toggle("on", !!t);
  if (t) $("crumbs").textContent = t.rel.replace(/\//g, "  ›  ") + (t.readonly ? "   (read-only)" : "");
  const rb = $("reviewbar");
  rb.classList.toggle("on", !!(t && t.review));
  if (t && t.review) {
    const n = (CM.getChunks(currentState(t))?.chunks || []).length;
    const what = t.status === "added" ? "created this file" : t.status === "deleted" ? "deleted this file" : `changed this file (${n} change${n === 1 ? "" : "s"})`;
    $("reviewtext").innerHTML = `<b>pipy ${esc(what)}.</b> Keep or undo each change with the buttons in the editor, or all at once:`;
  }
  if (!t) hideNotice();
}
async function closeTab(tab, force) {
  if (tab.dirty && !force && !confirm(`Discard unsaved changes to ${tab.name}?`)) return;
  const i = ed.tabs.indexOf(tab);
  ed.tabs.splice(i, 1);
  if (ed.active === tab) {
    ed.active = null;
    const next = ed.tabs[i] || ed.tabs[i - 1];
    if (next) activate(next);
    else { ed.view?.destroy(); ed.view = null; $("edempty").style.display = ""; renderEditorBars(); updateAskBtn(); }
  }
  renderTabs(); markTreeSelection();
}
function closeAllTabs() { ed.tabs = []; ed.active = null; ed.view?.destroy(); ed.view = null; $("edempty").style.display = ""; renderTabs(); renderEditorBars(); updateAskBtn(); }

async function openFile(path, opts = {}) {
  if (!CMOK) return toast("The editor did not load (codemirror.js missing).");
  showEditor();
  const existing = tabFor(path);
  if (existing && !opts.reload) { activate(existing); return existing; }
  let f;
  try { f = await api("/api/fs/read" + q({ path })); } catch (e) { toast(e.message, 4000); return null; }
  if (f.binary) { toast(`${basename(f.path)} is a binary file`); return null; }
  let tab = tabFor(f.path);
  const fresh = !tab;
  if (!tab) { tab = { rel: f.path, name: basename(f.path) }; ed.tabs.push(tab); }
  Object.assign(tab, { mtime: f.mtime, eol: f.eol, bom: f.bom, readonly: f.readonly, dirty: false, review: false, original: null, status: null });
  setTabState(tab, makeState(tab, f.content));
  if (f.tooLarge) toast(`${tab.name} is large; showing the first 2 MB read-only`, 4000);
  else if (!f.lossless) toast(`${tab.name} is not valid UTF-8; opened read-only`, 4000);
  if (fresh || opts.activate !== false) activate(tab); else renderTabs();
  return tab;
}
async function saveTab(tab, opts = {}) {
  if (!tab || tab.readonly) return;
  const content = currentState(tab).doc.toString();
  const { res, data } = await request("/api/fs/write", { path: tab.rel, content, eol: tab.eol, bom: tab.bom, mtime: tab.mtime, force: !!opts.force });
  if (res.status === 409 && data.conflict) {
    showNotice(`${tab.name} changed on disk since you opened it.`, [
      ["Overwrite", () => { hideNotice(); saveTab(tab, { force: true }); }],
      ["Reload from disk", () => { hideNotice(); openFile(tab.rel, { reload: true }); }],
    ]);
    return;
  }
  if (!res.ok) { toast(data.error || "Could not save", 4000); return; }
  tab.mtime = data.mtime; tab.dirty = false; renderTabs();
  if (!opts.silent) toast(`Saved ${tab.name}`, 1200);
  scheduleTreeRefresh();
}
function showNotice(text, buttons) {
  $("noticetext").textContent = text;
  const box = $("noticebtns"); box.innerHTML = "";
  for (const [label, fn] of buttons) { const b = document.createElement("button"); b.className = "btn"; b.textContent = label; b.onclick = fn; box.appendChild(b); box.append(" "); }
  $("notice").classList.add("on");
}
function hideNotice() { $("notice").classList.remove("on"); }

// ----- selection -> chat
function updateAskBtn() {
  const sel = ed.view && ed.active ? ed.view.state.selection.main : null;
  $("askbtn").classList.toggle("on", !!(sel && !sel.empty));
}
function askSelection() {
  const t = ed.active;
  if (!t || !ed.view) return;
  const st = ed.view.state, sel = st.selection.main;
  if (sel.empty) refs.push({ rel: t.rel, text: null });
  else {
    const from = st.doc.lineAt(sel.from).number, to = st.doc.lineAt(sel.to).number;
    refs.push({ rel: t.rel, from, to, text: st.sliceDoc(sel.from, sel.to), lang: langName(t.name) });
  }
  renderRefs();
  document.body.classList.remove("chat-only");
  input.focus();
}
$("askbtn").onmousedown = (e) => { e.preventDefault(); askSelection(); };

// ===================================================================== reviewing the agent's edits
let changes = [];
const changeFor = (rel) => changes.find((c) => c.rel === rel);
async function refreshChanges() {
  try { changes = await api("/api/changes"); } catch { return; }
  renderChanges();
  renderTree();
}
function renderChanges() {
  $("changes").classList.toggle("empty", !changes.length);
  $("chgcount").textContent = changes.length;
  const list = $("changelist"); list.innerHTML = "";
  for (const c of changes) {
    const row = document.createElement("div");
    row.className = "chg"; row.title = `${c.rel} (${c.status}) — click to review`;
    row.innerHTML = `<span class="mk ${c.status}">${c.status[0].toUpperCase()}</span><span class="nm"></span>
      <button class="ibtn" data-a="undo" title="Undo pipy's changes to this file">↺</button>
      <button class="ibtn" data-a="accept" title="Keep pipy's changes">✓</button>`;
    row.querySelector(".nm").textContent = c.rel;
    row.onclick = () => openReview(c.path);
    row.querySelector('[data-a="undo"]').onclick = (e) => { e.stopPropagation(); undoChange(c.path); };
    row.querySelector('[data-a="accept"]').onclick = (e) => { e.stopPropagation(); acceptChange(c.path); };
    list.appendChild(row);
  }
}
async function openReview(path) {
  if (!CMOK) return toast("The editor did not load (codemirror.js missing).");
  showEditor();
  let d;
  try { d = await api("/api/changes/file" + q({ path })); }
  catch { return openFile(path); } // nothing pending (already accepted): just open the file
  let tab = tabFor(d.rel);
  if (tab && tab.dirty) { activate(tab); toast(`Save or discard your edits to ${tab.name} first`, 4000); return; }
  if (!tab) { tab = { rel: d.rel, name: basename(d.rel) }; ed.tabs.push(tab); }
  Object.assign(tab, { abs: d.path, mtime: d.mtime, eol: d.eol, bom: d.bom, readonly: d.readonly, dirty: false, review: true, original: d.original, status: d.status });
  setTabState(tab, makeState(tab, d.content));
  activate(tab);
}
const reviewTimers = new Map();
function scheduleReviewSave(tab) {
  // In review mode, rejecting a chunk (or typing) changes the file: write it straight back.
  clearTimeout(reviewTimers.get(tab));
  reviewTimers.set(tab, setTimeout(() => saveTab(tab, { silent: true }), 350));
}
async function checkReviewDone(tab) {
  if (!tab.review) return;
  const st = currentState(tab);
  const chunks = CM.getChunks(st)?.chunks || [];
  if (ed.active === tab) renderEditorBars();
  if (chunks.length) return;
  clearTimeout(reviewTimers.get(tab));
  await saveTab(tab, { silent: true });
  await finishReview(tab, "accept");
}
async function finishReview(tab, action) {
  const path = tab.abs || tab.rel;
  try { await api(`/api/changes/${action}`, { path }); } catch (e) { /* already resolved */ }
  if (action === "undo") {
    if (tab.status === "added") { await closeTab(tab, true); }
    else { tab.review = false; await openFile(tab.rel, { reload: true, activate: ed.active === tab }); }
  } else {
    tab.review = false; tab.original = null;
    setTabState(tab, makeState(tab, currentState(tab).doc.toString()));
    if (ed.active === tab) renderEditorBars();
    renderTabs();
  }
  await refreshChanges();
}
async function acceptChange(path) {
  const tab = ed.tabs.find((t) => t.review && (t.abs === path || t.rel === path));
  if (tab) return finishReview(tab, "accept");
  await api("/api/changes/accept", { path }).catch((e) => toast(e.message));
  refreshChanges();
}
async function undoChange(path) {
  const c = changes.find((x) => x.path === path);
  if (!confirm(`Undo pipy's changes to ${c ? c.rel : basename(path)}? ${c && c.status === "added" ? "The file will be deleted." : "The file goes back to how it was."}`)) return;
  const tab = ed.tabs.find((t) => t.abs === path || (c && t.rel === c.rel));
  if (tab) { tab.abs = path; if (c) tab.status = c.status; return finishReview(tab, "undo"); }
  await api("/api/changes/undo", { path }).catch((e) => toast(e.message));
  refreshChanges(); scheduleTreeRefresh();
}
$("acceptfile").onclick = () => ed.active && finishReview(ed.active, "accept");
$("undofile").onclick = () => ed.active && undoChange(ed.active.abs || ed.active.rel);
$("acceptall").onclick = async () => {
  await api("/api/changes/accept", { all: true }).catch((e) => toast(e.message));
  for (const t of ed.tabs.filter((t) => t.review)) { t.review = false; setTabState(t, makeState(t, currentState(t).doc.toString())); }
  renderTabs(); renderEditorBars(); refreshChanges();
};

async function agentEdited(path) {
  // The agent just wrote a file: show its changes in the editor right away.
  if (!path || document.body.classList.contains("chat-only")) { refreshChanges(); return; }
  await refreshChanges();
  openReview(path);
}
async function afterRun() {
  await refreshChanges();
  scheduleTreeRefresh();
  // Reload open, unchanged tabs whose files changed on disk (e.g. through bash).
  const clean = ed.tabs.filter((t) => !t.dirty && !t.review);
  if (!clean.length) return;
  const params = new URLSearchParams(); clean.forEach((t) => params.append("path", t.rel));
  let stats; try { stats = await api("/api/fs/stat?" + params.toString()); } catch { return; }
  for (const t of clean) {
    if (stats[t.rel] === null) continue;
    if (stats[t.rel] !== t.mtime) await openFile(t.rel, { reload: true, activate: ed.active === t });
  }
}

// ===================================================================== explorer
const tree = { expanded: new Set([""]), cache: new Map() };
async function loadDir(rel) {
  try { const r = await api("/api/fs/list" + q({ path: rel })); tree.cache.set(rel, r.entries); }
  catch (e) { tree.cache.set(rel, []); if (rel === "") toast(e.message, 4000); }
}
async function loadTree() {
  tree.cache.clear(); tree.expanded = new Set([""]);
  await loadDir(""); renderTree();
}
async function refreshTree() {
  const dirs = [...tree.expanded];
  await Promise.all(dirs.map(loadDir));
  for (const d of dirs) if (d && !tree.cache.get(parentOf(d))?.some((e) => e.dir && join(parentOf(d), e.name) === d)) tree.expanded.delete(d);
  renderTree();
}
let treeTimer = null;
function scheduleTreeRefresh() { clearTimeout(treeTimer); treeTimer = setTimeout(refreshTree, 300); }
const join = (a, b) => (a ? a + "/" + b : b);
const parentOf = (p) => (p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : "");
function renderTree() {
  const box = $("tree");
  const scrollTop = box.scrollTop;
  box.innerHTML = "";
  const marks = new Map(changes.filter((c) => c.inside).map((c) => [c.rel, c.status]));
  const dirMarks = new Set();
  for (const rel of marks.keys()) { let p = parentOf(rel); while (p) { dirMarks.add(p); p = parentOf(p); } }
  const walk = (rel, depth) => {
    for (const e of tree.cache.get(rel) || []) {
      const path = join(rel, e.name);
      const node = document.createElement("div");
      const open = e.dir && tree.expanded.has(path);
      node.className = "node" + (open ? " open" : "") + (!e.dir && ed.active?.rel === path ? " sel" : "");
      node.style.paddingLeft = 6 + depth * 12 + "px";
      node.dataset.path = path;
      const mark = marks.get(path);
      node.innerHTML = `<span class="chev">${e.dir ? "▶" : ""}</span><span class="nm"></span>${mark ? `<span class="mk ${mark}">${mark[0].toUpperCase()}</span>` : e.dir && dirMarks.has(path) ? '<span class="mk modified">•</span>' : ""}`;
      node.querySelector(".nm").textContent = e.name;
      if (e.dir) node.querySelector(".nm").style.fontWeight = "500";
      node.title = path;
      node.onclick = async () => {
        if (e.dir) {
          if (open) tree.expanded.delete(path);
          else { tree.expanded.add(path); if (!tree.cache.has(path)) await loadDir(path); }
          renderTree();
        } else if (mark) openReview(path);
        else openFile(path);
      };
      box.appendChild(node);
      if (open) walk(path, depth + 1);
    }
  };
  walk("", 0);
  if (!box.children.length) box.innerHTML = `<div style="padding:10px;color:var(--faint);font-size:12.5px">This folder is empty.</div>`;
  box.scrollTop = scrollTop;
}
function markTreeSelection() {
  document.querySelectorAll("#tree .node.sel").forEach((n) => n.classList.remove("sel"));
  if (!ed.active) return;
  document.querySelectorAll("#tree .node").forEach((n) => { if (n.dataset.path === ed.active.rel) n.classList.add("sel"); });
}
$("refreshtree").onclick = () => { refreshTree(); refreshChanges(); };
$("collapsetree").onclick = () => { tree.expanded = new Set([""]); renderTree(); };

// ===================================================================== open folder
async function openFolderDialog() {
  if (running) return toast("Stop the agent first");
  dialog("Open folder", `
    <div class="fpath"><input id="fp" spellcheck="false" autocomplete="off"><button class="btn" id="fgo">Go</button><button class="btn" id="fup" title="Parent folder">↑ Up</button></div>
    <div class="drives" id="fdrives"></div>
    <div class="flist" id="flist"></div>
    <div id="frecent"></div>
    <div class="factions"><button class="btn" id="fcancel">Cancel</button><button class="btn primary" id="fopen">Open this folder</button></div>`);
  let current = state.cwd;
  const recent = (state.recent || []).filter((p) => p !== state.cwd);
  $("frecent").innerHTML = recent.length ? `<div class="fsec">Recent</div>` + recent.map((p, i) => `<div class="fitem" data-r="${i}" title="${esc(p)}">🕘 <b>${esc(basename(p))}</b> <span style="color:var(--faint);font-size:12px">${esc(p)}</span></div>`).join("") : "";
  $("frecent").querySelectorAll("[data-r]").forEach((el) => (el.onclick = () => openFolder(recent[+el.dataset.r])));
  const go = async (path) => {
    let r;
    try { r = await api("/api/fs/browse" + q({ path })); } catch (e) { toast(e.message, 4000); return; }
    current = r.path; $("fp").value = r.path;
    $("fup").disabled = !r.parent; $("fup").onclick = () => r.parent && go(r.parent);
    $("fdrives").innerHTML = (r.drives || []).map((d) => `<button class="btn" data-d="${esc(d)}">${esc(d)}</button>`).join("") + `<button class="btn" data-d="${esc(r.home)}">🏠 Home</button>`;
    $("fdrives").querySelectorAll("[data-d]").forEach((b) => (b.onclick = () => go(b.dataset.d)));
    $("flist").innerHTML = r.dirs.length ? "" : `<div style="padding:10px;color:var(--faint)">No sub-folders.</div>`;
    for (const name of r.dirs) {
      const el = document.createElement("div");
      el.className = "fitem"; el.textContent = "📁 " + name; el.title = "Open " + name;
      el.onclick = () => go(r.path.replace(/[\\/]$/, "") + (r.path.includes("\\") ? "\\" : "/") + name);
      $("flist").appendChild(el);
    }
    $("fopen").textContent = `Open “${basename(r.path)}”`;
  };
  $("fgo").onclick = () => go($("fp").value.trim());
  $("fp").onkeydown = (e) => { if (e.key === "Enter") go($("fp").value.trim()); };
  $("fcancel").onclick = () => $("dlg").close();
  $("fopen").onclick = () => openFolder(current);
  go(current);
}
async function openFolder(path) {
  if (ed.tabs.some((t) => t.dirty) && !confirm("You have unsaved files. Close them and open the other folder anyway?")) return;
  try {
    const r = await api("/api/workspace/open", { path });
    $("dlg").close();
    closeAllTabs(); refs = []; renderRefs();
    applyState(r.state); renderHistory([]);
    await Promise.all([loadTree(), refreshSessions(), refreshChanges()]);
    toast(`Opened ${r.state.rootName}`);
  } catch (e) { toast(e.message, 5000); }
}
$("folderbtn").onclick = openFolderDialog;

// ===================================================================== model picker
let modelSel = -1, modelFlat = [];
async function loadModels(refresh) {
  $("mfoot").textContent = "Loading models…";
  try { models = await api("/api/models" + (refresh ? "?refresh=1" : "")); } catch (e) { $("mfoot").textContent = e.message; return; }
  const n = Object.values(models.providers).reduce((a, p) => a + p.models.length, 0);
  $("mfoot").textContent = `${n} models from ${Object.keys(models.providers).length} providers`;
  if (state) applyState(state);
  renderModels();
}
function renderModels() {
  const qy = $("msearch").value.trim().toLowerCase();
  const list = $("modellist"); list.innerHTML = ""; modelFlat = [];
  const provs = models ? Object.entries(models.providers) : [];
  provs.sort((a, b) => (a[1].where === b[1].where ? a[0].localeCompare(b[0]) : a[1].where === "local" ? -1 : 1));
  for (const [prov, info] of provs) {
    const rec = models.recommended || {};
    const why = (m) => rec[`${prov}/${m}`] || rec[`${prov}/${m}`.replace(/:latest$/, "")];
    const ms = info.models.filter((m) => !qy || `${prov}/${m}`.toLowerCase().includes(qy))
      .sort((a, b) => (why(a) ? 0 : 1) - (why(b) ? 0 : 1));  // recommended for coding first
    if (!ms.length) continue;
    list.insertAdjacentHTML("beforeend", `<div class="grp">${esc(prov)} <span class="badge ${info.where}">${info.where}</span></div>`);
    for (const m of ms) {
      const ref = `${prov}/${m}`, i = modelFlat.length;
      modelFlat.push(ref);
      const b = document.createElement("button");
      b.className = "mi" + (i === modelSel ? " sel" : "");
      const note = why(m);
      b.innerHTML = `<span></span>${note ? '<span class="rec">★</span>' : ""}${state && ref === state.model ? '<span class="check">✓</span>' : ""}`;
      b.firstChild.textContent = m;
      if (note) b.title = `Recommended for coding: ${note}`;
      b.onclick = () => chooseModel(ref);
      list.appendChild(b);
    }
  }
  if (qy.includes("/") && !modelFlat.includes(qy)) {
    const b = document.createElement("button"); b.className = "mi"; b.textContent = `Use "${$("msearch").value.trim()}"`;
    b.onclick = () => chooseModel($("msearch").value.trim());
    list.appendChild(b);
  }
  if (!list.children.length) list.innerHTML = `<div style="padding:14px;color:var(--faint);font-size:13px">${models ? "No models found. Start Ollama, or add an API key in .env, then press Refresh. You can also type provider/model." : "Loading…"}</div>`;
}
function openModels() {
  const r = $("modelbtn").getBoundingClientRect(), pop = $("modelpop");
  pop.style.display = "flex";
  pop.style.top = r.bottom + 6 + "px";
  pop.style.left = Math.max(8, Math.min(r.left, innerWidth - 390)) + "px";
  $("msearch").value = ""; modelSel = -1; renderModels(); $("msearch").focus();
}
function closeModels() { $("modelpop").style.display = "none"; }
async function chooseModel(ref) {
  closeModels();
  if (running) return toast("Stop the agent first");
  try { const r = await api("/api/model", { ref }); applyState(r.state); toast(r.message || "Model changed"); }
  catch (e) { toast(e.message, 5000); }
}
$("modelbtn").onclick = (e) => { e.stopPropagation(); $("modelpop").style.display === "flex" ? closeModels() : openModels(); };
$("msearch").addEventListener("input", () => { modelSel = -1; renderModels(); });
$("msearch").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    modelSel = Math.max(0, Math.min(modelFlat.length - 1, modelSel + (e.key === "ArrowDown" ? 1 : -1)));
    renderModels(); $("modellist").querySelector(".sel")?.scrollIntoView({ block: "nearest" });
  }
  if (e.key === "Enter") { const v = $("msearch").value.trim(); chooseModel(modelSel >= 0 ? modelFlat[modelSel] : modelFlat.length === 1 ? modelFlat[0] : v); }
});
$("mrefresh").onclick = () => loadModels(true);
document.addEventListener("click", (e) => { if (!$("modelpop").contains(e.target) && !$("modelbtn").contains(e.target)) closeModels(); });

// ===================================================================== dialogs, layout, keys
function dialog(title, html) { $("dlgt").textContent = title; $("dlgc").innerHTML = html; if (!$("dlg").open) $("dlg").showModal(); }
$("dlgx").onclick = () => $("dlg").close();
$("dlg").addEventListener("click", (e) => { if (e.target === $("dlg")) $("dlg").close(); });
$("provbtn").onclick = async () => {
  const rows = await api("/api/providers");
  dialog("Providers & API keys", `<p style="margin:0 0 10px;color:var(--muted)">Put keys in a <code>.env</code> file in the project folder or in <code>~/.pipy/agent/.env</code>, then restart pipy. Local servers need no key.</p><table>${rows.map((r) => {
    const ok = /no key needed| set/.test(r.status) && !/not set/.test(r.status);
    return `<tr><td><span class="dot ${ok ? "ok" : "no"}"></span><b>${esc(r.name)}</b></td><td><span class="badge ${esc(r.where)}">${esc(r.where)}</span></td><td class="mono">${esc(r.status)}</td></tr>`;
  }).join("")}</table>`);
};
$("infobtn").onclick = async () => {
  const s = await api("/api/state");
  dialog("Session info", `<table>
    <tr><td>Folder</td><td class="mono">${esc(s.cwd)}</td></tr>
    <tr><td>Model</td><td class="mono">${esc(s.model)}</td></tr>
    <tr><td>Chat</td><td class="mono">${esc(s.session.name || s.session.id)}${s.session.saved ? "" : " (not saved)"}</td></tr>
    <tr><td>Tools</td><td class="mono">${esc(s.tools.join(", ") || "none")}</td></tr>
    <tr><td>Context</td><td class="mono">${s.contextTokens != null ? `~${s.contextTokens.toLocaleString()} / ${s.contextWindow.toLocaleString()} tokens` : "unknown"}</td></tr>
    <tr><td>Project files</td><td class="mono">${esc(s.contextFiles.join(", ") || "none")}</td></tr>
    <tr><td>Skills</td><td class="mono">${esc(s.skills.map((x) => x.name).join(", ") || "none")}</td></tr>
    <tr><td>Templates</td><td class="mono">${esc(s.templates.map((x) => "/" + x.name).join(", ") || "none")}</td></tr>
  </table><p style="color:var(--muted);margin:12px 0 0">Type <code>/</code> in the message box for commands such as <code>/compact</code>, <code>/name</code> and <code>/fork</code>.</p>`);
};
$("newchat").onclick = newSession;
$("newchat2").onclick = newSession;
document.querySelectorAll(".stab").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".stab").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".spane").forEach((p) => p.classList.toggle("on", p.id === "pane-" + b.dataset.pane));
}));
function showEditor() { if (document.body.classList.contains("chat-only")) toggleLayout(); }
function toggleLayout() {
  document.body.classList.toggle("chat-only");
  localStorage.setItem("pipy-chat-only", document.body.classList.contains("chat-only") ? "1" : "");
  if (!document.body.classList.contains("chat-only") && !tree.cache.size) loadTree();
}
$("layoutbtn").onclick = toggleLayout;
if (localStorage.getItem("pipy-chat-only")) document.body.classList.add("chat-only");
const savedW = +localStorage.getItem("pipy-chat-w");
if (savedW) document.documentElement.style.setProperty("--chat-w", savedW + "px");
$("resizer").addEventListener("pointerdown", (e) => {
  const rz = $("resizer"); rz.classList.add("drag"); rz.setPointerCapture(e.pointerId);
  const move = (ev) => {
    const w = Math.max(300, Math.min(innerWidth - 420, innerWidth - ev.clientX));
    document.documentElement.style.setProperty("--chat-w", w + "px");
    localStorage.setItem("pipy-chat-w", String(Math.round(w)));
  };
  const up = () => { rz.classList.remove("drag"); rz.removeEventListener("pointermove", move); rz.removeEventListener("pointerup", up); };
  rz.addEventListener("pointermove", move); rz.addEventListener("pointerup", up);
});
darkMQ.addEventListener("change", () => { if (ed.view) ed.view.dispatch({ effects: themeComp.reconfigure(themeExt()) }); });
document.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (e.key === "Escape" && running) { stop(); e.preventDefault(); }
  if (e.key === "Escape" && $("modelpop").style.display === "flex") closeModels();
  if (mod && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); newSession(); return; }
  if (mod && !e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); openFolderDialog(); return; }
  if (mod && e.key.toLowerCase() === "j") { e.preventDefault(); toggleLayout(); return; }
  if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); if (ed.active) saveTab(ed.active); }
});
window.addEventListener("beforeunload", (e) => { if (ed.tabs.some((t) => t.dirty)) { e.preventDefault(); e.returnValue = ""; } });
log.addEventListener("click", (e) => {
  const btn = e.target.closest(".copy");
  if (!btn) return;
  navigator.clipboard.writeText(btn.parentElement.querySelector("code").textContent).then(() => { btn.textContent = "Copied"; setTimeout(() => (btn.textContent = "Copy"), 1200); });
});
let toastTimer = null;
function toast(text, ms) { const t = $("toast"); t.textContent = text; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), ms || 2600); }

// ===================================================================== start
async function loadAll() {
  const [s, h] = await Promise.all([api("/api/state"), api("/api/history")]);
  applyState(s); renderHistory(h);
  refreshSessions(); loadModels(false);
  if (!document.body.classList.contains("chat-only")) await loadTree();
  refreshChanges();
}
updateSend();
if (!CMOK) console.warn("codemirror.js did not load; the editor is disabled.");
if (!TOKEN) $("locked").style.display = "grid";
else loadAll().then(() => input.focus()).catch((e) => { if (e.message !== "forbidden") addError("Could not reach pipy: " + e.message); });
