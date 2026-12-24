// Collects frames from page.js, asks the local helper for advice and draws the panel.
(() => {
  let queue = [], matches = [];
  const vinco = location.hostname === "catan.dcog.com";
  let busy = false;
  let panel, body, hidden = false;
  let sel = 0, selKey = "";
  window.addEventListener("message", (e) => {
    if (e.source !== window || !e.data || !e.data.catanAdvisor) return;
    if (e.data.frame) queue.push(e.data.frame);
    if (e.data.match) { try { matches.push(JSON.parse(e.data.match)); } catch {} }
  });

  function build() {
    const host = document.createElement("div");
    host.style.cssText = "position:fixed;top:12px;right:12px;z-index:2147483647;";
    const root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>
      .p{font:13px system-ui,sans-serif;background:rgba(20,24,33,.93);color:#eee;border-radius:10px;width:280px;
         box-shadow:0 4px 18px rgba(0,0,0,.4);user-select:none}
      .h{display:flex;justify-content:space-between;align-items:center;padding:7px 10px;cursor:move;font-weight:600}
      .h button{background:none;border:0;color:#aaa;cursor:pointer;font-size:14px}
      .b{padding:0 10px 10px}
      .win{font-size:22px;font-weight:700}.mv{margin:4px 0;padding:5px 7px;border-radius:6px;background:#2a3040}
      .mv.top{background:#3b4a1f;border:1px solid #c6e26b}.pct{float:right;color:#bbb}
      .mv{cursor:pointer}.mv.sel{outline:2px solid #ffeb3b}
      .opp{margin-top:6px;padding:5px 7px;border-radius:6px;background:#232837;font-size:12px}
      .res{display:flex;gap:4px;margin:3px 0}.res span{flex:1;text-align:center;border-radius:4px;padding:1px 0;color:#111;font-weight:600}
      .w{color:#ffcc80;font-size:11px;margin-top:4px}.n{color:#90a4ae;font-size:11px}.err{color:#ef9a9a}
      svg{display:block;margin:6px auto 0}</style>
      <div class="p"><div class="h"><span>Catan advisor</span><button title="hide">–</button></div><div class="b"></div></div>`;
    panel = root.querySelector(".p");
    body = root.querySelector(".b");
    root.querySelector("button").onclick = () => { hidden = !hidden; body.style.display = hidden ? "none" : ""; };
    const head = root.querySelector(".h");
    head.onmousedown = (e) => {
      const r = host.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
      const mv = (m) => { host.style.left = m.clientX - dx + "px"; host.style.top = m.clientY - dy + "px"; host.style.right = "auto"; };
      const up = () => { removeEventListener("mousemove", mv); removeEventListener("mouseup", up); };
      addEventListener("mousemove", mv); addEventListener("mouseup", up);
    };
    document.documentElement.appendChild(host);
  }

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const RES = [["brick", "#c8552b"], ["lumber", "#2e7d32"], ["wool", "#9ccc65"], ["grain", "#f2c230"], ["ore", "#9e9e9e"]];

  function oppHtml(o) {
    if (!o) return "";
    const res = RES.map(([r, c]) => `<span style="background:${c}" title="${r}">${o.res[r]}</span>`).join("");
    const hist = (o.hist || []).slice(-4).reverse().map((h) =>
      h.d.map(([r, n]) => `${n > 0 ? "+" : "−"}${Math.abs(n)} ${r}`).join(" ") + (h.why ? ` (${h.why})` : "")).join(" · ");
    const dev = o.dev_hidden
      ? `${o.dev_hidden} hidden dev card${o.dev_hidden > 1 ? "s" : ""}: ` +
        o.dev.filter((d) => d.any > 0).sort((x, y) => y.mean - x.mean)
          .map((d) => `${esc(d.card)} ${d.any}%`).join(", ")
      : "no hidden dev cards";
    const played = Object.entries(o.dev_played || {}).map(([k, n]) => `${n} ${esc(k)}`).join(", ");
    return `<div class="opp"><div>Opponent: ${o.cards} cards${o.guess ? " (guess: hidden bank)" : ""}</div>` +
      `<div class="res">${res}</div>` +
      (hist ? `<div class="n">Recent: ${esc(hist)}</div>` : "") +
      `<div class="n">${dev}</div>` +
      `<div class="n">Played: ${played || "none"} · ${o.deck_left} left in deck</div></div>`;
  }

  function ghost(i) {
    body.querySelectorAll("svg g.ghost").forEach((g) => { g.style.display = +g.dataset.i === i ? "" : "none"; });
    body.querySelectorAll(".mv").forEach((r) => r.classList.toggle("sel", +r.dataset.i === sel));
  }

  function show(a) {
    if (!panel) build();
    if (!a || !a.ok) {
      body.innerHTML = `<div class="err">${esc((a && a.error) || "no data")}</div>` +
        ((a && a.warnings) || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") + (a && a.svg ? a.svg : "") +
        oppHtml(a && a.opp);
      return;
    }
    const key = a.moves.map((m) => m.text).join("|");
    if (key !== selKey) { sel = 0; selKey = key; }
    const who = a.my_turn ? "Your move" : "Opponent to move (their likely move)";
    body.innerHTML =
      `<div>${a.win == null ? "" : `<span class="win">${a.win}%</span> win chance`}</div><div class="n">${who}</div>` +
      a.moves.map((m, i) => `<div class="mv${i === 0 ? " top" : ""}" data-i="${i}" title="click to show it on the map">` +
        `${esc(m.text)}<span class="pct">${m.p}%</span></div>`).join("") +
      (a.line && a.line.length && sel === 0 ? `<div class="n">Plan: ${a.line.map((m, i) => `${i + 1}. ${esc(m.text)}`).join(" · ")}</div>` : "") +
      (a.svg || "") +
      oppHtml(a.opp) +
      (a.warnings || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") +
      (a.legal_mismatch || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") +
      (a.notes || []).map((w) => `<div class="n">${esc(w)}</div>`).join("");
    body.querySelectorAll(".mv").forEach((r) => {
      const i = +r.dataset.i;
      r.onclick = () => { sel = i; show(a); };
      r.onmouseenter = () => ghost(i);
      r.onmouseleave = () => ghost(sel);
    });
    ghost(sel);
  }

  setInterval(() => {
    if (busy || (!queue.length && !matches.length && panel)) return;
    const msg = vinco ? { vinco: true, matches, refresh: !panel } : { frames: queue, refresh: !panel };
    queue = []; matches = [];
    busy = true;
    chrome.runtime.sendMessage(msg, (a) => { busy = false; show(a); });
  }, 200);
})();
