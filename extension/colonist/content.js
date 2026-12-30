// Collects frames from page.js, asks the local helper for advice and draws the panel.
(() => {
  let queue = [], matches = [];
  const vinco = location.hostname === "catan.dcog.com";
  const sheep = location.hostname === "twosheep.io";
  let sheepGame = null;
  let busy = false;
  let panel, body, hidden = false, side, sideHost;
  // Collapsed sections of the side panel (plan, build options, threats), kept between games.
  const fold = JSON.parse(localStorage.getItem("catanAdvisorFold") || '{"side":true}');  // starts as a small tab
  let sel = 0, selKey = "", shownId = 0, pending = false, lastA = null, sideKeep = null, toggleHide, toggleBoard;
  const LEVELS = [["fast", 50], ["normal", 200], ["strong", 800]];
  let sims = +localStorage.getItem("catanAdvisorSims") || 200, simsSent = 0;
  let onBoard = localStorage.getItem("catanAdvisorBoard") !== "0", ov;
  // Coach mode: which parts of the advice you see. Set before each game (the panel asks when a new game starts)
  // and changeable at any time with the ⚙ button or Alt+C.
  const COACH = [["win", "Win chance", "your win chance, per move and over the game"],
    ["moves", "Move advice", "the advisor's moves, the winning line and the ghost on the board"],
    ["plan", "Plan & threats", "our plan, build options and their threats (side panel)"],
    ["cards", "Card counting", "the opponent's cards and dev-card odds"],
    ["review", "Review & luck", "your last move's rating, the graph and dice luck"],
    ["map", "Mini-map", "the small board in the panel"]];
  const PRESETS = [["Full help", { win: 1, moves: 1, plan: 1, cards: 1, review: 1, map: 1 }],
    ["Counting only", { win: 0, moves: 0, plan: 0, cards: 1, review: 0, map: 0 }],
    ["Review only", { win: 0, moves: 0, plan: 0, cards: 0, review: 1, map: 0 }]];
  const coach = Object.assign({ win: 1, moves: 1, plan: 1, cards: 1, review: 1, map: 1, ask: 1 },
    JSON.parse(localStorage.getItem("catanAdvisorCoach") || "{}"));
  let coachOpen = false, toggleCoach;
  const saveCoach = () => localStorage.setItem("catanAdvisorCoach", JSON.stringify(coach));
  // Colonist draws hex size 0.0716·h with the centre tile at (0.481·h, 0.4717·h) from the canvas's top-left
  // (h = canvas height; measured at several window sizes). The mini-map's hex size is 22 units.
  const HEX = 0.0716, CX = 0.481, CY = 0.4717, MINI = 22;
  // page.js measures the board on Colonist's PIXI stage: hex size and centre tile (x, y), in the canvas's screen units.
  let bt = null;
  window.addEventListener("message", (e) => {
    if (e.source !== window || !e.data || !e.data.catanAdvisor) return;
    if (e.data.frame) queue.push(e.data.frame);
    if (e.data.match) { try { matches.push(JSON.parse(e.data.match)); } catch {} }
    if (e.data.sheep) sheepGame = e.data.sheep;
    if (typeof e.data.board === "string") { bt = e.data.board ? e.data.board.split(",").map(Number) : null; if (panel) place(); }
  });

  function build() {
    const host = document.createElement("div");
    host.style.cssText = "position:fixed;top:12px;right:12px;z-index:2147483647;";
    const root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>
      .p{font:13px system-ui,sans-serif;background:rgba(20,24,33,.93);color:#eee;border-radius:10px;width:280px;
         box-shadow:0 4px 18px rgba(0,0,0,.4);user-select:none}
      .b .mv,.b svg{transition:opacity .3s}.b.wait .mv,.b.wait svg{opacity:.55}
      .prog{height:4px;background:#2a3040;border-radius:2px;margin:4px 0;overflow:hidden}
      .prog i{display:block;height:100%;width:0;background:#c6e26b;transition:width .2s}
      .h{display:flex;justify-content:space-between;align-items:center;padding:7px 10px;cursor:move;font-weight:600}
      .st{cursor:pointer;font-weight:600;margin-top:6px}.st:hover{color:#c6e26b}
      .h button{background:none;border:0;color:#aaa;cursor:pointer;font-size:14px}
      .b{padding:0 10px 10px}
      .win{font-size:22px;font-weight:700}.mv{margin:4px 0;padding:5px 7px;border-radius:6px;background:#2a3040}
      .mv.top{background:#3b4a1f;border:1px solid #c6e26b}.pct{float:right;color:#bbb}
      .mv{cursor:pointer}.mv.sel{outline:2px solid #ffeb3b}
      .opt{cursor:pointer;text-decoration:underline dotted}.opt.sel{outline:1px solid #ffeb3b}
      .opp{margin-top:6px;padding:5px 7px;border-radius:6px;background:#232837;font-size:12px}
      .res{display:flex;gap:4px;margin:3px 0}.res span{flex:1;text-align:center;border-radius:4px;padding:1px 0;color:#111;font-weight:600}
      .grp{margin-top:4px;padding:5px 7px;border-radius:6px;background:#232837;font-size:12px}
      .grp.winl{background:#3b4a1f;border:1px solid #c6e26b}
      .wsteps{margin:6px 0;padding:6px 8px;border-radius:8px;background:#3b4a1f;border:1px solid #c6e26b}
      .wsteps .h{font-weight:700;color:#c6e26b;margin-bottom:4px}
      .wstep{display:flex;gap:8px;align-items:flex-start;padding:5px 0;border-top:1px solid #56692c}
      .wstep:first-of-type{border-top:0}
      .wstep .k{flex:none;width:20px;height:20px;border-radius:50%;background:#c6e26b;color:#1b2030;font-weight:700;
        display:flex;align-items:center;justify-content:center;font-size:12px}
      .wstep b{display:block;font-size:13px}.wstep .d{color:#cfd8dc;font-size:11px}
      .wins{margin-left:6px;padding:0 5px;border-radius:4px;background:#c6e26b;color:#1b2030;font-size:10px;font-weight:700}
      .gh{display:flex;justify-content:space-between;align-items:center;margin-bottom:2px}
      .tag{font-size:10px;padding:1px 6px;border-radius:8px}.tag.ok{background:#3b4a1f;color:#c6e26b}
      .tag.need{background:#3a2f22;color:#ffcc80}
      .row{display:flex;align-items:baseline;gap:6px;padding:2px 0;border-top:1px solid #2e3447}
      .row .x{flex:1;color:#90a4ae;font-size:10px}.row .pc{margin-left:auto;font-weight:600;font-variant-numeric:tabular-nums}
      .row .num{color:#90a4ae;width:12px}
      .w{color:#ffcc80;font-size:11px;margin-top:4px}.n{color:#90a4ae;font-size:11px}.err{color:#ef9a9a}
      svg{display:block;margin:6px auto 0}
      .lv{display:flex;gap:8px;align-items:center;padding:0 10px 6px}
      .seg{flex:1;display:flex;background:#2a3040;border-radius:6px;padding:2px}
      .seg button{flex:1;background:none;color:#aab;border:0;border-radius:4px;padding:2px 0;cursor:pointer;font-size:11px}
      .seg button.on{background:#c6e26b;color:#111;font-weight:600}
      .sw{display:flex;align-items:center;gap:5px;background:none;border:0;color:#aab;cursor:pointer;font-size:11px;padding:0}
      .sw i{width:24px;height:13px;border-radius:7px;background:#3a4256;position:relative;transition:background .2s}
      .sw i:after{content:"";position:absolute;top:2px;left:2px;width:9px;height:9px;border-radius:50%;background:#ccc;transition:left .2s}
      .sw.on{color:#eee}.sw.on i{background:#7f9a2e}.sw.on i:after{left:13px;background:#c6e26b}
      .help{display:none;padding:0 10px 8px;font-size:11px;color:#b0bec5}.help.on{display:block}
      .help kbd{background:#2a3040;border-radius:3px;padding:0 4px;font:11px system-ui;color:#eee}
      .mh{display:flex;justify-content:space-between;color:#78909c;font-size:10px;margin:6px 2px -2px;text-transform:uppercase;letter-spacing:.04em}
      .pct b{color:#eee;font-weight:700}.pct i{font-style:normal;color:#8a97a6;font-size:11px;margin-left:6px;display:inline-block;min-width:34px;text-align:right}
      .best{font-size:9px;background:#c6e26b;color:#111;border-radius:6px;padding:0 5px;margin-left:5px;vertical-align:1px;font-weight:700}
      .b.ob .map{display:none}
      .over{margin:8px 0 4px;padding:10px;border-radius:8px;text-align:center;background:#232837}
      .over.won{background:#2f3d17;border:1px solid #c6e26b}.over.lost{background:#3a2226;border:1px solid #ef9a9a}
      .over .r{font-size:20px;font-weight:700}.over .r.won{color:#c6e26b}.over .r.lost{color:#ef9a9a}
      .go{display:block;width:100%;margin-top:8px;background:#c6e26b;color:#111;border:0;border-radius:6px;padding:6px;font-weight:600;cursor:pointer;font-size:12px}
      details.lk{margin-top:6px;font-size:11px;color:#b0bec5}details.lk summary{cursor:pointer}
      .cap{color:#78909c;font-size:10px;margin:0 0 2px}
      .kept{opacity:.65}
      .good{color:#c6e26b}.bad{color:#ef9a9a}
      .coach{display:none;padding:2px 10px 8px;border-bottom:1px solid #2e3447;margin-bottom:6px}.coach.on{display:block}
      .coach .t{font-weight:600;margin:2px 0 4px}.coach .sw{width:100%;padding:3px 0;font-size:12px;justify-content:flex-start}
      .coach .sw span{color:#78909c;font-size:10px;margin-left:auto;text-align:right;max-width:120px}
      .coach .pre{display:flex;gap:4px;margin:4px 0 6px}.coach .pre button{flex:1;background:#2a3040;color:#ddd;border:0;border-radius:4px;padding:3px 0;cursor:pointer;font-size:11px}
      .coach .pre button:hover{background:#3a4256}.coach .ask{font-size:11px;color:#90a4ae}
      .coach .done{display:block;width:100%;margin-top:6px;background:#c6e26b;color:#111;border:0;border-radius:6px;padding:4px;font-weight:600;cursor:pointer;font-size:12px}
      .hid{color:#78909c;font-size:11px;padding:4px 0}</style>
      <div class="p"><div class="h"><span>Catan advisor</span><span><button class="cg" title="coach mode: what to show (Alt+C)">⚙</button><button class="q" title="keyboard shortcuts">?</button><button class="hide" title="hide (Alt+H)">–</button></span></div>
      <div class="help"><kbd>Alt+H</kbd> hide · <kbd>Alt+B</kbd> ghost on board · <kbd>Alt+C</kbd> coach mode<br><kbd>Alt+1</kbd>–<kbd>4</kbd> show a move · <kbd>Alt+N</kbd> next move<br>Hover a move or a spot to see it on the board; click to keep it.</div>
      <div class="lv"><span class="seg" title="search strength: stronger is slower">${LEVELS.map(([n, v]) =>
        `<button data-s="${v}">${n}</button>`).join("")}</span><button class="sw" data-b="1" title="show the selected move on the Colonist board (Alt+B)"><i></i>on board</button></div>
      <div class="coach"><div class="t">Coach mode: what to show this game</div>
        <div class="pre">${PRESETS.map(([n], i) => `<button data-p="${i}">${n}</button>`).join("")}</div>
        ${COACH.map(([k, n, d]) => `<button class="sw" data-c="${k}" title="${d}"><i></i>${n}<span>${d}</span></button>`).join("")}
        <button class="sw ask" data-c="ask" title="open this before each new game"><i></i>Ask before each game</button>
        <button class="done">Done</button></div>
      <div class="b"></div></div>`;
    panel = root.querySelector(".p");
    body = root.querySelector(".b");
    const lv = root.querySelector(".lv");
    toggleHide = () => {
      hidden = !hidden; body.style.display = lv.style.display = hidden ? "none" : "";
      if (sideHost) sideHost.style.display = hidden || !side.innerHTML && !fold.side ? "none" : "";
      place();
    };
    root.querySelector("button.hide").onclick = toggleHide;
    const cbox = root.querySelector(".coach");
    const cmark = () => cbox.querySelectorAll("button[data-c]").forEach((b) => b.classList.toggle("on", !!coach[b.dataset.c]));
    const capply = () => { saveCoach(); cmark(); if (lastA) show(lastA); place(); };
    cbox.querySelectorAll("button[data-c]").forEach((b) => (b.onclick = () => { coach[b.dataset.c] = coach[b.dataset.c] ? 0 : 1; capply(); }));
    cbox.querySelectorAll("button[data-p]").forEach((b) => (b.onclick = () => { Object.assign(coach, PRESETS[+b.dataset.p][1]); capply(); }));
    toggleCoach = (on = !coachOpen) => { coachOpen = on; cbox.classList.toggle("on", on); if (on && hidden) toggleHide(); };
    cbox.querySelector(".done").onclick = () => toggleCoach(false);
    root.querySelector("button.cg").onclick = () => toggleCoach();
    cmark();
    root.querySelector("button.q").onclick = () => root.querySelector(".help").classList.toggle("on");
    const mark = () => lv.querySelectorAll("button").forEach((b) =>
      b.classList.toggle("on", b.dataset.b ? onBoard : +b.dataset.s === sims));
    lv.querySelectorAll("button[data-s]").forEach((b) => {
      b.onclick = () => { sims = +b.dataset.s; localStorage.setItem("catanAdvisorSims", sims); mark(); };
    });
    toggleBoard = () => { onBoard = !onBoard; localStorage.setItem("catanAdvisorBoard", onBoard ? "1" : "0"); mark(); place(); };
    lv.querySelector("button[data-b]").onclick = toggleBoard;
    mark();
    drag(host, root.querySelector(".h"), "catanAdvisorPos");
    document.documentElement.appendChild(host);
    // The side panel: our plan, build options and their threats, each section foldable.
    sideHost = document.createElement("div");
    sideHost.style.cssText = "position:fixed;top:12px;right:304px;z-index:2147483647;display:none";
    const sroot = sideHost.attachShadow({ mode: "open" });
    sroot.innerHTML = root.querySelector("style").outerHTML +
      `<div class="p"><div class="h"><span>Plan &amp; threats</span><button title="fold">–</button></div><div class="b"></div></div>`;
    side = sroot.querySelector(".b");
    sroot.querySelector("button").onclick = () => fold_("side");
    drag(sideHost, sroot.querySelector(".h"), "catanAdvisorSidePos");
    document.documentElement.appendChild(sideHost);
  }

  // Drag a panel by its title bar; where it was left is remembered.
  function drag(host, head, key) {
    const at = JSON.parse(localStorage.getItem(key) || "null");
    if (at && at[0] < innerWidth - 60 && at[1] < innerHeight - 30) Object.assign(host.style, { left: at[0] + "px", top: at[1] + "px", right: "auto" });
    head.onmousedown = (e) => {
      if (e.target.tagName === "BUTTON") return;
      const r = host.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
      const mv = (m) => { host.style.left = m.clientX - dx + "px"; host.style.top = m.clientY - dy + "px"; host.style.right = "auto"; };
      const up = () => {
        removeEventListener("mousemove", mv); removeEventListener("mouseup", up);
        const r2 = host.getBoundingClientRect();
        localStorage.setItem(key, JSON.stringify([Math.round(r2.left), Math.round(r2.top)]));
      };
      addEventListener("mousemove", mv); addEventListener("mouseup", up);
    };
  }

  function fold_(k) {
    fold[k] = !fold[k];
    localStorage.setItem("catanAdvisorFold", JSON.stringify(fold));
    if (lastA) show(lastA);
  }

  const sec = (k, title, tip, html) => !html ? "" :
    `<div class="st" data-k="${k}" title="${tip}">${fold[k] ? "▸" : "▾"} ${title}</div>${fold[k] ? "" : html}`;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const RES = [["brick", "#c8552b", "#fff"], ["wood", "#1f6b2a", "#fff"], ["wool", "#a5d66f", "#111"], ["grain", "#f2c230", "#111"],
    ["ore", "#8d939c", "#fff"]];

  function oppHtml(o) {
    if (!o) return "";
    const res = RES.map(([r, c, t]) => `<span style="background:${c};color:${t}">${r} ${o.res[r] ?? (r === "wood" ? o.res.lumber : 0) ?? 0}</span>`).join("");
    const hist = (o.hist || []).slice(-4).reverse().map((h) =>
      h.d.map(([r, n]) => `${n > 0 ? "+" : "−"}${Math.abs(n)} ${r}`).join(" ") + (h.why ? ` (${h.why})` : "")).join(" · ");
    const DEVCOL = { knight: "#7e57c2", vp: "#f9a825", "road building": "#8d6e63",
      "year of plenty": "#43a047", monopoly: "#e53935" };
    const dev = o.dev_hidden
      ? `${o.dev_hidden} hidden dev card${o.dev_hidden > 1 ? "s" : ""}, chance they hold each:` +
        o.dev.slice().sort((x, y) => y.any - x.any).map((d) =>
          `<div style="display:flex;align-items:center;gap:4px;margin-top:2px" title="expected ${d.mean} of them">` +
          `<span style="width:92px">${esc(d.card)}</span>` +
          `<span style="flex:1;height:8px;background:#333;border-radius:4px;overflow:hidden">` +
          `<span style="display:block;height:100%;width:${d.any}%;background:${DEVCOL[String(d.card).toLowerCase()] || "#90a4ae"}"></span></span>` +
          `<span style="width:32px;text-align:right">${d.any}%</span></div>`).join("")
      : "no hidden dev cards";
    const played = Object.entries(o.dev_played || {}).map(([k, n]) => `${n} ${esc(k)}`).join(", ");
    return `<div class="opp"><div>Opponent: ${o.cards} cards</div>` +
      `<div class="res">${res}</div>` +
      (hist ? `<div class="n">Recent: ${esc(hist)}</div>` : "") +
      `<div class="n">${dev}</div>` +
      `<div class="n">Played: ${played || "none"} · ${o.deck_left} left in deck</div></div>`;
  }

  function graph(pts) {
    if (!pts || pts.length < 2) return "";
    const W = 260, H = 44, n = pts.length;
    const xy = pts.map((p, i) => `${(i * W / (n - 1)).toFixed(1)},${(H - p * H / 100).toFixed(1)}`).join(" ");
    return `<svg width="${W}" height="${H}" style="margin:4px 0 0;background:#232837;border-radius:4px">` +
      `<line x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}" stroke="#555" stroke-dasharray="2 3"/>` +
      `<polyline points="${xy}" fill="none" stroke="#c6e26b" stroke-width="1.5"/></svg>`;
  }

  function reviewHtml(r, over) {
    if (!r) return "";
    let h = graph(r.points);
    const l = r.last;
    if (l && l.loss >= r.shown_from)
      h += `<div class="w">Last move cost ${l.loss} points: ${esc(l.played)}; best was ${esc(l.best)}` +
        (l.reasons && l.reasons.reasons.length && l.loss >= 3 ? `<div class="n">Why: ${l.reasons.reasons.slice(0, 2).map((x) => esc(x.text)).join(" ")}</div>` : "") + `</div>`;
    if (over && r.worst && r.worst.length)
      h += `<div class="opp"><div>Your costliest moves</div>` + r.worst.map((m) =>
        `<div class="n">Turn ${m.turn}: ${esc(m.played)} −${m.loss}; best was ${esc(m.best)}</div>`).join("") + "</div>";
    return h;
  }

  // One block per piece type: what it costs you now, then a row per spot with the win chance on the right.
  // A road's two corners share the two tiles it runs between: "12 ore / 6 ore" instead of both corners in full.
  function seatsHtml(seats) {  // 3-4 player games: everyone's win chance (an even share is 100 / players)
    if (!seats || seats.length < 3) return "";
    return `<div class="opp">` + seats.map((x) => `<div${x.me ? ' style="font-weight:700"' : ""}>${esc(x.name)}: ` +
      `${x.win}% · ${x.vp} VP · ${x.cards} cards</div>`).join("") + `</div>`;
  }

  function offersHtml(offers) {  // 3-4 player games: player trades worth offering now
    if (!offers || !offers.length) return "";
    return `<div class="opp"><b>Trades to offer</b>` + offers.map((o) => `<div>${esc(o.text)}: ${o.win}% ` +
      `(+${o.delta}) · ${esc(o.takers.join(", "))} would take it</div>`).join("") + `</div>`;
  }

  function shortName(text) {
    const t = text.replace(/^(Settlement|City|Road) (at |between )?/, "");
    const ends = t.split(" and ");
    if (!/^Road/.test(text) || ends.length !== 2) return t;
    const a = ends[0].split(" / "), b = ends[1].split(" / "), both = a.filter((x) => b.includes(x));
    return both.length ? `by ${both.join(" / ")}` : t;
  }

  function optionsHtml(opts, title, tip, mine) {
    if (!opts || !opts.length) return "";
    const row = (b) => `<div class="row">` + (b.i === undefined ? `<span>${esc(b.text)}</span>` :
      `<span class="opt" data-i="${b.i}" title="${esc(b.text)}">${esc(shortName(b.text))}</span>`) +
      `<span class="x">${b.roads ? `${b.roads} road${b.roads > 1 ? "s" : ""} away` : ""}${b.contested ? " ⚔" : ""}</span>` +
      `<span class="pc">${mine ? b.win : 100 - b.win}%</span></div>`;
    return opts.map((o) => `<div class="grp"><div class="gh"><b>${o.kind}</b>` +
        (o.need ? `<span class="tag need" title="${o.trade ? "or trade " + esc(o.trade) : ""}">need ${esc(o.need)}</span>` :
          `<span class="tag ok">can afford</span>`) + `</div>` +
        (o.need && o.trade ? `<div class="n">or trade ${esc(o.trade)}</div>` : "") +
        (o.none ? `<div class="n">${esc(o.none)}</div>` :
          (o.target ? `<div class="n">not reachable yet; best targets:</div>` : "") + o.best.slice(0, 2).map(row).join("")) +
        "</div>").join("");
  }

  function luckHtml(l, over) {
    if (!l || !(l.you.rolls + l.them.rolls)) return "";
    const sg = (x) => (x > 0 ? "+" : "") + x;
    const cl = (x) => x.card_luck ?? x.cards_luck, blk = (x) => (x.blocked ? ` (${x.blocked} blocked)` : "");
    let h = `<div class="n" title="Card luck: the cards your tiles' numbers paid, counting cards the robber blocked as paid, ` +
      `minus the cards they were expected to pay at Colonist's dice odds. The robber's blocked cards are shown in brackets. ` +
      `Dice: win-chance points gained from rolls against an average roll (yours minus theirs).">Card luck: you ` +
      `<span class="${cl(l.you) >= 0 ? "good" : "bad"}">${sg(cl(l.you))}</span>${blk(l.you)}, them ${sg(cl(l.them))}${blk(l.them)}` +
      ` · dice ${sg(l.dice_win)} pts</div>`;
    if (!over) return h;
    const rows = [["Card luck", (s) => sg(cl(s))], ["Cards: got / expected", (s) => `${s.got} / ${s.tile_expected ?? s.expected}`],
      ["Blocked by robber: cards (rolls)", (s) => `${s.blocked} (${s.blocked_rolls})`],
      ["Rolls (7s)", (s) => `${s.rolls} (${s.sevens})`], ["Dice luck, win pts", (s) => sg(s.win)],
      ["Discarded on own 7s", (s) => s.discard_own7], ["Discarded on their 7s", (s) => s.discard_their7],
      ["Cards stolen from", (s) => s.stolen], ["Robber blocks placed", (s) => s.blocks],
      ["Robbed back next turn", (s) => s.quick_replies]];
    h += `<details class="lk"><summary>Luck details${l.partial ? " (partial: the game was reloaded)" : ""}</summary>` +
      `<table style="width:100%;font-size:11px"><tr><td></td><td>You</td><td>Them</td></tr>` +
      rows.map(([k, f]) => `<tr><td>${k}</td><td>${f(l.you)}</td><td>${f(l.them)}</td></tr>`).join("") + "</table></details>";
    return h;
  }

  // A winning line, one numbered step per line: what to do in bold, where or which cards below it.
  const STEP = [[/^Settlement at (.*)/, "Build a settlement"], [/^City at (.*)/, "Build a city"],
    [/^Road between (.*) and (.*)/, "Build a road"], [/^Bank trade: (.*)/, "Bank trade"],
    [/^Year of Plenty: (.*)/, "Play Year of Plenty"], [/^Monopoly on (.*)/, "Play Monopoly"]];
  const stepHtml = (s, i) => {
    let what = s.text, where = "";
    for (const [re, name] of STEP) {
      const m = s.text.match(re);
      if (m) { what = name; where = m.slice(1).join(" ↔ "); if (name === "Play Monopoly") where = "on " + where; break; }
    }
    return `<div class="wstep"><span class="k">${i + 1}</span><span><b>${esc(what)}</b>` +
      (where ? `<span class="d">${esc(where)}</span>` : "") + `</span></div>`;
  };
  const stepsHtml = (steps) => !steps || !steps.length ? "" :
    `<div class="wsteps"><div class="h">You can win this turn: play these in order</div>${steps.map(stepHtml).join("")}</div>`;

  function place() {
    const c = document.getElementById("game-canvas");
    if (!ov) {
      ov = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      ov.setAttribute("class", "cab-ov");
      ov.style.cssText = "position:fixed;pointer-events:none;z-index:2147483646;overflow:hidden";
      document.documentElement.appendChild(ov);
    }
    const r = c && c.getBoundingClientRect();
    if (!r || !r.height || !onBoard || hidden || !coach.moves) { ov.style.display = "none"; return; }
    let hex = HEX * r.height, cx = CX * r.height, cy = CY * r.height;
    if (bt && bt[3] > 0) {
      const [size, x, y, sw] = bt, u = r.width / sw;
      hex = size * u; cx = x * u; cy = y * u;
    }
    const k = MINI / hex;
    Object.assign(ov.style, { display: "", left: r.left + "px", top: r.top + "px", width: r.width + "px", height: r.height + "px" });
    ov.setAttribute("viewBox", [-cx * k, -cy * k, r.width * k, r.height * k].map((v) => v.toFixed(1)).join(" "));
  }

  // Lighter ghosts for the real board than the mini-map's: thin pale rings, a slim road, a solid but small piece.
  const BOARD_GHOST = `<style>
    svg.cab-ov g.ghost [stroke-dasharray]{stroke-dasharray:none}
    svg.cab-ov g.ghost [stroke="#ffeb3b"]{stroke:#fff;stroke-width:1.1px;opacity:.85}
    svg.cab-ov g.ghost circle[stroke="#ffeb3b"]{r:6.5px}
    svg.cab-ov g.ghost line[stroke="#ffeb3b"]{stroke-width:3.6px;opacity:.5}
    svg.cab-ov g.ghost line:not([stroke="#ffeb3b"]):not([stroke="#80deea"]){stroke-width:2px;opacity:1}
    svg.cab-ov g.ghost rect{opacity:1;stroke:#fff;stroke-width:.7px;rx:1px}
    svg.cab-ov g.ghost line[stroke="#80deea"]{stroke:#e0f7fa;stroke-width:1.3px;opacity:.75}
    svg.cab-ov g.ghost circle[stroke="#80deea"]{r:2.6px;fill:#e0f7fa;stroke:none;opacity:.8}
    svg.cab-ov g.ghost text{font-size:6px;fill:#fff;stroke:none;opacity:.85}</style>`;

  function ghost(i) {
    body.querySelectorAll("svg g.ghost").forEach((g) => { g.style.display = +g.dataset.i === i ? "" : "none"; });
    if (ov) ov.querySelectorAll("g.ghost").forEach((g) => { g.style.display = +g.dataset.i === i ? "" : "none"; });
    [...body.querySelectorAll(".mv"), ...(side ? side.querySelectorAll(".opt") : [])]
      .forEach((r) => r.classList.toggle("sel", +r.dataset.i === sel));
  }

  // The search's progress on the net's instant answer (``pending``), updated in place between answers.
  function progress(a) {
    const bar = body && body.querySelector(".prog i"), t = body && body.querySelector(".prog-t");
    const p = (a && a.progress) || {}, f = p.of ? Math.min(1, (p.done || 0) / p.of) : 0;
    if (bar) bar.style.width = (100 * f).toFixed(0) + "%";
    if (t && p.of) t.textContent = `Net's instant pick; searching (${Math.min(p.done || 0, p.of)} of ${p.of} sims)…`;
  }

  // The win chance eases from the last shown value to the new one, rather than jumping.
  let shownWin = null, winAnim = 0;
  function tweenWin(to) {
    const el = body.querySelector(".win");
    if (!el || to == null) return;
    const from = shownWin == null ? to : shownWin, t0 = performance.now(), id = ++winAnim;
    const step = (t) => {
      if (id !== winAnim) return;
      const f = Math.min(1, (t - t0) / 450);
      shownWin = from + (to - from) * (1 - (1 - f) ** 3);
      el.textContent = (f < 1 ? Math.round(shownWin) : to) + "%";
      if (f < 1) requestAnimationFrame(step);
    };
    el.textContent = Math.round(from) + "%";
    requestAnimationFrame(step);
  }

  function show(a) {
    if (!panel) build();
    lastA = a; shownId = (a && a.id) || 0; pending = !!(a && a.pending);
    if (!a || !a.ok) {
      if (ov) ov.innerHTML = "";
      if (sideHost) sideHost.style.display = "none";
      body.innerHTML = `<div class="err">${esc((a && a.error) || "no data")}</div>` +
        ((a && a.warnings) || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") + (a && a.svg ? a.svg : "") +
        oppHtml(a && a.opp);
      return;
    }
    const key = a.moves.map((m) => m.text).join("|");
    if (key !== selKey) { sel = 0; selKey = key; }
    if (a.game_id && a.game_id !== localStorage.getItem("catanAdvisorGame")) {
      localStorage.setItem("catanAdvisorGame", a.game_id);
      if (coach.ask) toggleCoach(true);
    }
    const over = a.moves.length === 1 && a.moves[0].text === "Game over";
    const who = over ? "" : a.my_turn ? "Your move" : "Opponent to move (their likely move)";
    const res = a.result === 1 ? "won" : a.result === 0 ? "lost" : "";
    const overHtml = !over ? "" : `<div class="over ${res}"><div class="r ${res}">${res ? "You " + res : "Game over"}</div>` +
      (a.game_file ? `<button class="go" data-file="${esc(a.game_file)}">Open the analysis</button>` +
        `<div class="n" style="margin-top:4px">ready a few minutes after the game</div>` : "") + `</div>`;
    const anyWin = a.moves.some((m) => m.win != null);
    body.innerHTML = overHtml +
      (!coach.win ? "" : `<div>${a.win == null ? "" : `<span class="win">${shownWin == null ? a.win : Math.round(shownWin)}%</span> win chance`}</div>`) + `<div class="n">${who}</div>` + (coach.win ? seatsHtml(a.seats) : "") +
      (a.pending ? `<div class="prog"><i></i></div><div class="n prog-t">Net's instant pick; searching…</div>` :
        a.ready ? `<div class="n">Searched ahead while you waited</div>` : "") +
      (a.winning && !over && coach.moves ? stepsHtml(a.steps) : "") +
      (coach.review ? reviewHtml(a.review, over) + luckHtml(a.luck, over) : "") +
      (over || coach.moves ? "" : `<div class="hid">Move advice is off in coach mode (⚙ or Alt+C to change).</div>`) +
      (over || !coach.moves ? "" : `<div class="mh"><span>Move</span><span title="win: your win chance after the move · ` +
        `search: share of the search spent on it">${anyWin && coach.win ? "win · " : ""}search</span></div>`) +
      (over || !coach.moves ? [] : a.moves).map((m, i) => `<div class="mv${i === 0 ? " top" : ""}" data-i="${i}" title="click to keep it on the board">` +
        `${esc(m.text)}${m.wins ? `<span class="wins">WINS</span>` : i === 0 && a.moves.length > 1 ? `<span class="best">BEST</span>` : ""}` +
        `<span class="pct">${m.win != null && coach.win ? `<b>${m.win}%</b>` : ""}<i>${m.p}%</i></span>` +
        ((m.line || []).slice(1).some((x) => x.kind === "build_settlement") ? `<div class="n">pairs with ` +
          m.line.slice(1).filter((x) => x.kind === "build_settlement").map((x) => esc(x.text.replace(/^Settlement at /, ""))).join(" · ") +
          `</div>` : "") +
        `</div>`).join("") +
      (a.trades || []).map((t) => t.error ? `<div class="n">${esc(t.text)} (${esc(t.error)})</div>` :
        `<div class="opp" style="border:1px solid ${t.delta >= 0 ? "#c6e26b" : "#ef9a9a"}">${esc(t.text)}<br>` +
        `<b>${t.delta >= 0 ? "Accept" : "Decline"}</b>: ${t.accept}% after the swap vs ${t.decline}% now ` +
        `(${t.delta >= 0 ? "+" : ""}${t.delta})${t.delta < 0 ? " · worse for you" : ""}</div>`).join("") +
      (coach.moves ? offersHtml(a.offers) : "") +
      (a.svg && coach.map ? `<div class="map">${a.svg}</div>` : "") +
      (coach.cards ? oppHtml(a.opp) : "") +
      (a.warnings || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") +
      (a.legal_mismatch || []).map((w) => `<div class="w">⚠ ${esc(w)}</div>`).join("") +
      (a.notes || []).map((w) => `<div class="n">${esc(w)}</div>`).join("");
    tweenWin(a.win);
    body.classList.toggle("ob", onBoard && !!document.getElementById("game-canvas") && !vinco && !sheep);
    const go = body.querySelector(".go");
    if (go) go.onclick = () => window.open("http://127.0.0.1:8765/analysis#/game/" + encodeURIComponent(go.dataset.file), "_blank");
    const plan = a.winning && a.steps ? "" : a.line && a.line.length ? a.line.map((m, i) =>
      `<div class="row"><span class="num">${i + 1}</span><span>${esc(m.text)}</span></div>`).join("") : "";
    // Build options and threats are only worked out on your own turn: between turns (and in robber, discard or
    // forced positions) keep showing the last ones, marked as such, rather than letting the panel vanish.
    const fresh = (a.options && a.options.length) || (a.threats && a.threats.length);
    if (over) sideKeep = null;
    else if (fresh) sideKeep = { options: a.options, threats: a.threats };
    const kept = !fresh && sideKeep;
    const keptCap = `<div class="cap">from your last turn · updates on your next turn</div>`;
    side.innerHTML = fold.side || !coach.plan ? "" :
      sec("plan", a.winning ? "Win this turn" : "Our plan", a.winning ? "Play these in order to win now" : "The builds the search expects you to make with its top move", plan && `<div class="grp${a.winning ? " winl" : ""}">${plan}</div>`) +
      sec("options", "Build options", "Best spots if you had the cards now, with your win chance after building there (compare with your win chance above). Hover or click a spot to see it on the board.", ((kept ? kept.options : a.options) || []).length && (kept ? `<div class="kept">${keptCap}${optionsHtml(kept.options || [], "", "", true)}</div>` : `<div class="cap">your win chance after you build · hover to see it on the board</div>` + optionsHtml(a.options, "", "", true))) +
      sec("threats", "Their threats", "The opponent's best spots if they had the cards, with your win chance after they build there (net only). ⚔ = also one of your best spots.", ((kept ? kept.threats : a.threats) || []).length && (kept ? `<div class="kept">${keptCap}${optionsHtml(kept.threats, "", "", false)}</div>` : `<div class="cap">your win chance if they build it · ⚔ also one of your best spots</div>` + optionsHtml(a.threats, "", "", false)));
    sideHost.style.display = !hidden && coach.plan && (side.innerHTML || fold.side) ? "" : "none";
    side.querySelectorAll(".st").forEach((t) => { t.onclick = () => fold_(t.dataset.k); });
    [...body.querySelectorAll(".mv"), ...side.querySelectorAll(".opt:not(.kept .opt)")].forEach((r) => {
      const i = +r.dataset.i;
      r.onclick = () => { sel = i; show(a); };
      r.onmouseenter = () => ghost(i);
      r.onmouseleave = () => ghost(sel);
    });
    place();
    ov.innerHTML = vinco || sheep ? "" : BOARD_GHOST +
      [...body.querySelectorAll("svg g.ghost")].map((g) => g.outerHTML).join("");
    ghost(sel);
    progress(a);
  }

  function pick(i) {
    const n = (lastA && lastA.ok && lastA.moves) ? lastA.moves.length : 0;
    if (i < n) { sel = i; show(lastA); }
  }

  // Alt+H hide, Alt+B board ghost, Alt+1..4 pick a move, Alt+N next move (not while typing in the chat).
  document.addEventListener("keydown", (e) => {
    if (!e.altKey || e.ctrlKey || e.metaKey || !panel) return;
    const t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    const k = e.code, n = (lastA && lastA.moves) ? lastA.moves.length : 0;
    if (k === "KeyH") toggleHide();
    else if (k === "KeyB") toggleBoard();
    else if (k === "KeyC") toggleCoach();
    else if (/^Digit[1-4]$/.test(k)) pick(+k.slice(5) - 1);
    else if (k === "KeyN" && n) pick(sel >= 100 ? 0 : (sel + 1) % n);
    else return;
    e.preventDefault(); e.stopPropagation();
  }, true);

  setInterval(() => {
    if (panel) place();
    if (busy || (!queue.length && !matches.length && !sheepGame && panel && sims === simsSent && !pending)) return;
    const refresh = !panel || sims !== simsSent;
    simsSent = sims;
    const msg = vinco ? { vinco: true, matches, refresh, sims }
      : sheep ? { twosheep: true, ...(sheepGame ? JSON.parse(sheepGame) : {}), refresh, sims } : { frames: queue, refresh, sims };
    queue = []; matches = []; sheepGame = null;
    busy = true;
    // A slow answer (deep setup or robber search) means the shown advice is for an earlier position: dim it and hide
    // its board ghost until the new advice arrives.
    const wait = setTimeout(() => { if (body) body.classList.add("wait"); if (ov) ov.style.visibility = "hidden"; }, 400);
    chrome.runtime.sendMessage(msg, (a) => {
      clearTimeout(wait); busy = false;
      if (body) body.classList.remove("wait");
      if (ov) ov.style.visibility = "";
      if (a && a.id && a.id === shownId) { pending = !!a.pending; progress(a); } else show(a);
    });
  }, 200);
})();
