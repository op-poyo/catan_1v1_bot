"use strict";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const RES_COLOR = ["#2e7d32", "#c0592b", "#9ccc65", "#f2c84b", "#9e9eab"];
const DESERT_COLOR = "#e0c9a6";
const PLAYER_COLOR = ["#e53935", "#1e88e5"];
const DEV = ["knight", "victory_point", "road_building", "year_of_plenty", "monopoly"];
const DEV_LABEL = ["Knight", "Victory point", "Road building", "Year of plenty", "Monopoly"];
const PHASE_TEXT = {
  SETUP_SETTLEMENT: "place a settlement",
  SETUP_ROAD: "place a road next to it",
  PRE_ROLL: "roll the dice (or play a dev card)",
  DISCARD: "discard cards",
  MOVE_ROBBER: "move the robber (click a hex)",
  MAIN: "build, trade, or end your turn",
  ROAD_BUILDING: "place free roads",
  DECIDE_TRADE: "respond to the trade offer",
};
const S = 56;
const SQ3 = Math.sqrt(3) / 2;
const SVG_NS = "http://www.w3.org/2000/svg";

let G = null;
let mode = null;
let pollTimer = null;
const tradeGive = [0, 0, 0, 0, 0];
const tradeGet = [0, 0, 0, 0, 0];
const resetTradeDraft = () => { tradeGive.fill(0); tradeGet.fill(0); };

const $ = (id) => document.getElementById(id);
const px = (x, y) => [x * S * SQ3, y * S * 0.5];

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function el(tag, attrs = {}, parent = null, text = null) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function h(tag, props = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "onclick") e.onclick = v;
    else if (k === "className") e.className = v;
    else if (k === "disabled") e.disabled = !!v;
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  for (const c of [].concat(children)) {
    if (c === null || c === undefined) continue;
    e.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
  }
  return e;
}

function legalOf(kind) { return (G.legal || []).filter((a) => a.kind === kind); }
function hasLegal(kind) { return legalOf(kind).length > 0; }

async function send(kind, value = null) {
  try {
    G = await api(`/api/games/${G.id}/actions`, { kind, value });
    mode = null;
    render();
    schedulePoll();
    return true;
  } catch (e) {
    alert(e.message);
    return false;
  }
}

function schedulePoll() {
  clearTimeout(pollTimer);
  if (!G || G.game_over || G.my_turn) return;
  pollTimer = setTimeout(async () => {
    try {
      const next = await api(`/api/games/${G.id}`);
      if (next.version !== G.version || next.my_turn !== G.my_turn || next.thinking !== G.thinking) {
        G = next;
        render();
      }
    } catch (e) { console.error(e); }
    schedulePoll();
  }, 400);
}

// ------------------------------------------------------------------ board
function renderBoard() {
  const svg = $("board");
  svg.innerHTML = "";
  const b = G.board;
  const vx = b.vertices.map((v) => px(v.x, v.y));
  const xs = vx.map((p) => p[0]), ys = vx.map((p) => p[1]);
  const pad = S * 1.3;
  const minX = Math.min(...xs) - pad, minY = Math.min(...ys) - pad;
  svg.setAttribute("viewBox", `${minX} ${minY} ${Math.max(...xs) - minX + pad} ${Math.max(...ys) - minY + pad}`);

  const phase = G.phase;
  const robberTargets = new Set(G.my_turn && phase === "MOVE_ROBBER" ? legalOf("MOVE_ROBBER").map((a) => a.value) : []);

  // Ports
  for (const p of b.ports) {
    const [a, c] = b.edges[p.edge].vertices;
    const mx = (vx[a][0] + vx[c][0]) / 2, my = (vx[a][1] + vx[c][1]) / 2;
    const land = b.hexes.find((hx) => hx.vertices.includes(a) && hx.vertices.includes(c));
    const [hcx, hcy] = px(land.center[0], land.center[1]);
    const nl = Math.hypot(mx - hcx, my - hcy);
    const lx = mx + ((mx - hcx) / nl) * S * 0.72, ly = my + ((my - hcy) / nl) * S * 0.72;
    el("polygon", { points: `${vx[a].join(",")} ${vx[c].join(",")} ${lx},${ly}`, fill: "#d7c49e", opacity: 0.3 }, svg);
    for (const v of [a, c]) el("line", { x1: vx[v][0], y1: vx[v][1], x2: lx, y2: ly, stroke: "#d7c49e", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    const color = p.generic ? "#fff" : RES_COLOR[p.type];
    el("circle", { cx: lx, cy: ly, r: 19, fill: color, stroke: "#5a4630", "stroke-width": 2 }, svg);
    const ratioY = p.generic ? ly + 1 : ly - 5;
    const ink = !p.generic && p.type <= 1 ? "#fff" : "#222";
    el("text", { x: lx, y: ratioY, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 11, "font-weight": 700, fill: ink }, svg, p.generic ? "3:1" : "2:1");
    if (!p.generic) el("text", { x: lx, y: ly + 8, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 9, fill: ink }, svg, RES[p.type]);
  }

  // Hexes
  for (const hx of b.hexes) {
    const pts = hx.vertices.map((v) => vx[v].join(",")).join(" ");
    const fill = hx.resource < 0 ? DESERT_COLOR : RES_COLOR[hx.resource];
    const poly = el("polygon", { points: pts, fill, stroke: "#e8dcc0", "stroke-width": 3 }, svg);
    const [cx, cy] = px(hx.center[0], hx.center[1]);
    if (hx.resource >= 0) {
      el("text", { x: cx, y: cy - S * 0.5, "text-anchor": "middle", "font-size": 10, fill: "#0008" }, svg, RES[hx.resource]);
    }
    if (hx.number) {
      el("circle", { cx, cy, r: 17, fill: "#f6efd9", stroke: "#8a7a5a" }, svg);
      const red = hx.number === 6 || hx.number === 8;
      el("text", { x: cx, y: cy + 1, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 16, "font-weight": 700, fill: red ? "#c62828" : "#222" }, svg, hx.number);
      const pips = 6 - Math.abs(7 - hx.number);
      for (let i = 0; i < pips; i++) el("circle", { cx: cx + (i - (pips - 1) / 2) * 4, cy: cy + 11, r: 1.4, fill: red ? "#c62828" : "#222" }, svg);
    }
    if (G.robber === hx.id) {
      el("ellipse", { cx: cx + 22, cy: cy - 4, rx: 7, ry: 13, fill: "#222", stroke: "#000" }, svg);
      el("circle", { cx: cx + 22, cy: cy - 18, r: 6, fill: "#222" }, svg);
    }
    if (robberTargets.has(hx.id)) {
      poly.classList.add("hex-target");
      const ring = el("polygon", { points: pts, fill: "#fff3", stroke: "#fff", "stroke-width": 4, class: "spot" }, svg);
      activate(ring, () => send("MOVE_ROBBER", hx.id), `Move robber to hex ${hx.id}`);
    }
  }

  // Roads
  b.edges.forEach((e, i) => {
    const o = G.edge_owner[i];
    if (o < 0) return;
    const [a, c] = e.vertices;
    el("line", { x1: vx[a][0], y1: vx[a][1], x2: vx[c][0], y2: vx[c][1], stroke: "#111", "stroke-width": 10, "stroke-linecap": "round" }, svg);
    el("line", { x1: vx[a][0], y1: vx[a][1], x2: vx[c][0], y2: vx[c][1], stroke: PLAYER_COLOR[o], "stroke-width": 7, "stroke-linecap": "round" }, svg);
  });

  // Buildings
  b.vertices.forEach((v, i) => {
    const o = G.vertex_owner[i];
    if (o < 0) return;
    const [x, y] = vx[i];
    if (G.vertex_level[i] === 1) {
      el("polygon", { points: `${x - 9},${y + 8} ${x + 9},${y + 8} ${x + 9},${y - 3} ${x},${y - 12} ${x - 9},${y - 3}`, fill: PLAYER_COLOR[o], stroke: "#111", "stroke-width": 2 }, svg);
    } else {
      el("polygon", { points: `${x - 13},${y + 10} ${x + 13},${y + 10} ${x + 13},${y - 4} ${x + 3},${y - 4} ${x + 3},${y - 10} ${x - 5},${y - 16} ${x - 13},${y - 10}`, fill: PLAYER_COLOR[o], stroke: "#111", "stroke-width": 2 }, svg);
    }
  });

  if (!G.my_turn) return;
  // Clickable targets
  const roadMode = phase === "SETUP_ROAD" || phase === "ROAD_BUILDING" || (phase === "MAIN" && mode === "road");
  const settleMode = phase === "SETUP_SETTLEMENT" || (phase === "MAIN" && mode === "settlement");
  const cityMode = phase === "MAIN" && mode === "city";
  if (roadMode) {
    for (const a of legalOf("PLACE_ROAD")) {
      const [p, q] = b.edges[a.value].vertices;
      const ln = el("line", { x1: vx[p][0], y1: vx[p][1], x2: vx[q][0], y2: vx[q][1], stroke: "#fff", "stroke-width": 9, "stroke-linecap": "round", class: "spot" }, svg);
      activate(ln, () => send("PLACE_ROAD", a.value), `Road ${a.value}`);
    }
  }
  if (settleMode || cityMode) {
    for (const a of legalOf(settleMode ? "PLACE_SETTLEMENT" : "BUILD_CITY")) {
      const [x, y] = vx[a.value];
      const c = el("circle", { cx: x, cy: y, r: 10, fill: "#fff", stroke: "#111", "stroke-width": 2, class: "spot" }, svg);
      activate(c, () => send(a.kind, a.value), `${a.kind === "BUILD_CITY" ? "City" : "Settlement"} at ${a.value}`);
    }
  }
}

function activate(node, fn, label) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", label);
  node.onclick = fn;
  node.onkeydown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fn();
    }
  };
}

// ------------------------------------------------------------------ panels
function renderStatus() {
  const me = G.human;
  const panel = $("status");
  panel.innerHTML = "";
  let text;
  if (G.game_over) {
    text = G.winner === null ? "Game over: draw" : G.winner === me ? "You won!" : "The bot won.";
  } else if (G.thinking || G.decider !== me) {
    text = "Bot is thinking...";
  } else {
    text = "Your turn: " + (PHASE_TEXT[G.phase] || G.phase);
    if (G.phase === "DISCARD") text += ` (${G.discard_pending[me]} more)`;
    if (G.phase === "ROAD_BUILDING") text += ` (${G.free_roads} left)`;
  }
  panel.appendChild(h("div", {}, text));
  const roll = G.last_roll ? `Last roll: ${G.last_roll[0]} + ${G.last_roll[1]} = ${G.last_roll[0] + G.last_roll[1]}` : "";
  panel.appendChild(h("div", { className: "sub" }, `Turn ${G.turn} · ${G.rules.name} · first to ${G.rules.vp_to_win} VP · bot: ${G.bot} · ${roll}`));
  if (G.error) panel.appendChild(h("div", { className: "sub", style: "color:#ff8a80" }, "Bot error: " + G.error));
}

function renderPlayers() {
  const panel = $("players");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Players"));
  G.players.forEach((p, i) => {
    const badges = [];
    if (p.longest_road) badges.push(h("span", { className: "badge" }, "Longest road"));
    if (p.largest_army) badges.push(h("span", { className: "badge" }, "Largest army"));
    const hand = i === G.human ? "" : " · " + RES.map((r, j) => `${p.hand[j]} ${r}`).join(", ");
    panel.appendChild(h("div", { className: "player" + (G.current === i && !G.game_over ? " current" : "") }, [
      h("div", {}, [
        h("div", { className: "name" }, [h("span", { className: "dot", style: `background:${PLAYER_COLOR[i]}` }), `${p.name}`, ...badges]),
        h("div", { className: "stats", style: "text-align:left" }, `${p.cards} cards${hand}`),
      ]),
      h("div", { className: "stats" }, [
        h("div", { style: "font-size:18px;font-weight:700;color:#fff" }, `${p.vp} VP`),
        h("div", {}, `${p.dev_count} dev · ${p.knights} knights · road ${p.road_length}`),
      ]),
    ]));
  });
  panel.appendChild(h("div", { className: "hint" }, `Bank: ${RES.map((r, j) => `${G.bank[j]} ${r}`).join(", ")} · dev deck ${G.dev_deck}`));
}

function renderHand() {
  const me = G.players[G.human];
  const panel = $("hand");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Your hand" + (G.my_turn && G.phase === "DISCARD" ? " (click to discard)" : "")));
  const discards = new Set(legalOf("DISCARD").map((a) => a.value));
  const row = h("div", { className: "cards" });
  RES.forEach((r, i) => {
    const can = discards.has(i);
    row.appendChild(h("div", {
      className: "card" + (can ? " clickable" : ""), style: `background:${RES_COLOR[i]}`,
      onclick: can ? () => send("DISCARD", i) : null,
    }, [h("div", { className: "n" }, me.hand[i]), h("div", { className: "l" }, r)]));
  });
  panel.appendChild(row);
  const ratios = me.ratios.map((x, i) => (x < 4 ? `${RES[i]} ${x}:1` : null)).filter(Boolean);
  panel.appendChild(h("div", { className: "hint" }, `Pieces left: ${me.roads_left} roads, ${me.settlements_left} settlements, ${me.cities_left} cities` + (ratios.length ? ` · Ports: ${ratios.join(", ")}` : "")));
}

function renderActions() {
  const panel = $("actions");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Actions"));
  const main = G.my_turn && G.phase === "MAIN";
  const toggle = (m, kind, label) => h("button", {
    className: mode === m ? "active" : "", disabled: !main || !hasLegal(kind),
    onclick: () => { mode = mode === m ? null : m; render(); },
  }, label);
  panel.appendChild(h("div", { className: "row" }, [
    h("button", { className: "primary", disabled: !hasLegal("ROLL"), onclick: () => send("ROLL") }, "Roll dice"),
    toggle("road", "PLACE_ROAD", "Road"),
    toggle("settlement", "PLACE_SETTLEMENT", "Settlement"),
    toggle("city", "BUILD_CITY", "City"),
    h("button", { disabled: !hasLegal("BUY_DEV"), onclick: () => send("BUY_DEV") }, "Buy dev card"),
    h("button", { className: "primary", disabled: !hasLegal("END_TURN"), onclick: () => send("END_TURN") }, "End turn"),
  ]));
  if (mode) panel.appendChild(h("div", { className: "hint" }, `Click a highlighted spot to build a ${mode}.`));
}

function resSelect(id, allowed) {
  const s = h("select", { id });
  RES.forEach((r, i) => { if (!allowed || allowed.has(i)) s.appendChild(h("option", { value: i }, r)); });
  return s;
}

function renderDev() {
  const me = G.players[G.human];
  const panel = $("dev");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Development cards"));
  const owned = DEV.map((_, i) => me.dev[i]).some((n) => n > 0);
  if (!owned) { panel.appendChild(h("div", { className: "hint" }, "None yet.")); return; }
  const list = h("div", { className: "row" });
  DEV.forEach((_, i) => {
    if (me.dev[i] > 0) list.appendChild(h("span", { className: "badge", style: "font-size:12px" }, `${DEV_LABEL[i]} x${me.dev[i]}` + (me.dev_new[i] ? ` (${me.dev_new[i]} new)` : "")));
  });
  panel.appendChild(list);
  const row = h("div", { className: "row" });
  row.appendChild(h("button", { disabled: !hasLegal("PLAY_KNIGHT"), onclick: () => send("PLAY_KNIGHT") }, "Play knight"));
  row.appendChild(h("button", { disabled: !hasLegal("PLAY_ROAD_BUILDING"), onclick: () => send("PLAY_ROAD_BUILDING") }, "Road building"));
  panel.appendChild(row);
  if (hasLegal("PLAY_YEAR_OF_PLENTY")) {
    const a = resSelect("yop-a"), b = resSelect("yop-b");
    panel.appendChild(h("div", { className: "row" }, ["Year of plenty:", a, b, h("button", {
      onclick: () => {
        const pair = [Number(a.value), Number(b.value)].sort();
        if (!legalOf("PLAY_YEAR_OF_PLENTY").some((x) => x.value[0] === pair[0] && x.value[1] === pair[1])) return alert("Bank can't supply that");
        send("PLAY_YEAR_OF_PLENTY", pair);
      },
    }, "Play")]));
  }
  if (hasLegal("PLAY_MONOPOLY")) {
    const m = resSelect("mono");
    panel.appendChild(h("div", { className: "row" }, ["Monopoly:", m, h("button", { onclick: () => send("PLAY_MONOPOLY", Number(m.value)) }, "Play")]));
  }
}

function renderTrade() {
  const me = G.players[G.human];
  const panel = $("trade");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Trade"));
  const bank = legalOf("BANK_TRADE");
  const gives = new Set(bank.map((a) => a.value[0]));
  if (bank.length) {
    const g = resSelect("bank-give", gives), t = h("select", { id: "bank-get" });
    const btn = h("button", {
      onclick: () => {
        const v = [Number(g.value), Number(t.value)];
        if (!bank.some((a) => a.value[0] === v[0] && a.value[1] === v[1])) return alert("Not a legal bank trade");
        send("BANK_TRADE", v);
      },
    });
    const syncGet = () => {
      const give = Number(g.value);
      const gets = new Set(bank.filter((a) => a.value[0] === give).map((a) => a.value[1]));
      t.replaceChildren(...resSelect("", gets).children);
      btn.textContent = `Trade ${me.ratios[give]}:1`;
      btn.disabled = !gets.size;
    };
    g.onchange = syncGet;
    syncGet();
    panel.appendChild(h("div", { className: "row" }, ["Bank: give", g, "get", t, btn]));
  } else {
    panel.appendChild(h("div", { className: "hint" }, "Bank trades: not available right now."));
  }

  const canPropose = G.my_turn && G.phase === "MAIN" && G.rules.player_trades && G.trades_proposed < G.rules.max_trade_proposals_per_turn;
  if (!G.rules.player_trades) return;
  panel.appendChild(h("div", { className: "hint", style: "margin-top:8px" }, `Offer the bot a trade (${G.rules.max_trade_proposals_per_turn - G.trades_proposed} offers left this turn):`));
  const counter = (arr, i, max) => h("span", { className: "counter" }, [
    h("button", { onclick: () => { arr[i] = Math.max(0, arr[i] - 1); renderTrade(); } }, "-"),
    h("span", {}, arr[i]),
    h("button", { onclick: () => { arr[i] = Math.min(max, arr[i] + 1); renderTrade(); } }, "+"),
  ]);
  const table = h("div");
  RES.forEach((r, i) => {
    table.appendChild(h("div", { className: "row" }, [
      h("span", { className: "res-label" }, r), "give", counter(tradeGive, i, me.hand[i]), "get", counter(tradeGet, i, 19),
    ]));
  });
  panel.appendChild(table);
  panel.appendChild(h("button", {
    disabled: !canPropose,
    onclick: async () => {
      if (await send("PROPOSE_TRADE", [tradeGive.slice(), tradeGet.slice()])) {
        resetTradeDraft();
        renderTrade();
      }
    },
  }, "Propose trade"));
}

function renderIncoming() {
  const panel = $("trade-incoming");
  const show = G.phase === "DECIDE_TRADE" && G.pending_trade;
  panel.classList.toggle("hidden", !show);
  if (!show) return;
  panel.innerHTML = "";
  const [give, get] = G.pending_trade;
  const fmt = (c) => c.map((n, i) => (n ? `${n} ${RES[i]}` : null)).filter(Boolean).join(", ");
  const proposer = G.players[G.current].name;
  panel.appendChild(h("h3", {}, "Trade offer"));
  panel.appendChild(h("div", { className: "offer" }, `${proposer} gives ${fmt(give)} and wants ${fmt(get)}.`));
  if (G.my_turn) {
    panel.appendChild(h("div", { className: "row" }, [
      h("button", { className: "primary", disabled: !hasLegal("ACCEPT_TRADE"), onclick: () => send("ACCEPT_TRADE") }, "Accept"),
      h("button", { onclick: () => send("REJECT_TRADE") }, "Reject"),
    ]));
  } else {
    panel.appendChild(h("div", { className: "hint" }, "Waiting for the bot to respond..."));
  }
}

function renderLog() {
  const panel = $("log");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Log"));
  const box = h("div", { className: "entries" });
  for (const e of G.log.slice().reverse()) box.appendChild(h("div", { className: `p${e.player}` }, e.text));
  panel.appendChild(box);
}

function render() {
  if (!G) return;
  if (!G.my_turn || G.phase !== "MAIN") mode = null;
  renderBoard();
  renderStatus();
  renderPlayers();
  renderHand();
  renderActions();
  renderIncoming();
  renderDev();
  renderTrade();
  renderLog();
}

async function init() {
  const opts = await api("/api/options");
  for (const b of opts.bots) $("opt-bot").appendChild(h("option", { value: b }, b));
  $("opt-bot").value = "mcts";
  for (const r of Object.keys(opts.rules)) $("opt-rules").appendChild(h("option", { value: r }, r));
  $("new-game").onsubmit = async (ev) => {
    ev.preventDefault();
    const f = new FormData(ev.target);
    const body = {
      bot: f.get("bot"), rules: f.get("rules"), human_seat: Number(f.get("human_seat")),
      think_time: Number(f.get("think_time")) || 1.0,
    };
    if (f.get("seed")) body.seed = Number(f.get("seed"));
    G = await api("/api/games", body);
    mode = null;
    resetTradeDraft();
    history.replaceState(null, "", `?game=${G.id}`);
    render();
    schedulePoll();
  };
  const id = new URLSearchParams(location.search).get("game");
  if (id) {
    try { G = await api(`/api/games/${id}`); render(); schedulePoll(); return; } catch (e) { /* start fresh */ }
  }
  $("new-game").requestSubmit();
}

init();
