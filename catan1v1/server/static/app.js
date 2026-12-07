"use strict";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const RES_COLOR = ["#2f8a35", "#cf5a2c", "#8cc63f", "#eeb422", "#8e939e"];
const TILE_TOP = ["#4caf50", "#e8794a", "#b2df6a", "#f9d34f", "#b8bcc6"];
const TILE_EDGE = ["#1f6324", "#9c3d17", "#5f9426", "#b8860b", "#5f646e"];
const DESERT_COLOR = "#dcc68e";
const PLAYER_COLOR = ["#e53935", "#1e6fd9"];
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
  boardDefs(svg);

  const phase = G.phase;
  const robberTargets = new Set(G.my_turn && phase === "MOVE_ROBBER" ? legalOf("MOVE_ROBBER").map((a) => a.value) : []);
  const centre = (hx) => px(hx.center[0], hx.center[1]);
  const hexPoints = (hx, k) => {
    const [cx, cy] = centre(hx);
    return hx.vertices.map((v) => `${cx + (vx[v][0] - cx) * k},${cy + (vx[v][1] - cy) * k}`).join(" ");
  };

  // Surf glow and sandy coast behind the island; tile gaps show the sand.
  const surf = el("g", { filter: "url(#surf)" }, svg);
  for (const hx of b.hexes) el("polygon", { points: hexPoints(hx, 1.3), fill: "#8fe3ff" }, surf);
  for (const hx of b.hexes) el("polygon", { points: hexPoints(hx, 1.16), fill: "#e8cf98" }, svg);

  // Harbours: wooden piers to the two port vertices and a marker out at sea.
  for (const p of b.ports) {
    const [a, c] = b.edges[p.edge].vertices;
    const mx = (vx[a][0] + vx[c][0]) / 2, my = (vx[a][1] + vx[c][1]) / 2;
    const land = b.hexes.find((hx) => hx.vertices.includes(a) && hx.vertices.includes(c));
    const [hcx, hcy] = centre(land);
    const nl = Math.hypot(mx - hcx, my - hcy);
    const lx = mx + ((mx - hcx) / nl) * S * 0.78, ly = my + ((my - hcy) / nl) * S * 0.78;
    for (const v of [a, c]) {
      el("line", { x1: vx[v][0], y1: vx[v][1], x2: lx, y2: ly, stroke: "#5d3a1a", "stroke-width": 6, "stroke-linecap": "round" }, svg);
      el("line", { x1: vx[v][0], y1: vx[v][1], x2: lx, y2: ly, stroke: "#a8743f", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    }
    const g = el("g", { filter: "url(#shadow)" }, svg);
    el("circle", { cx: lx, cy: ly, r: 19, fill: p.generic ? "#fbf6ea" : `url(#tile-${p.type})`, stroke: "#fff", "stroke-width": 2.5 }, g);
    if (p.generic) {
      el("text", { x: lx, y: ly + 1, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 12, "font-weight": 800, fill: "#22313f" }, g, "3:1");
    } else {
      icon(g, p.type, lx, ly - 5, 0.55);
      el("text", { x: lx, y: ly + 10, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 10, "font-weight": 800, fill: "#fff", stroke: "#0006", "stroke-width": 2.5, "paint-order": "stroke" }, g, "2:1");
    }
  }

  // Terrain tiles with icon and number token.
  for (const hx of b.hexes) {
    const [cx, cy] = centre(hx);
    const r = hx.resource;
    const poly = el("polygon", { points: hexPoints(hx, 0.94), fill: r < 0 ? "url(#tile-desert)" : `url(#tile-${r})`, stroke: r < 0 ? "#bfa56a" : TILE_EDGE[r], "stroke-width": 3, "stroke-linejoin": "round" }, svg);
    el("polygon", { points: hexPoints(hx, 0.86), fill: "none", stroke: "#ffffff", "stroke-opacity": 0.18, "stroke-width": 2 }, svg);
    icon(svg, r, cx, cy - S * (hx.number ? 0.42 : 0.05), hx.number ? 0.9 : 1.4);
    if (hx.number) {
      const pips = 6 - Math.abs(7 - hx.number);
      const red = pips === 5;
      const ink = red ? "#c62828" : "#1f3a2b";
      const tok = el("g", { filter: "url(#shadow)" }, svg);
      el("rect", { x: cx - 16, y: cy - 6, width: 32, height: 32, rx: 6, fill: "#fbf4e0", stroke: "#cdbb8c", "stroke-width": 1.5 }, tok);
      el("text", { x: cx, y: cy + 8, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 12 + pips * 1.4, "font-weight": 800, fill: ink }, tok, hx.number);
      for (let i = 0; i < pips; i++) el("circle", { cx: cx + (i - (pips - 1) / 2) * 4.2, cy: cy + 21, r: 1.5, fill: ink }, tok);
    }
    if (G.robber === hx.id) {
      el("polygon", { points: hexPoints(hx, 0.94), fill: "#000", opacity: 0.32 }, svg);
      const rx = cx + (hx.number ? 25 : 0), ry = cy + (hx.number ? 6 : 4);
      const pawn = el("g", { filter: "url(#shadow)" }, svg);
      el("path", { d: `M${rx - 9},${ry + 12} Q${rx - 9},${ry - 4} ${rx - 4},${ry - 8} L${rx + 4},${ry - 8} Q${rx + 9},${ry - 4} ${rx + 9},${ry + 12} Z`, fill: "url(#robber)", stroke: "#111", "stroke-width": 1.5 }, pawn);
      el("circle", { cx: rx, cy: ry - 14, r: 6.5, fill: "url(#robber)", stroke: "#111", "stroke-width": 1.5 }, pawn);
    }
    if (robberTargets.has(hx.id)) {
      poly.classList.add("hex-target");
      const ring = el("polygon", { points: hexPoints(hx, 0.94), fill: "#fff3", stroke: "#fff", "stroke-width": 4, class: "spot" }, svg);
      activate(ring, () => send("MOVE_ROBBER", hx.id), `Move robber to hex ${hx.id}`);
    }
  }

  // Roads, shortened so they meet the buildings cleanly.
  const shrink = (p, q, d) => {
    const L = Math.hypot(q[0] - p[0], q[1] - p[1]);
    return [p[0] + ((q[0] - p[0]) / L) * d, p[1] + ((q[1] - p[1]) / L) * d];
  };
  b.edges.forEach((e, i) => {
    const o = G.edge_owner[i];
    if (o < 0) return;
    const [a, c] = e.vertices;
    const p = shrink(vx[a], vx[c], 7), q = shrink(vx[c], vx[a], 7);
    const g = el("g", { filter: "url(#shadow)" }, svg);
    el("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: "#1b1b1b", "stroke-width": 11, "stroke-linecap": "round" }, g);
    el("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: PLAYER_COLOR[o], "stroke-width": 7, "stroke-linecap": "round" }, g);
  });

  // Settlements and cities.
  b.vertices.forEach((v, i) => {
    const o = G.vertex_owner[i];
    if (o < 0) return;
    const [x, y] = vx[i];
    const g = el("g", { filter: "url(#shadow)" }, svg);
    const pts = G.vertex_level[i] === 1
      ? `${x - 10},${y + 9} ${x + 10},${y + 9} ${x + 10},${y - 3} ${x},${y - 13} ${x - 10},${y - 3}`
      : `${x - 15},${y + 11} ${x + 15},${y + 11} ${x + 15},${y - 4} ${x + 3},${y - 4} ${x + 3},${y - 11} ${x - 6},${y - 19} ${x - 15},${y - 11}`;
    el("polygon", { points: pts, fill: PLAYER_COLOR[o], stroke: "#1b1b1b", "stroke-width": 2.2, "stroke-linejoin": "round" }, g);
  });

  if (!G.my_turn) return;
  // Clickable targets
  const roadMode = phase === "SETUP_ROAD" || phase === "ROAD_BUILDING" || (phase === "MAIN" && mode === "road");
  const settleMode = phase === "SETUP_SETTLEMENT" || (phase === "MAIN" && mode === "settlement");
  const cityMode = phase === "MAIN" && mode === "city";
  if (roadMode) {
    for (const a of legalOf("PLACE_ROAD")) {
      const [p, q] = b.edges[a.value].vertices;
      const ln = el("line", { x1: vx[p][0], y1: vx[p][1], x2: vx[q][0], y2: vx[q][1], stroke: "#fff", "stroke-width": 8, "stroke-linecap": "round", class: "spot" }, svg);
      activate(ln, () => send("PLACE_ROAD", a.value), `Road ${a.value}`);
    }
  }
  if (settleMode || cityMode) {
    for (const a of legalOf(settleMode ? "PLACE_SETTLEMENT" : "BUILD_CITY")) {
      const [x, y] = vx[a.value];
      const c = el("circle", { cx: x, cy: y, r: 6.5, fill: "#fff", stroke: "#1b1b1b", "stroke-width": 1.8, class: "spot" }, svg);
      activate(c, () => send(a.kind, a.value), `${a.kind === "BUILD_CITY" ? "City" : "Settlement"} at ${a.value}`);
    }
  }
}

function boardDefs(svg) {
  const defs = el("defs", {}, svg);
  const grad = (id, top, bottom) => {
    const g = el("linearGradient", { id, x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
    el("stop", { offset: "0%", "stop-color": top }, g);
    el("stop", { offset: "100%", "stop-color": bottom }, g);
  };
  TILE_TOP.forEach((top, i) => grad(`tile-${i}`, top, RES_COLOR[i]));
  grad("tile-desert", "#f1e2b4", DESERT_COLOR);
  grad("robber", "#7d828c", "#2c2f36");
  const surf = el("filter", { id: "surf", x: "-20%", y: "-20%", width: "140%", height: "140%" }, defs);
  el("feGaussianBlur", { stdDeviation: 7 }, surf);
  const sh = el("filter", { id: "shadow", x: "-30%", y: "-30%", width: "160%", height: "160%" }, defs);
  el("feDropShadow", { dx: 0, dy: 1.5, stdDeviation: 1.2, "flood-color": "#000", "flood-opacity": 0.45 }, sh);
}

// Simple resource glyphs drawn around (0, 0), roughly 28 units wide at scale 1.
function icon(parent, r, x, y, s = 1) {
  const g = el("g", { transform: `translate(${x},${y}) scale(${s})` }, parent);
  if (r === 0) {
    for (const dx of [-7, 7]) {
      el("rect", { x: dx - 1.5, y: 4, width: 3, height: 6, fill: "#6b4423" }, g);
      el("polygon", { points: `${dx},-12 ${dx - 7},0 ${dx + 7},0`, fill: "#1e5e24" }, g);
      el("polygon", { points: `${dx},-6 ${dx - 8},5 ${dx + 8},5`, fill: "#174d1c" }, g);
    }
  } else if (r === 1) {
    const rows = [[-12, -6, 11], [-6, 0, 11], [-12, 6, 11]];
    for (const [x0, y0, w] of rows) {
      for (let k = 0; k < 2; k++) el("rect", { x: x0 + k * 12, y: y0 - 2, width: w, height: 5, rx: 1, fill: "#f0a27a", stroke: "#7e2f12", "stroke-width": 1 }, g);
    }
  } else if (r === 2) {
    for (const [cx, cy] of [[-5, -2], [1, -4], [6, -1], [-1, 2], [4, 3]]) el("circle", { cx, cy, r: 5, fill: "#fdfdf8" }, g);
    el("ellipse", { cx: -11, cy: -2, rx: 3.5, ry: 3, fill: "#3a3a3a" }, g);
    for (const lx of [-4, 4]) el("rect", { x: lx - 1, y: 6, width: 2, height: 5, fill: "#3a3a3a" }, g);
  } else if (r === 3) {
    for (const dx of [-6, 0, 6]) {
      el("line", { x1: dx, y1: 11, x2: dx, y2: -10, stroke: "#9a6b0c", "stroke-width": 1.5 }, g);
      for (let k = 0; k < 3; k++) {
        const yy = -8 + k * 5;
        el("ellipse", { cx: dx - 2, cy: yy, rx: 1.8, ry: 3, fill: "#c98e12", transform: `rotate(-30 ${dx - 2} ${yy})` }, g);
        el("ellipse", { cx: dx + 2, cy: yy, rx: 1.8, ry: 3, fill: "#c98e12", transform: `rotate(30 ${dx + 2} ${yy})` }, g);
      }
    }
  } else if (r === 4) {
    el("polygon", { points: "-13,9 -6,-6 0,2 5,-10 13,9", fill: "#5f6470", stroke: "#3d414a", "stroke-width": 1, "stroke-linejoin": "round" }, g);
    el("polygon", { points: "5,-10 8,-3 2,-2", fill: "#eef0f3" }, g);
    el("polygon", { points: "-6,-6 -4,-1 -8,-1", fill: "#eef0f3" }, g);
  } else {
    el("rect", { x: -3, y: -12, width: 6, height: 22, rx: 3, fill: "#5f8f3a" }, g);
    el("path", { d: "M-3,0 h-5 v-7", fill: "none", stroke: "#5f8f3a", "stroke-width": 4, "stroke-linecap": "round" }, g);
    el("path", { d: "M3,3 h5 v-8", fill: "none", stroke: "#5f8f3a", "stroke-width": 4, "stroke-linecap": "round" }, g);
  }
  return g;
}

function iconSvg(r) {
  const s = document.createElementNS(SVG_NS, "svg");
  s.setAttribute("viewBox", "-15 -14 30 28");
  s.setAttribute("class", "res-icon");
  icon(s, r, 0, 0, 1);
  return s;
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
        h("div", { className: "vp" }, `${p.vp} VP`),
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
  const discarding = G.my_turn && G.phase === "DISCARD";
  const trading = canTrade();
  panel.appendChild(h("h3", {}, discarding ? "Your hand: click to discard" : trading ? "Your hand: click to offer" : "Your hand"));
  const discards = new Set(legalOf("DISCARD").map((a) => a.value));
  const row = h("div", { className: "cards" });
  RES.forEach((r, i) => {
    const left = me.hand[i] - tradeGive[i];
    const can = discarding ? discards.has(i) : trading && left > 0;
    const onclick = !can ? null : discarding ? () => send("DISCARD", i) : () => { tradeGive[i] += 1; renderHand(); renderTrade(); };
    row.appendChild(h("div", {
      className: "card" + (can ? " clickable" : "") + (left <= 0 ? " empty" : ""),
      style: `background:linear-gradient(${TILE_TOP[i]}, ${RES_COLOR[i]})`, onclick, title: r,
    }, [
      h("div", { className: "rate" + (me.ratios[i] < 4 ? " port" : "") }, `${me.ratios[i]}:1`),
      iconSvg(i), h("div", { className: "n" }, discarding ? me.hand[i] : left), h("div", { className: "l" }, r),
    ]));
  });
  panel.appendChild(row);
  panel.appendChild(h("div", { className: "hint" }, `Pieces left: ${me.roads_left} roads · ${me.settlements_left} settlements · ${me.cities_left} cities`));
}

const COSTS = { road: [1, 1, 0, 0, 0], settlement: [1, 1, 1, 1, 0], city: [0, 0, 0, 2, 3], dev: [0, 0, 1, 1, 1] };

function costPips(cost) {
  const s = h("span", { className: "cost" });
  cost.forEach((n, i) => { for (let k = 0; k < n; k++) s.appendChild(h("i", { style: `background:${RES_COLOR[i]}`, title: RES[i] })); });
  return s;
}

function renderActions() {
  const panel = $("actions");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Actions"));
  const main = G.my_turn && G.phase === "MAIN";
  const build = (m, kind, label) => h("button", {
    className: "build" + (mode === m ? " active" : ""), disabled: !main || !hasLegal(kind),
    onclick: () => { mode = mode === m ? null : m; render(); },
  }, [h("span", {}, label), costPips(COSTS[m])]);
  panel.appendChild(h("div", { className: "turn-row" }, [
    h("button", { className: "primary big", disabled: !hasLegal("ROLL"), onclick: () => send("ROLL") }, "Roll dice"),
    h("button", { className: "primary big", disabled: !hasLegal("END_TURN"), onclick: () => send("END_TURN") }, "End turn"),
  ]));
  panel.appendChild(h("div", { className: "build-grid" }, [
    build("road", "PLACE_ROAD", "Road"),
    build("settlement", "PLACE_SETTLEMENT", "Settlement"),
    build("city", "BUILD_CITY", "City"),
    h("button", { className: "build", disabled: !hasLegal("BUY_DEV"), onclick: () => send("BUY_DEV") }, [h("span", {}, "Dev card"), costPips(COSTS.dev)]),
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

function canTrade() {
  return !!G && G.my_turn && G.phase === "MAIN" && (hasLegal("BANK_TRADE") || hasLegal("PROPOSE_TRADE"));
}

function chips(counts, onclick) {
  const tray = h("div", { className: "tray" });
  counts.forEach((n, i) => {
    if (!n) return;
    tray.appendChild(h("button", {
      className: "chip", style: `background:linear-gradient(${TILE_TOP[i]}, ${RES_COLOR[i]})`,
      disabled: !onclick, onclick: onclick ? () => onclick(i) : null, title: onclick ? `Remove one ${RES[i]}` : RES[i],
    }, [iconSvg(i), h("span", {}, n)]));
  });
  return tray;
}

// A bank trade is one resource given in multiples of its rate, for that many other cards.
function bankPlan() {
  const me = G.players[G.human];
  const kinds = tradeGive.map((n, i) => (n ? i : -1)).filter((i) => i >= 0);
  if (kinds.length !== 1) return null;
  const r = kinds[0], q = me.ratios[r];
  const want = tradeGet.reduce((x, y) => x + y, 0);
  if (!want || tradeGet[r] || tradeGive[r] !== want * q) return null;
  const plan = [];
  tradeGet.forEach((n, i) => { for (let k = 0; k < n; k++) plan.push([r, i]); });
  const legal = legalOf("BANK_TRADE");
  return plan.every(([a, b]) => legal.some((x) => x.value[0] === a && x.value[1] === b)) ? plan : null;
}

async function bankTrade(plan) {
  for (const v of plan) if (!(await send("BANK_TRADE", v))) return;
  resetTradeDraft();
  render();
}

function renderTrade() {
  const me = G.players[G.human];
  const panel = $("trade");
  panel.innerHTML = "";
  panel.appendChild(h("h3", {}, "Trade"));
  if (!canTrade()) {
    resetTradeDraft();
    panel.appendChild(h("div", { className: "hint" }, "Trading opens on your turn after you roll."));
    return;
  }
  const redraw = () => { renderHand(); renderTrade(); };
  const giveN = tradeGive.reduce((x, y) => x + y, 0), getN = tradeGet.reduce((x, y) => x + y, 0);
  panel.appendChild(h("div", { className: "trade-box" }, [
    h("div", { className: "trade-label" }, "You give"),
    giveN ? chips(tradeGive, (i) => { tradeGive[i] -= 1; redraw(); }) : h("div", { className: "tray placeholder" }, "Click cards in your hand"),
    h("div", { className: "trade-label" }, "You get"),
    getN ? chips(tradeGet, (i) => { tradeGet[i] -= 1; redraw(); }) : h("div", { className: "tray placeholder" }, "Pick resources below"),
    h("div", { className: "picker" }, RES.map((r, i) => h("button", {
      className: "pick", style: `background:linear-gradient(${TILE_TOP[i]}, ${RES_COLOR[i]})`, title: `Ask for ${r}`,
      disabled: tradeGive[i] > 0, onclick: () => { tradeGet[i] += 1; redraw(); },
    }, [iconSvg(i), h("span", {}, "+")]))),
  ]));

  const plan = bankPlan();
  const kinds = tradeGive.map((n, i) => (n ? i : -1)).filter((i) => i >= 0);
  const rate = kinds.length === 1 ? me.ratios[kinds[0]] : null;
  const left = G.rules.max_trade_proposals_per_turn - G.trades_proposed;
  const canOffer = G.rules.player_trades && hasLegal("PROPOSE_TRADE") && giveN > 0 && getN > 0;
  panel.appendChild(h("div", { className: "trade-actions" }, [
    h("button", { disabled: !giveN && !getN, onclick: () => { resetTradeDraft(); redraw(); } }, "Clear"),
    h("button", { className: "bank", disabled: !plan, onclick: () => bankTrade(plan) }, rate ? `Bank ${rate}:1` : "Bank"),
    G.rules.player_trades ? h("button", {
      className: "primary", disabled: !canOffer,
      onclick: async () => {
        if (await send("PROPOSE_TRADE", [tradeGive.slice(), tradeGet.slice()])) { resetTradeDraft(); render(); }
      },
    }, `Offer to bot (${left})`) : null,
  ]));
  const tip = rate && !plan ? `Bank rate for ${RES[kinds[0]]} is ${rate}:1. Give ${rate} per card you ask for.` : "Bank: give one resource at its rate. Bot: any mix you like.";
  panel.appendChild(h("div", { className: "hint" }, tip));
}

function renderIncoming() {
  const panel = $("trade-incoming");
  const show = G.phase === "DECIDE_TRADE" && G.pending_trade;
  panel.classList.toggle("hidden", !show);
  if (!show) return;
  panel.innerHTML = "";
  const [give, get] = G.pending_trade;
  const proposer = G.players[G.current].name;
  panel.appendChild(h("h3", {}, `Trade offer from ${proposer}`));
  panel.appendChild(h("div", { className: "trade-box" }, [
    h("div", { className: "trade-label" }, G.my_turn ? "You get" : `${proposer} gives`), chips(give),
    h("div", { className: "trade-label" }, G.my_turn ? "You give" : `${proposer} wants`), chips(get),
  ]));
  if (G.my_turn) {
    panel.appendChild(h("div", { className: "trade-actions" }, [
      h("button", { className: "reject", onclick: () => send("REJECT_TRADE") }, "Reject"),
      h("button", { className: "accept", disabled: !hasLegal("ACCEPT_TRADE"), onclick: () => send("ACCEPT_TRADE") }, "Accept"),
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
