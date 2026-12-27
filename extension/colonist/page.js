// Runs in the page: copies incoming binary WebSocket frames (Colonist) or the game's own /api/games responses
// (VINCO), or TwoSheep's own decoded game object, to the content script. Outgoing data is untouched.
(() => {
  if (window.__catanAdvisor) return;
  window.__catanAdvisor = true;
  const Native = window.WebSocket;
  const post = (buf) => {
    const b = new Uint8Array(buf);
    let s = "";
    for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
    window.postMessage({ catanAdvisor: true, frame: btoa(s) }, location.origin);
  };
  function Hooked(...args) {
    const ws = new Native(...args);
    ws.addEventListener("message", (e) => {
      if (e.data instanceof ArrayBuffer) post(e.data);
      else if (e.data instanceof Blob) e.data.arrayBuffer().then(post);
    });
    return ws;
  }
  Hooked.prototype = Native.prototype;
  Object.assign(Hooked, Native);
  window.WebSocket = Hooked;
  if (location.hostname === "catan.dcog.com") {
    const nativeFetch = window.fetch;
    window.fetch = async (...args) => {
      const res = await nativeFetch(...args);
      try {
        const url = new URL(typeof args[0] === "string" ? args[0] : args[0].url, location.href);
        if (url.origin === location.origin && /^\/api\/games(\/[^/]+(\/actions)?)?$/.test(url.pathname)) {
          res.clone().text().then((t) => window.postMessage({ catanAdvisor: true, match: t }, location.origin));
        }
      } catch {}
      return res;
    };
  }
  if (location.hostname === "twosheep.io") {
    // TwoSheep decodes its game in the page; read it (and the viewer's colour) from the React props of the game view.
    let last = "";
    const big = (k, v) => (typeof v === "bigint" ? Number(v) : v instanceof Uint8Array ? undefined : v);
    setInterval(() => {
      try {
        const el = document.getElementById("root");
        const key = el && Object.keys(el).find((k) => k.startsWith("__reactContainer"));
        if (!key) return;
        let f = el[key];
        if (f.stateNode && f.stateNode.current) f = f.stateNode.current;
        const stack = [f];
        let game = null, viewer = null;
        while (stack.length && (!game || viewer == null)) {
          const n = stack.pop(), p = n.memoizedProps;
          if (p && typeof p === "object") {
            if (!game && p.game && typeof p.game.toProto === "function" && typeof p.game.getFlowState === "function") game = p.game;
            if (viewer == null && typeof p.viewerColor === "number" && p.viewerColor > 0) viewer = p.viewerColor;
          }
          if (n.child) stack.push(n.child);
          if (n.sibling) stack.push(n.sibling);
        }
        if (!game) return;
        const s = JSON.stringify({ game: game.toProto(), viewer }, big);
        if (s !== last) { last = s; window.postMessage({ catanAdvisor: true, sheep: s }, location.origin); }
      } catch {}
    }, 300);
  }
  if (location.hostname.endsWith("colonist.io")) {
    // Where the board is drawn: the land tiles' faces on Colonist's PIXI stage (their mean centre is the centre
    // tile, their spacing gives the hex size), so the board ghosts follow its scale and position in any layout or zoom.
    let req, cc, tiles = [], last = "", tries = 0;
    const faces = (root) => {
      const out = [];
      const walk = (o) => {
        for (const c of o.children || []) {
          let n = "";
          try { n = (c.texture && c.texture.textureCacheIds && c.texture.textureCacheIds[0]) || ""; } catch {}
          if (/^tile_(?!shore).*_empty$/.test(n)) out.push(c);
          else walk(c);
        }
      };
      walk(root);
      return out;
    };
    const find = () => {
      if (!req) {
        const key = Object.keys(window).find((k) => k.startsWith("webpackChunk"));
        if (!key) return null;
        window[key].push([["catanAdvisor" + Math.random()], {}, (r) => { req = r; }]);
        if (!req) return null;
      }
      for (const id of Object.keys(req.m || {})) {
        if (!String(req.m[id]).includes("canvasController")) continue;
        let ex;
        try { ex = req(id); } catch { continue; }
        if (!ex || typeof ex !== "object") continue;
        for (const k of Object.keys(ex)) {
          let v;
          try { v = ex[k]; } catch { continue; }
          if (v && typeof v === "object" && v.canvasController && "app" in v.canvasController) return v.canvasController;
        }
      }
      return null;
    };
    setInterval(() => {
      let msg = "";
      try {
        if (!cc && tries++ % 8 === 0) cc = find();
        const app = cc && cc.app, st = app && app.stage;
        if (st && (tiles.length < 3 || tiles.some((t) => t.destroyed || !t.parent))) tiles = faces(st);
        if (tiles.length >= 3) {
          const c = tiles.map((t) => { const b = t.getBounds(); return [b.x + b.width / 2, b.y + b.height / 2]; });
          const x = c.reduce((s, p) => s + p[0], 0) / c.length, y = c.reduce((s, p) => s + p[1], 0) / c.length;
          let d = Infinity;
          for (const p of c) for (const q of c) { const e = Math.hypot(p[0] - q[0], p[1] - q[1]); if (e > 1 && e < d) d = e; }
          if (d < Infinity) msg = [d / Math.sqrt(3), x, y, app.screen.width].map((v) => (+v).toFixed(3)).join(",");
        }
      } catch {}
      if (msg !== last) { last = msg; window.postMessage({ catanAdvisor: true, board: msg }, location.origin); }
    }, 250);
  }
})();
