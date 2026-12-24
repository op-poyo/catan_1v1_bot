// Runs in the page: copies incoming binary WebSocket frames (Colonist) or the game's own /api/games responses
// (VINCO) to the content script. Outgoing data is untouched.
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
  if (location.hostname.endsWith("colonist.io")) {
    // Where the board is drawn: the transform of the biggest container on Colonist's PIXI stage, so the board
    // ghosts follow its scale and position in any layout or zoom.
    let req, cc, last = "", tries = 0;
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
        if (st && st.children && st.children.length) {
          const b = st.children.reduce((m, c) => ((c.children || []).length > (m.children || []).length ? c : m));
          const t = b.worldTransform;
          if (t && t.a > 0) msg = [t.a, t.tx, t.ty, app.screen.width].map((v) => (+v).toFixed(3)).join(",");
        }
      } catch {}
      if (msg !== last) { last = msg; window.postMessage({ catanAdvisor: true, board: msg }, location.origin); }
    }, 250);
  }
})();
