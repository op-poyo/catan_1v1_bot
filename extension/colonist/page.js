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
})();
