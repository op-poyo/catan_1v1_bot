const HELPER = "http://127.0.0.1:8765";
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  const url = HELPER + (msg.vinco ? "/vinco" : msg.twosheep ? "/twosheep" : "/frames");
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(msg) })
    .then((r) => r.json())
    .then(reply)
    .catch(() => reply({ ok: false, error: "local helper not running: python -m catan1v1.colonist.server" }));
  return true;
});
