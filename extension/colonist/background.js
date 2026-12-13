const URL = "http://127.0.0.1:8765/frames";
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  fetch(URL, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(msg) })
    .then((r) => r.json())
    .then(reply)
    .catch(() => reply({ ok: false, error: "local helper not running: python -m catan1v1.colonist.server" }));
  return true;
});
