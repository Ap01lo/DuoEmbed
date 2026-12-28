"use strict";
// Local only: never transmit, persist, or render file contents as HTML.
(() => {
  const get = (id) => document.getElementById(id);
  const picker = get("file"),
    status = get("status"),
    index = get("frame"),
    display = get("viewer");
  let data,
    revision = 0;
  function clear() {
    revision++;
    data = null;
    display.hidden = true;
    picker.value = "";
    status.textContent = "";
    for (const c of display.querySelectorAll("canvas"))
      c.getContext("2d").clearRect(0, 0, c.width, c.height);
    for (const p of display.querySelectorAll("output")) p.textContent = "";
  }
  function valid(x, width) {
    return (
      Array.isArray(x) &&
      x.every(
        (pair) =>
          Array.isArray(pair) &&
          pair.length === 2 &&
          pair.every(
            (row) =>
              Array.isArray(row) &&
              row.length === width &&
              row.every(Number.isFinite) &&
              (width === 5
                ? row.every((p) => p >= 0 && p <= 1)
                : Math.abs(Math.hypot(...row) - 1) < 0.002),
          ),
      )
    );
  }
  function render() {
    const n = Number(index.value),
      start = n * 0.25;
    get("stamp").textContent =
      `Window ${n + 1} / ${data.embeddings.length} · ${start.toFixed(2)}–${(start + 1).toFixed(2)} s`;
    display.querySelectorAll("canvas").forEach((canvas, k) => {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, 768, 100);
      ctx.fillStyle = "#63776c";
      ctx.fillRect(0, 49, 768, 1);
      ctx.fillStyle = k ? "#7052c6" : "#057351";
      const row = data.embeddings[n][k],
        peak = Math.max(...row.map(Math.abs));
      row.forEach((v, i) => ctx.fillRect(i * 4, 50, 3, (-48 * v) / peak));
      get("prob" + k).textContent = data.activity[n][k]
        .map((p) => p.toFixed(3))
        .join("  ");
    });
  }
  index.oninput = () => {
    if (data) render();
  };
  get("clear").onclick = clear;
  picker.onchange = async () => {
    const file = picker.files[0];
    clear();
    if (!file) return;
    const current = revision;
    try {
      if (file.size > 24000000) throw Error();
      const candidate = JSON.parse(await file.text());
      if (current !== revision) return;
      if (
        candidate?.format !== "duoembed-viewer-v1" ||
        !Array.isArray(candidate.embeddings) ||
        candidate.embeddings.length < 1 ||
        candidate.embeddings.length > 2000 ||
        candidate.activity?.length !== candidate.embeddings.length ||
        !valid(candidate.embeddings, 192) ||
        !valid(candidate.activity, 5)
      )
        throw Error();
      data = candidate;
      index.max = data.embeddings.length - 1;
      index.value = 0;
      display.hidden = false;
      render();
    } catch {
      if (current === revision)
        status.textContent =
          "Use the JSON from tools/viewer_input.py (up to 2,000 windows).";
    }
  };
})();
