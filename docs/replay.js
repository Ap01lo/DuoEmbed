"use strict";
(() => {
  const { energy, prob, cos } = measuredTrace;
  const svg = document.querySelector("#observed"),
    control = document.querySelector("#position"),
    replay = document.querySelector("#replay");
  let timer;
  const channels = ["A", "B", "Mix"];
  svg.innerHTML =
    energy
      .map(
        (row, k) =>
          `<g fill="${["#068561", "#7951c6", "#20423b"][k]}"><text x="0" y="${36 + 60 * k}" font-size="16">${channels[k]}</text>${row.map((v, i) => `<rect x="${45 + 6 * i}" y="${30 + 60 * k - v / 10}" width="4" height="${v / 5}" rx="1"/>`).join("")}</g>`,
      )
      .join("") +
    `<g id="marker"><rect y="2" width="120" height="176" fill="#1434420c" stroke="#143442"/><rect x="90" y="2" width="30" height="176" fill="#f5ad3450"/></g>`;
  function draw() {
    const n = Number(control.value);
    document
      .querySelector("#marker")
      .setAttribute("transform", `translate(${45 + 30 * n},0)`);
    document.querySelector("#observed-time").textContent =
      `${(n / 4).toFixed(2)}–${(1 + n / 4).toFixed(2)} s`;
    document.querySelector("#measures").innerHTML = cos[n]
      .map(
        (pair, i) =>
          `<tr><td>Slot ${i + 1}</td>${pair.map((v) => `<td>${(v / 1000).toFixed(3)}</td>`).join("")}<td>${prob[n][i].map((v) => `<span title="${(v / 1000).toFixed(3)}" style="background:rgba(38,168,122,${v / 1350})">${Math.round(v / 10)}</span>`).join("")}</td></tr>`,
      )
      .join("");
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    replay.textContent = "▶ Replay";
  }
  replay.onclick = () => {
    if (timer) {
      stop();
      return;
    }
    control.value = 0;
    draw();
    replay.textContent = "Ⅱ Pause";
    timer = setInterval(() => {
      control.stepUp();
      draw();
      if (control.value === "16") stop();
    }, 650);
  };
  control.oninput = () => {
    stop();
    draw();
  };
  draw();
})();
