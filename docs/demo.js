"use strict";
const $ = (s) => document.querySelector(s);
const all = (s) => [...document.querySelectorAll(s)];
// Decorative paired ribbons, not data or projections.
let art = "";
for (let j = 0; j < 2; j++) {
  for (let i = 0; i < 46; i++) {
    let points = [];
    for (let k = 0; k <= 130; k++) {
      const t = k / 130,
        q = i / 45,
        phase = Math.PI * (2.36 * t - 0.18) + q * 1.22;
      const y =
        175 +
        (j ? -1 : 1) *
          (Math.sin(phase) * 100 +
            Math.sin(t * 12 + q * 3) * 29 +
            (q - 0.5) * 47);
      points.push(`${(30 + 461 * t).toFixed(1)},${y.toFixed(1)}`);
    }
    art += `<polyline points="${points.join(" ")}" stroke="${j ? "#7254d8" : "#079a71"}" opacity="${0.42 + (0.45 * i) / 45}"/>`;
  }
}
$("#art").innerHTML = `<g fill="none" stroke-width="1.2">${art}</g>`;
const examples = [
  [
    [
      [0.07, 2.72],
      [3.15, 3.92],
    ],
    [[1.16, 3.49]],
  ],
  [
    [[0.06, 3.95]],
    [
      [1.61, 2.06],
      [3.22, 3.53],
    ],
  ],
  [
    [
      [0, 0.64],
      [1.22, 1.96],
      [2.6, 3.19],
    ],
    [
      [0.67, 1.2],
      [1.99, 2.55],
      [3.22, 4],
    ],
  ],
  [
    [
      [0.04, 1.27],
      [1.4, 2.92],
      [3.03, 4],
    ],
    [],
  ],
];
const notes = [
  "Both speakers can be active together. Time–frequency masks can assign different parts of the same frame to different slots.",
  "A brief reply may have no isolated speech. Activity guidance gives each slot its own frame weights across the second.",
  "A single window can span multiple turns. The five cells show activity in the last 250 ms, not the entire window.",
  "Two candidates are always produced. For a known solo query, the paper uses the slot with the highest peak activity.",
];
const colors = ["#88efc0", "#bfaeff", "#e7f1ee"];
let scenario = 0,
  t = 2,
  speed = 0.5,
  playing = false;
const slider = $("#demo .transport input"),
  play = $("#play");
const x = (seconds) => 66 + seconds * 142;
function active(slot, at) {
  return examples[scenario][slot].some(([a, b]) => at >= a && at < b);
}
function strength(slot, at) {
  for (const [a, b] of examples[scenario][slot]) {
    if (at < a || at >= b) continue;
    return (
      Math.min(1, (at - a) * 14, (b - at) * 14) *
      (0.21 + 0.79 * Math.sin(at * (10 + slot * 3) + Math.cos(at * 5)) ** 2)
    );
  }
  return 0;
}
function timeline() {
  let svg = "";
  for (let i = 0; i <= 4; i++) {
    svg += `<path d="M${x(i)} 8v168" stroke="#ffffff21"/><text x="${x(i)}" y="199" text-anchor="middle">${i}s</text>`;
  }
  for (let r = 0; r < 3; r++) {
    const y = 32 + 58 * r;
    svg += `<text x="3" y="${y + 5}" fill="${colors[r]}">${["A", "B", "Mix"][r]}</text><path d="M66 ${y}h568" stroke="#ffffff30"/>`;
    let bars = "";
    for (let i = 0; i < 284; i++) {
      const at = i / 71;
      const f =
        r === 2
          ? Math.hypot(strength(0, at), strength(1, at)) * 0.79
          : strength(r, at);
      const h = f * (6 + 18 * Math.sin(i * 137.72 + r * 97) ** 2);
      if (h) bars += `M${x(at)} ${(y - h).toFixed(2)}v${(2 * h).toFixed(2)}`;
    }
    svg += `<path d="${bars}" stroke="${colors[r]}" stroke-width="1.52"/>`;
  }
  $("#wave").innerHTML =
    `<g fill="#c2d2ce" font-size="16" font-family="monospace">${svg}</g><g id="window"><rect width="142" height="174" y="3" fill="#c0e7ff12" stroke="#bad3d4" rx="3"/><rect x="106.5" width="35.5" height="174" y="3" fill="#ffe3a229"/><path d="M142 2v176" stroke="#ffdc91" stroke-width="3"/></g>`;
  $("#explain").textContent = notes[scenario];
}
function draw() {
  $("#window").setAttribute("transform", `translate(${x(t - 1)},0)`);
  $("#time").textContent = `${t.toFixed(2)} s`;
  slider.value = t;
  all(".slot").forEach((el, k) => {
    const bits = Array.from({ length: 5 }, (_, i) =>
      active(k, t - 0.225 + i * 0.05),
    );
    const hasEvidence = examples[scenario][k].some(
      ([a, b]) => a < t && b > t - 1,
    );
    el.querySelector("strong").textContent = bits
      .map((b) => (b ? "■" : "□"))
      .join(" ");
    const c = el.querySelector("canvas").getContext("2d");
    c.clearRect(0, 0, 768, 86);
    c.fillStyle = colors[k];
    for (let i = 0; i < 192; i++) {
      const z =
        Math.sin(111 * i + 3 * k + Math.cos(i * 15 + k * 11)) * 0.72 +
        0.28 * Math.cos(i + t * 5);
      c.globalAlpha = hasEvidence ? 0.32 + 0.67 * Math.abs(z) : 0.1;
      c.fillRect(i * 4, 0, 3, 86);
    }
  });
}
function setPlay(on) {
  playing = on;
  play.textContent = on ? "Ⅱ" : "▶";
  play.setAttribute("aria-label", on ? "Pause animation" : "Play animation");
}
play.onclick = () => setPlay(!playing);
$("#reset").onclick = () => {
  t = 1;
  draw();
};
$("#speed").onclick = () => {
  speed = speed === 0.5 ? 1 : speed === 1 ? 0.25 : 0.5;
  $("#speed").textContent = `${speed}×`;
};
slider.oninput = () => {
  setPlay(false);
  t = Number(slider.value);
  draw();
};
all(".scenarios button").forEach(
  (button, j) =>
    (button.onclick = () => {
      all(".scenarios button").forEach((b) =>
        b.setAttribute("aria-pressed", b === button),
      );
      scenario = j;
      t = [2.12, 1.96, 2.14, 2.25][j];
      timeline();
      draw();
    }),
);
let last = 0;
function tick(now) {
  if (playing && !document.hidden && now - last >= 1000 / 30) {
    t = 1 + ((t - 1 + (speed * Math.min(100, now - last)) / 1000) % 3);
    draw();
    last = now;
  }
  requestAnimationFrame(tick);
}
timeline();
draw();
setPlay(!matchMedia("(prefers-reduced-motion: reduce)").matches);
requestAnimationFrame(tick);
