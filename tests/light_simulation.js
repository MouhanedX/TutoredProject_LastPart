// Offline check of the page's light logic (the exact code, taken from index.html) against a model camera.
//   node tests/light_simulation.js [index.html]        default: this project's page
const fs = require("fs");
const html = fs.readFileSync(process.argv[2] || require("path").join(__dirname, "../board/web/templates/index.html"), "utf8");
const js = html.match(/<script>([\s\S]*?)<\/script>/g).pop();
const grab = (re) => { const m = js.match(re); if (!m) throw new Error("not found: " + re); return m[0]; };
const code = [
  "const clamp=(x,a,b)=>Math.min(Math.max(x,a),b);",
  grab(/const AIM=\d+;/),
  grab(/const need=rest=>[^\n]*/),
  grab(/const down=m=>[^\n]*/),
  grab(/function lightStep\(a,m,now\)\{[\s\S]*?\n\/\/ measured on/).replace(/\n\/\/ measured on$/, ""),
].join("\n");
const { clamp, lightStep, need } = new Function(code + "\nreturn {clamp,lightStep,need};")();

// model: 2304 pixels with reflectances spread over 0.03..1 (a room), plus an optional bright part (window/lamp, x8)
function picture(light, scene, bright = 0) {
  let sum = 0, hot = 0, rest = 0;
  for (let i = 0; i < 2304; i++) {
    let r = 0.03 + 0.97 * ((i * 0.618034) % 1) ** 1.6;
    if (i < bright * 2304) r *= 8;
    const v = 255 * Math.min(1, light * scene * r / 3000) ** (1 / 2.2);
    sum += v; if (v > 248) hot++; else rest += v;
  }
  return { mean: sum / 2304, burnt: hot / 2304, rest: rest / Math.max(1, 2304 - hot), sign: null };
}

// runs the closed loop: scene(t) gives the scene level; measurement every 0.35 s on pictures 0.3 s old,
// a change applies to pictures taken 0.15 s after it; the page skips pictures taken before that
function run(name, scene, bright, light0, secs = 14, changeAt = 0) {
  const a = {}; let light = light0, after = 0, lastChange = -1, applied = [{ t: -99, light }];
  const lightAt = (t) => { let l = applied[0].light; for (const x of applied) if (x.t <= t) l = x.light; return l; };
  const log = [];
  for (let now = 0.35; now < secs; now += 0.35) {
    const tPic = now - 0.3;                       // capture time of the newest picture
    if (tPic < after) continue;
    const m = picture(lightAt(tPic), scene(tPic), bright(tPic));
    const f = lightStep(a, m, now * 1000);
    const want = clamp(light * f, 5, 312.5 * 10.8);
    if (want !== light) { light = want; applied.push({ t: now + 0.15, light }); after = now + 0.15; lastChange = now;
      log.push(`${now.toFixed(2)}s x${f.toFixed(2)}`); }
  }
  const end = picture(light, scene(secs), bright(secs));
  console.log(`${name.padEnd(44)} jumps: ${log.join(", ") || "none"}`);
  console.log(`${"".padEnd(44)} end: rest ${end.rest.toFixed(0)}, mean ${end.mean.toFixed(0)}, burnt ${(end.burnt * 100).toFixed(1)} %` +
              (lastChange > 0 ? `, settled ${(lastChange + 0.45 - (changeAt || 0)).toFixed(1)} s after the ${changeAt ? "change" : "start"}` : ""));
}
const steady = (s) => () => s, step = (s0, s1, at) => (t) => (t < at ? s0 : s1);
// starting light that gives rest ~100 for scene 1
let L = 600; for (let k = 0; k < 60; k++) { const r = picture(L, 1).rest; L *= (100 / r) ** 0.8; }
console.log(`light for a good picture at scene level 1: ${L.toFixed(0)} (rest ${picture(L, 1).rest.toFixed(0)})\n`);
run("steady room (must not move)", steady(1), steady(0), L);
run("start: camera level 2x too bright", steady(1), steady(0), L * 2);
run("start: camera level 3x too dark", steady(1), steady(0), L / 3);
for (const [k, txt] of [[1.6, "1.6x darker"], [2, "2x darker"], [2.5, "2.5x darker"], [4, "4x darker"], [10, "10x darker (lights off)"],
                        [2, "2x brighter"], [3, "3x brighter"], [10, "10x brighter (lights on)"]]) {
  const f = txt.includes("brighter") ? k : 1 / k;
  run(`room ${txt} at 5 s`, step(1, f, 5), steady(0), L, 14, 5);
}
run("hand covers the camera 0.5 s at 5 s", (t) => (t >= 5 && t < 5.5 ? 0.1 : 1), steady(0), L);
run("person in dark clothes passes 1 s", (t) => (t >= 5 && t < 6 ? 0.6 : 1), steady(0), L);
run("bright window 15 % of the picture", steady(1), steady(0.15), L);
run("window appears (15 %) at 5 s", steady(1), (t) => (t < 5 ? 0 : 0.15), L, 14, 5);
