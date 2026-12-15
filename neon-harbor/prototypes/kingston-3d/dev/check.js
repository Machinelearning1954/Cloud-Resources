#!/usr/bin/env node
/* Browser checks for the built page, run from file:// in a headless browser (software WebGL).
     node dev/check.js [page.html]        default index.html
   These need Playwright, so they are run by hand and by the build workflow, not in CI.
   CI runs test/sim.test.js (the rules) and build.js --check (the page matches its sources). */
"use strict";
const path = require("node:path");
const { chromium } = require("playwright");
const file = path.resolve(process.argv[2] || path.join(__dirname, "..", "index.html"));
const results = [];
const ok = (name, pass, detail) => { results.push([!!pass, name, detail]); };
(async () => {
  const b = await chromium.launch();
  const open = async (size, touch) => {
    const cx = await b.newContext({ viewport: size, deviceScaleFactor: 1, hasTouch: !!touch }), p = await cx.newPage(), errors = [];
    p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await p.goto("file://" + file); return { p, errors, cx };
  };
  const st = (p) => p.evaluate(() => { const s = window.game.state; return { scene: window.game.scene, x: s.player.x, y: s.player.y, carrying: s.carrying, delivered: s.delivered, heat: s.heat, patrols: s.patrols.length, result: s.result, t: s.t, cheated: s.cheated, stash: !!s.stash }; });

  // 1. loads cleanly and shows the title
  let { p, errors, cx } = await open({ width: 390, height: 844 });
  ok("page loads from file:// with no errors and no failure message", errors.length === 0 && await p.evaluate(() => document.getElementById("fail").hidden), errors.join(" | "));
  ok("title card is showing and HUD is hidden", await p.evaluate(() => window.game.scene === "title" && !document.getElementById("card").hidden && document.getElementById("hud").hidden));
  ok("WebGL is drawing with shadows on", await p.evaluate(() => { window.game.render(0); const i = window.game.info(); return i.shadowMap && i.calls > 5 && i.triangles > 500; }));
  await cx.close();

  // 2. real keyboard: Enter starts, arrow keys move, Space drops and picks up
  ({ p, errors, cx } = await open({ width: 390, height: 844 }));
  await p.keyboard.press("Enter"); let a = await st(p);
  ok("Enter starts the game", a.scene === "play");
  await p.keyboard.down("ArrowRight"); await p.waitForFunction((x0) => window.game.state.player.x > x0 + 25, a.x, { timeout: 15000 }).catch(() => {}); await p.keyboard.up("ArrowRight");
  let c = await st(p);
  ok("holding the right arrow walks right (real key events, real frames)", c.x > a.x + 25, `x ${a.x.toFixed(0)} -> ${c.x.toFixed(0)}`);
  await p.keyboard.down("ArrowRight"); await p.waitForFunction(() => window.game.state.carrying, null, { timeout: 15000 }).catch(() => {}); await p.keyboard.up("ArrowRight");
  ok("walking into the pile picks up a crate", (await st(p)).carrying);
  await p.keyboard.press(" "); c = await st(p); ok("Space puts the crate down", !c.carrying && c.stash);
  await p.keyboard.press(" "); c = await st(p); ok("Space picks it back up", c.carrying && !c.stash);
  await p.keyboard.press("p"); ok("P pauses", (await st(p)).scene === "pause");
  for (const k of ["ArrowUp", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "ArrowDown"]) await p.keyboard.press(k);
  c = await st(p); ok("a code typed on the pause screen works and marks the run", c.cheated && (await p.evaluate(() => document.getElementById("codemsg").textContent)).includes("Clean Slate"));
  await p.keyboard.press("p"); ok("P resumes", (await st(p)).scene === "play");
  ok("no errors during keyboard play", errors.length === 0, errors.join(" | ")); await cx.close();

  // 3. touch: drag on the street moves the player, the Drop button works
  ({ p, errors, cx } = await open({ width: 390, height: 844 }, true));
  await p.click("#go"); a = await st(p);
  await p.mouse.move(120, 600); await p.mouse.down(); await p.mouse.move(190, 600, { steps: 4 });
  const stickShown = await p.evaluate(() => !document.getElementById("stick").hidden);
  await p.waitForFunction(() => window.game.state.carrying, null, { timeout: 15000 }).catch(() => {}); await p.mouse.up();
  c = await st(p);
  ok("dragging on the street shows the stick and walks the player to the crates", stickShown && c.x > a.x + 20 && c.carrying, `x ${a.x.toFixed(0)} -> ${c.x.toFixed(0)}`);
  ok("the stick hides when the finger lifts", await p.evaluate(() => document.getElementById("stick").hidden));
  await p.click("#drop"); c = await st(p); ok("the Drop button puts the crate down", !c.carrying && c.stash);
  ok("no errors during touch play", errors.length === 0, errors.join(" | ")); await cx.close();

  // 4. scripted game through the same hooks the 2D prototype exposes
  ({ p, errors, cx } = await open({ width: 390, height: 844 }));
  const run = await p.evaluate(() => {
    const g = window.game, P = () => g.state.player, go = (k, until, max) => { g.hold(k, true); let n = 0; while (!until() && n++ < max) g.step(1); g.hold(k, false); };
    g.start();
    go("ArrowRight", () => P().x >= 340, 400); go("ArrowUp", () => P().y <= 420, 900); go("ArrowRight", () => P().x >= 860, 600);
    go("ArrowUp", () => P().y <= 290, 300); go("ArrowRight", () => g.state.delivered >= 1 || g.state.over, 300);
    g.render(0.016);
    return { delivered: g.state.delivered, patrols: g.state.patrols.length, t: g.state.t, crates: document.getElementById("crates").textContent };
  });
  ok("the scripted route delivers a crate in under 20 s and a second patrol arrives", run.delivered === 1 && run.patrols === 2 && run.t < 20 && run.crates === "1/5", JSON.stringify(run));
  const won = await p.evaluate(() => { const g = window.game, s = g.state, d = NH.sim.DROP; while (!s.over) { s.carrying = true; s.player.x = d.x; s.player.y = d.y; g.step(1); } g.render(0.016);
    return { scene: g.scene, result: s.result, card: document.getElementById("box").textContent.slice(0, 40) }; });
  ok("five deliveries win and the win card shows", won.scene === "won" && won.result === "won" && /Doors/.test(won.card), JSON.stringify(won));
  const lost = await p.evaluate(() => { const g = window.game; g.start(); const s = g.state; g.step(1); s.carrying = true; s.heat = 99.5; const q = s.patrols[0];
    for (let i = 0; i < 30 + Math.round(NH.sim.tune.graceSeconds * 60) && !s.over; i++) { s.player.x = q.x + Math.cos(q.ang) * 60; s.player.y = q.y + Math.sin(q.ang) * 60; g.step(1); } g.render(0.016);
    return { scene: g.scene, result: s.result }; });
  ok("being watched to 100 heat loses", lost.scene === "lost" && lost.result === "lost-heat", JSON.stringify(lost));
  const late = await p.evaluate(() => { const g = window.game; g.start(); g.state.t = NH.sim.config.clockSeconds.value - 0.02; g.step(4); return { scene: g.scene, result: g.state.result }; });
  ok("the clock running out loses", late.scene === "lost" && late.result === "lost-time", JSON.stringify(late));
  const q = await p.evaluate(() => { const g = window.game, blur = () => !document.getElementById("depth").hidden; g.start(); g.render(0.016); const q0 = g.quality, b0 = blur(); g.frameTime(40, 200); g.render(0.016); return [q0, g.quality, b0, blur()]; });
  ok("slow frames lower the drawing resolution (never the frame rate target)", q[0] === 1 && q[1] < 1, q.join(" -> "));
  ok("the far-edge blur is on at full quality and is given up once quality drops", q[2] === true && q[3] === false, q.join(" -> "));
  ok("no errors during the scripted game", errors.length === 0, errors.join(" | ")); await cx.close();

  // 4b. the rules and senses added since the first version, through the hooks main.js keeps for them
  ({ p, errors, cx } = await open({ width: 390, height: 844 }));
  const who = await p.evaluate(() => { const g = window.game, label = () => document.getElementById("who").textContent, a0 = label(); document.getElementById("who").click();
    const r = { before: a0, after: label(), hero: g.hero, second: NH.sim.CAST[7].name.split(" ")[0] }; g.start(); r.kept = g.hero; g.choose(0); r.back = g.hero; return r; });
  ok("the Play as button switches runner, and the choice survives Start", who.before === "Play as: Imani" && who.after === "Play as: " + who.second && who.hero === 1 && who.kept === 1 && who.back === 0, JSON.stringify(who));
  await p.evaluate(() => { window.game.start(); window.game.sound(); });       // real frames run the riddim, which builds the circling music bus
  const circling = await p.waitForFunction(() => window.game.circling, null, { timeout: 15000 }).then(() => true, () => false);
  const sense = await p.evaluate(() => {
    const g = window.game, s = g.state, pat = s.patrols[0], last = () => JSON.stringify(g.buzzes[g.buzzes.length - 1] || null), r = {};
    g.step(1); g.render(0.016); r.cone0 = g.cones[0]; r.shake0 = g.cam.shake; r.hum0 = g.hums[0];
    s.carrying = true; s.player.x = pat.x + Math.cos(pat.ang) * 60; s.player.y = pat.y + Math.sin(pat.ang) * 60; g.step(1);   // stand in front of the patrol, carrying
    r.seen = s.seen; r.shake = g.cam.shake; r.buzz = last(); r.hunting = pat.mode; g.render(0.016); r.hum = g.hums[0];
    s.heat = 40; g.step(1); g.render(0.016); r.tier = s.tier; r.cone1 = g.cones[0]; r.reach = NH.sim.sightRange(s) / NH.sim.tune.seeRange; r.buzzTier = last();
    s.heat = 0; s.carrying = false; g.step(1); g.render(0.016); r.cone2 = g.cones[0];
    return r; });
  ok("being seen carrying jolts the camera and asks for the seen vibration", sense.seen && sense.shake0 === 0 && sense.shake > 0 && sense.buzz === "[140,70,140]", JSON.stringify(sense));
  ok("a hunting patrol close by hums louder than a distant one on its route, and the riddim's bus circles", circling && sense.hunting === "hunt" && sense.hum > 0.05 && sense.hum > sense.hum0 * 2, JSON.stringify({ circling, hum0: sense.hum0, hum: sense.hum, mode: sense.hunting }));
  ok("the drawn vision cone grows with the alert tier's wider sight, and shrinks back when calm", sense.cone0 === 1 && sense.tier === 1 && sense.cone1 === 1.2 && sense.cone1 === +sense.reach.toFixed(3) && sense.cone2 === 1 && sense.buzzTier === "[90]", JSON.stringify(sense));
  const change = await p.evaluate(() => {
    const g = window.game, sim = NH.sim; g.start(); const s = g.state, [lx, ly] = sim.LINES[0], [px, py] = sim.PLATES[0], far = () => s.patrols.forEach((q) => { q.x = 40; q.y = 40; });
    s.player.x = lx; s.player.y = ly; for (let i = 0; i < Math.round(sim.tune.changeSeconds * 60) + 3; i++) { far(); g.step(1); }
    const r = { outfit: s.outfit, buzz: JSON.stringify(g.buzzes[g.buzzes.length - 1]), toast: document.getElementById("toast").textContent };
    s.player.x = px; s.player.y = py; far(); g.step(2); r.plates = s.plates.filter(Boolean).length; r.plateBuzz = JSON.stringify(g.buzzes[g.buzzes.length - 1]);
    const win = () => { while (!s.over) { far(); s.carrying = true; s.player.x = sim.DROP.x; s.player.y = sim.DROP.y; g.step(1); } g.render(0.016); return document.getElementById("box").textContent; };
    r.spotted = s.spotted; r.card = win();
    g.start(); const s2 = g.state; s2.spotted = true; while (!s2.over) { s2.patrols.forEach((q) => { q.x = 40; q.y = 40; }); s2.carrying = true; s2.player.x = sim.DROP.x; s2.player.y = sim.DROP.y; g.step(1); }
    g.render(0.016); r.card2 = document.getElementById("box").textContent; r.back = s2.outfit;
    return r; });
  ok("standing at a clothesline, unseen, changes the shirt", change.outfit === 1 && change.buzz === "[40,30,40]" && /Shirt changed/.test(change.toast) && change.back === 0, JSON.stringify(change));
  ok("a dub plate is collected and the win card counts it", change.plates === 1 && change.plateBuzz === "[25,20,25]" && /Dub plates found: 1 of 3/.test(change.card), JSON.stringify(change));
  ok("the win card notes an unseen run only when no patrol ever saw you carrying", change.spotted === false && /Unseen run/.test(change.card) && !/Unseen run/.test(change.card2) && /Dub plates found: 0 of 3/.test(change.card2), JSON.stringify(change));
  const tuned = await p.evaluate(() => { const g = window.game; g.start(); g.press("p"); document.getElementById("tunebtn").click();
    const sl = document.querySelectorAll("#sliders input"), r = { sliders: sl.length, keys: Object.keys(NH.sim.config).length, before: g.state.cheated };
    const w = document.querySelector('#sliders input[data-key="walkSpeed"]'); w.value = w.max; w.dispatchEvent(new Event("input"));
    r.walk = NH.sim.tune.walkSpeed; r.max = NH.sim.config.walkSpeed.max; r.after = g.state.cheated;
    document.getElementById("defaults").click(); r.reset = NH.sim.tune.walkSpeed === g.tuneDefaults.walkSpeed; document.getElementById("back").click(); r.scene = g.scene; return r; });
  ok("the pause screen's Tune panel has a slider per tuning value, applies it, marks the run and resets", tuned.sliders === tuned.keys && !tuned.before && tuned.walk === tuned.max && tuned.after && tuned.reset && tuned.scene === "pause", JSON.stringify(tuned));
  const cars = await p.evaluate(() => { const g = window.game; g.start(); g.step(1); g.render(0.016); const a = g.traffic; g.step(120); g.render(0.016); const b = g.traffic;
    const s = g.state, c = b[0], tick = (n) => { for (let i = 0; i < n; i++) { g.step(1); g.render(0.016); } };   // one draw a step, as in real play
    s.player.x = c.x + 40; s.player.y = c.y; tick(1); const d0 = g.traffic[0].d; tick(60); const held = g.traffic[0];
    s.player.x = 240; s.player.y = 1425; tick(60); const freed = g.traffic[0];
    const pat = s.patrols[0], c2 = g.traffic[0]; pat.x = c2.x + 40; pat.y = c2.y; g.render(0.016); const forPatrol = g.traffic[0].braking;
    pat.x = 40; pat.y = 40; let apart = 1e9, stuck = 0; for (let i = 0; i < 3600; i++) { g.step(1); if (i % 6 === 0) { g.render(0.016); const t = g.traffic; if (t.every((q) => q.braking)) stuck++; else stuck = 0;
      for (let a = 0; a < 3; a++) for (let b2 = a + 1; b2 < 3; b2++) apart = Math.min(apart, Math.hypot(t[a].x - t[b2].x, t[a].y - t[b2].y)); if (s.over) break; } }
    return { n: a.length, moved: b.every((q, i) => q.d > a[i].d + 100), d0, heldD: held.d, braking: held.braking, freedD: freed.d, freeBraking: freed.braking, forPatrol, apart: Math.round(apart), stuck }; });
  ok("three civilian pickups drive the streets, brake for the player and for a patrol ahead, move off again, and never overlap or jam in a minute of driving", cars.n === 3 && cars.moved && cars.braking && cars.heldD === cars.d0 && !cars.freeBraking && cars.freedD > cars.heldD + 30 && cars.forPatrol && cars.apart >= 20 && cars.stuck < 50, JSON.stringify(cars));
  const crowd = await p.evaluate(() => { const g = window.game; g.start(); g.step(2); g.render(0.016); const day = g.crowd, s = g.state;
    s.player.x = 240; s.player.y = 1425; s.t = NH.sim.config.clockSeconds.value * 0.97; s.heat = 0; g.step(2); g.render(0.016);
    return { day, total: s.peds.length, night: g.crowd, gone: s.peds.filter((q) => q.gone).length, near: s.peds.filter((q) => q.gone && Math.hypot(q.x - 240, q.y - 1425) <= 300).length }; });
  ok("the crowd thins at night, and nobody vanishes close to the player", crowd.day === crowd.total && crowd.gone === crowd.total - 2 && crowd.night === crowd.total - crowd.gone + crowd.near, JSON.stringify(crowd));
  await p.evaluate(() => { const g = window.game; g.choose(2); g.setAngle(6); });
  await p.reload(); await p.waitForFunction(() => window.game && document.getElementById("who"), null, { timeout: 20000 }).catch(() => {});
  const mem = await p.evaluate(() => ({ hero: window.game.hero, shot: window.game.angle, label: document.getElementById("who").textContent, third: NH.sim.CAST[8].name.split(" ")[0] }));
  await p.evaluate(() => { try { localStorage.setItem("nh-runner", "99"); localStorage.setItem("nh-shot", "x"); } catch (e) {} }); await p.reload(); await p.waitForFunction(() => window.game && document.getElementById("who"), null, { timeout: 20000 }).catch(() => {});
  const bad = await p.evaluate(() => ({ hero: window.game.hero, shot: window.game.angle }));
  ok("the chosen runner and camera shot are remembered after a reload, and a damaged value falls back to the defaults", mem.hero === 2 && mem.shot === "Skyline" && mem.label === "Play as: " + mem.third && bad.hero === 0 && bad.shot === "Follow", JSON.stringify({ mem, bad }));
  await p.evaluate(() => { try { localStorage.clear(); } catch (e) {} }); await p.reload(); await p.waitForFunction(() => window.game && document.getElementById("dist"), null, { timeout: 20000 }).catch(() => {});
  const dm = await p.evaluate(() => { document.getElementById("dist").click(); const tiles = () => [...document.querySelectorAll("#tiles .tile")].map((t) => [t.querySelector("b").textContent, t.querySelector("span").textContent, t.classList.contains("none")]);
    const a = tiles(); document.querySelector('[data-lens="2"]').click(); const b = tiles(), legend = document.getElementById("legend").textContent; document.getElementById("back").click();
    return { n: NH.DISTRICTS.length, a, b, legend, scene: window.game.scene, sum: NH.DISTRICTS.reduce((s, d) => s + d.venues, 0), crew: NH.DISTRICTS.reduce((s, d) => s + d.crew, 0) }; });
  ok("the Districts card shows all seven districts from the registries and a lens changes the counts", dm.n === 7 && dm.a.length === 7 && dm.sum === 29 && dm.crew === 10 && dm.a[0][0] === "Kingston" && /^21 venues$/.test(dm.a[0][1]) && /^8 crew members$/.test(dm.b[0][1]) && dm.b.filter((t) => t[2]).length === 5 && /Crew/.test(dm.legend) && dm.scene === "title", JSON.stringify(dm));
  ok("no errors while checking the added rules and senses", errors.length === 0, errors.join(" | ")); await cx.close();

  // 5. other screen shapes: folded cover screen, unfolded inner screen, landscape
  for (const [name, size] of [["narrow cover screen 344x882", { width: 344, height: 882 }], ["unfolded 690x829", { width: 690, height: 829 }], ["landscape 844x390", { width: 844, height: 390 }]]) {
    ({ p, errors, cx } = await open(size));
    const r = await p.evaluate(() => { const g = window.game; g.start(); g.step(5); g.render(0.016); const c = document.getElementById("c"), d = document.getElementById("drop").getBoundingClientRect(), h = document.getElementById("hud").getBoundingClientRect();
      return { cw: c.clientWidth, ch: c.clientHeight, drop: d.right <= innerWidth + 1 && d.bottom <= innerHeight + 1 && d.width >= 44, hud: h.right <= innerWidth + 1 && h.left >= -1, scroll: document.documentElement.scrollWidth <= innerWidth + 1 }; });
    ok(`${name}: canvas fills the screen, HUD and Drop stay on it, no sideways scroll`, r.cw === size.width && r.ch === size.height && r.drop && r.hud && r.scroll && errors.length === 0, JSON.stringify(r) + errors.join(" | "));
    await cx.close();
  }
  await b.close();
  let failed = 0; for (const [pass, name, detail] of results) { console.log(`  ${pass ? "PASS" : "FAIL"}  ${name}${pass || !detail ? "" : " — " + detail}`); failed += !pass; }
  console.log(`\nBrowser checks: ${results.length - failed} passed, ${failed} failed (of ${results.length}).`); process.exit(failed ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
