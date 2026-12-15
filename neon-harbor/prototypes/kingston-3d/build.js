#!/usr/bin/env node
/* Build the one self-contained page from src/ and vendor/. No dependencies.
     node build.js                       -> index.html
     node build.js --check               -> exit 1 if index.html is not what the sources produce, or if dev/baseline/
                                            has fallen behind src/
     node build.js --solo people --out <a path outside the repository>
                                         -> that one module from src/, the other three from dev/baseline/, which holds
                                            the last integrated version of each visual module
                                            (so a module can be worked on without the others' unfinished changes).
                                            Copy src/world.js, people.js, props.js and lighting.js over dev/baseline/
                                            when a change to one of them is integrated: --check fails while they differ */
"use strict";
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const here = (...p) => path.join(__dirname, ...p);
const args = process.argv.slice(2), arg = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const MODULES = ["world", "people", "props", "lighting"], solo = arg("--solo"), out = arg("--out") || here("index.html");
if (solo && !MODULES.includes(solo)) { console.error(`--solo must be one of ${MODULES.join(", ")}`); process.exit(2); }

const want = fs.readFileSync(here("vendor", "CHECKSUMS.sha256"), "utf8").split("\n").filter(Boolean).map((l) => l.trim().split(/\s+/));
for (const [sum, name] of want) { // the vendored library must be exactly the pinned file
  const got = crypto.createHash("sha256").update(fs.readFileSync(here("vendor", name))).digest("hex");
  if (got !== sum) { console.error(`vendor/${name} does not match its recorded checksum`); process.exit(1); }
}
const parts = [["vendor/three.min.js (three.js r160, MIT)", here("vendor", "three.min.js")], ["src/sim.js", here("src", "sim.js")], ["src/contract.js", here("src", "contract.js")]]
  .concat(MODULES.map((m) => [`src/${m}.js`, solo && m !== solo ? here("dev", "baseline", `${m}.js`) : here("src", `${m}.js`)]))
  .concat([["src/lock.js", here("src", "lock.js")], ["src/save.js", here("src", "save.js")], ["src/main.js", here("src", "main.js")]]);
// the district map's numbers are counted from the project's registries at build time, so the page cannot drift from them
const reg = (n) => JSON.parse(fs.readFileSync(here("..", "..", "data", "registries", n), "utf8"));
const amen = reg("amenities.json").amenities, crew = reg("crews.json").crews;
const DISTRICTS = reg("districts.json").districts.map((d) => ({ id: d.id, name: d.name, character: d.character,
  venues: amen.filter((a) => a.district === d.id).length, kinds: new Set(amen.filter((a) => a.district === d.id).map((a) => a.category)).size, crew: crew.filter((c) => c.district === d.id).length }));
const districtScript = `<script>/* counted from data/registries by build.js */\nwindow.NH = window.NH || {}; window.NH.DISTRICTS = ${JSON.stringify(DISTRICTS).replace(/</g, "\\u003c")};\n</script>`;
const scripts = districtScript + "\n" + parts.map(([label, file]) => {
  const code = fs.readFileSync(file, "utf8");
  if (/<\/script/i.test(code)) { console.error(`${label} contains a closing script tag and cannot be inlined`); process.exit(1); }
  return `<script>/* ${label} */\n${code}\n</script>`;
}).join("\n");
const page = fs.readFileSync(here("src", "shell.html"), "utf8").replace("<!--BUILD:SCRIPTS-->", () => scripts);   // a function, so "$" sequences inside the library are not treated as replace patterns
if (args.includes("--check")) {
  const same = fs.existsSync(out) && fs.readFileSync(out, "utf8") === page;
  console.log(same ? "index.html is up to date with src/" : "index.html is STALE: run `node build.js`");
  const read = (...p) => (fs.existsSync(here(...p)) ? fs.readFileSync(here(...p), "utf8") : null);
  const behind = MODULES.filter((m) => read("dev", "baseline", `${m}.js`) !== read("src", `${m}.js`));   // a stale baseline makes --solo builds pair one new module with old ones
  console.log(behind.length ? `dev/baseline/ is BEHIND src/ for: ${behind.join(", ")}. Copy those files over once the change is integrated` : "dev/baseline/ matches src/");
  process.exit(same && !behind.length ? 0 : 1);
}
fs.mkdirSync(path.dirname(out), { recursive: true }); fs.writeFileSync(out, page);
console.log(`built ${path.relative(process.cwd(), out)}: ${(page.length / 1024).toFixed(0)} KB${solo ? ` (solo: ${solo})` : ""}`);
