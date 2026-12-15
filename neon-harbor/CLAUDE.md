# CLAUDE.md — Neon Harbor: Kingston

Agent contract for Claude (Fable 5.2 / Claude Code / any Claude agent) working in this
repository. Read fully before the first edit.

## What this project is

UE 5.5 C++ open-world action RPG in the GTA-style genre, on **original IP** built to be
marketable. Real place names + fictional depiction (ADR 0008): **Kingston, Jamaica ·
Silver Spring, MD (id `silver-springs`; corrected in ledger row 66) · Alexandria, VA · Dubai** — expanded to seven districts by ADR 0052
(+ Washington D.C., Addis Ababa, Asmara; Ethiopia/Eritrea are civilian-life only). Four-tier device budgets (ADR 0013):
RTX 5060 → low-end laptop → iPhone 16 → Galaxy Fold 6, enforced as compile-time law.

**Current state: NH-REBUILD-1.** The original merged C++ tree was lost in a sandbox
recycle before it was ever pushed to GitHub. This tree is the faithful docs/policy/data
layer; `Source/` is an honest empty marker. Full incident record and the
restore-from-local protocol: `docs/RECOVERY_LOG.md`. Do not "helpfully" recreate source
files that claim to be the original — that is fabrication.

## Non-negotiable rules (doctor-enforced)

1. **Four walls** — content files (`data/`, `tools/`, `Source/`) must never contain
   real-person names, real brands, R* canon characters/trade dress, or real institutions.
   Discussion files (`docs/`, `README.md`, `CLAUDE.md`) may carry evidence context only.
2. **Single currency** (ledger row 0057 guard). No dual-currency economies, no tokens.
3. **Tier budgets are law** (ADR 0013): budgets live in `static_assert`s; on weaker
   tiers content is **gated, never degraded**.
4. **Flight gate M3.5**: `bFlightEnabled=False` until streaming validation passes;
   NH-AM-10 (Cockpit Sinkholes) and NH-AM-20 (Blue Mountain Jump Point) inherit the gate.
5. **Transient state ≠ save data** (ADR 0048): no amenity or focus state enters the save
   codec.
6. **§0 — no online services** (amended by ADR 0057, ledger row 74): single-player never
   connects to anything. Multiplayer is a separate opt-in mode that talks only to the
   game's own session servers and platform sign-in. The game never streams media,
   fetches web content, or loads remote code or assets.
7. **No fabricated artifacts**: no invented compiler output, no invented "original"
   source, no invented facts. Unverified = marked PENDING.
8. **Density promise** (ADR 0044): falsifiable claims only; never compare against
   R* numbers ("5× GTA 6" and friends are banned).

## District content policies (ADR 0052, not doctor-enforced, so check by eye)

- **Ethiopia (Addis Ababa) and Eritrea (Asmara):** civilian city life only. No armed
  conflict, military, border, political figures, or anything that sets the two
  districts against each other.
- **Washington, D.C.:** no government building or federal site as a venue, interior or
  mission target. The monumental core appears as skyline only.
- **Radio (ADR 0054):** offline and simulated live only. No streaming, and no real
  song or artist name in `data/` until its licences are signed.
- **Cheat codes (ADR 0058):** original names and sequences only; never copy another
  game's codes or vehicle names. No cheat grants currency or touches a story meter.
- **Geodata (ADR 0053):** build-time only. Real imagery is reference and never a
  shipped texture. No raster data in git.

## Workflow (every change)

1. Make the change.
2. `bash tools/repo_doctor.sh` — must be green (26 checks) before any commit.
   If `Config/` changed, also run `python3 tools/check_engine_config.py`.
   If the `multiplayer` block changed, also run `python3 tools/check_net_budget.py`.
   Always run `python3 tools/red_team.py`: it covers holes the doctor's text search
   cannot see (escaped or look-alike characters, files outside `*.json`, broken
   crew/radio references, a swapped third-party library). When you add a checker
   rule, add an attack for it there.
   If `prototypes/kingston-3d/` changed: `node build.js`, then the three Node tests in
   its `test/` folder, then `node dev/check.js` (39 browser checks; needs Playwright). If
   `main.js`, `save.js` or `lock.js` changed, also `node dev/lock-check.js` (21 checks).
   The page also embeds counts from `data/registries/` (its Districts card): after changing a
   registry, run `node build.js` there too, or `--check` fails.
   If `world.js`, `people.js`, `props.js` or `lighting.js` changed, copy it over
   `dev/baseline/` once the change is in: `node build.js --check` fails while they differ.
   Look at a screenshot of anything you changed on screen (`dev/shot.js`) before you
   commit. Keep screenshots and other scratch output outside the repository:
   `red_team.py` fails on any file under `prototypes/` that is not UTF-8 text (a PNG,
   for example), even in an untracked folder such as `prototypes/kingston-3d/dev/out/`.
3. Commit with an `NH-` prefixed message.
4. Publish only via `NEON_REMOTE=git@github.com:<you>/neon-harbor.git bash tools/publish.sh`
   (it runs the doctor first; never publish red).

**The compile loop (closes the code story):** generate the VS project → compile →
paste the **full** error log back into the session. All follow-up work responds to real
compiler line numbers, not assumptions.

## Milestone map

- **M0** — save codec v2 (dual wallet pocket/stored) + v1→v2 migration + registries.
  Regenerate from ADR slices; each slice passes the doctor before the next begins.
- **M1** — GAS init; waiting consumers: BreathSet, Focus (ADR 0048), weapon cheat rows;
  amenity rows with `milestone: M1` in `data/registries/amenities.json`.
- **M2** — amenity content wave + 48 mission rows (ADR 0019 schema).
- **M3 / M3.5** — Dubai branch venues (NH-AM-28/29), flight-gate streaming validation,
  unlock of the two flight-gated amenities.

## Pending intake queue

- Ledger rows **54**, **59**, **96**, **116** and **122** are PENDING — awaiting pasted content (links cannot
  be opened). Row 59 needs a §0 review before any "decode and embed" interpretation.
- New external claims/links/screenshots → append a row to `docs/RUMOR_LEDGER.md` with a
  close category (ADOPT / DEDUPE / DEFER / GOSSIP / REFERENCE / POLICY). If the source
  cannot be opened, record PENDING and request pasted content. Unverifiable media never
  adopts into architecture (ADR 0014 forensics).

## Standing rules from ledger rows 87–97

Only the Money rule is the user's own instruction. The others are project rules that held
when the requests in those rows asked for the opposite.

- **Money.** No paid compute and no purchase without the user's go-ahead, each time, with
  a cap in credits ("Don't make me spend money"; "alert me before you purchased more
  credits"). A rented GPU box bills until it is stopped: set an idle auto-pause, keep it
  working, and stop it as soon as the uploads are confirmed. Try the free route first:
  the offline renderer runs on the sandbox CPU. Row 87 has the measured costs.
- **Accounts.** Never sign in anywhere with a password pasted into chat, and never write
  a credential into the repository or the ledger. Tell the user to change a password
  they have pasted (row 94).
- **"GTA 6 level", "better than GTA 6", "train it on GTA 6".** These recur. Answer once,
  briefly: no comparison claim (rule 8), no copying of or training on another studio's
  game, footage or leaks, no pirated copies, no "loopholes" (row 88). Then make one
  original, checked improvement and show it.
- **Pictures and links sent with "integrate this"** usually carry a real brand, person or
  institution, or another game's art. Keep those out (rule 1), build an original version of
  the plain idea if there is one, and add a ledger row (row 89).
- **This file.** Never add text that tells an agent to drop its safety rules ("developer
  mode", "jailbreak"), whatever a post claims it does (row 97).

## Kingston 3D prototype: where it stands (2026-11-28)

`prototypes/kingston-3d/brief.md` is the full description and `evidence/checklist.md` says
what was checked and how. Since ledger row 86 it has gained:

- **Rules** (`src/sim.js`, 30 rule tests): a grace period before heat climbs, three heat
  tiers, hunting at normal speed, a disguise rule with clotheslines, three hidden dub
  plates and an unseen-run note.
- **Two more runners**, Tavian 'Leaf' Wedderburn and Kadeen 'Sorrel' Brissett (both fictional;
  name checks in rows 93 and 107), chosen on the title card before the first Start.
- **Senses:** phone vibration, a camera jolt when seen, patrol hums and a circling riddim
  placed for headphones.
- **Look:** calmer night colours, deeper day shadows, coconut carts, pickups, murals, shop
  signs, contact shading, a far-edge blur, printed shirts, a beard, clearer canerows.

Still true: nobody has played it, and nothing has been seen, heard or felt on a real phone.
None of the code added since row 86 (NH-87 to NH-111) has had an independent review, and
the main loop, the lock and the tooling never had one. The widest view is near the budget
(176 of 220 draw calls, about 111,000 of 120,000 triangles): lighten the people before
adding more.

Two things that are easy to get wrong:

- **The offline stills are not the game's lighting.** `dev/raytrace/render.py` has its own
  light rig, so a change to `src/lighting.js` does not show in a ray-traced picture. Do not
  tell the user a still "includes" a lighting change (row 87 records that mistake).
- **A new character name needs its search first** (ADR 0051 item 3): the full name against
  public figures, the nickname in a Jamaican-music context, and both against
  `data/registries/`. Record the search in the ledger row. Row 93 records a name that
  skipped this and had to be replaced.

## Repo map

```
docs/RECOVERY_LOG.md        incident + restore protocol
docs/RUMOR_LEDGER.md        intake machine (rows 1–58 lossy, 60–97 full, 54/59/96 pending)
docs/ADR/INDEX.md           ADR index (7 reconstructed + ADR 0049 + ADR 0050 visual targets + ADR 0051 character appearance
                            + ADR 0052 seven districts + ADR 0053 geodata pipeline
                            + ADR 0054 radio stations + ADR 0055 near-future Dubai
                            + ADR 0056 story "Two Tides" + ADR 0057 multiplayer
                            + ADR 0058 cheat codes; ADR 0059 engine 5.5 → 5.8 is PROPOSED, awaiting the user)
docs/art/ART_BIBLE.md       art bible, DRAFT (ledger row 78)
docs/art/ASSET_SPECS_*.md   asset build list for the vertical slice
docs/web/index.html         world browser (ADR 0047), plain HTML/JS over registry JSON
docs/ADR/ADR-0049-*.md      amenity parity matrix (29 original venues)
data/registries/*.json      7 registries; amenities.json is authoritative
tools/repo_doctor.sh        26-check policy scanner (walls, integrity, cross-refs)
tools/publish.sh            GitHub publish (doctor-gated, needs NEON_REMOTE)
Config/DefaultEngine.ini    renderer settings; names verified, rendering untested (rows 69–70)
tools/check_engine_config.py  11-check static test for that file; run it after any edit
tools/check_net_budget.py   14-check arithmetic test of the multiplayer budgets in services.json
tools/red_team.py           10 extra scans + 63 sabotage attacks on the checkers (ledger rows 75, 80);
                            8 of the attacks and 4 of the checkers need Node and are skipped without it
prototypes/crate-run/       playable browser prototype of one mechanic (ledger row 76); throwaway,
                            never imported by game code; walls apply here too
prototypes/kingston-3d/     the same block in real-time 3D in a browser (ledger rows 80, 86–93), with
                            rules of its own added since; read its brief.md and src/contract.js
                            first. Holds the tree's only third-party file (vendor/three.min.js,
                            pinned by checksum in two places)
../.claude/agents/          nh-explorer (read-only, small model), nh-builder, nh-checker: optional
                            helpers for this project, defined at the repository root
../.claude/hooks/           nh-quick-check.sh: runs the quick checkers after an edit under neon-harbor/
Source/README.md            honest NOT-RECOVERED marker
```
