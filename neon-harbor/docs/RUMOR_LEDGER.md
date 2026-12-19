# RUMOR_LEDGER — Neon Harbor: Kingston

Intake machine for every external claim, link, screenshot, "leak", and brand encounter.
Six close categories: **ADOPT** (into architecture), **DEDUPE** (already handled),
**DEFER** (parked with a condition), **GOSSIP** (no action), **REFERENCE** (evidence only),
**POLICY** (becomes a rule). Four walls, enforced by the doctor on every run:
real-person likeness / real brands / R* canon characters / real institutions.

> **NH-REBUILD-1 note:** rows 1–58 below are a **lossy reconstruction** from the project
> log after sandbox recycle (see `RECOVERY_LOG.md`). Each row is marked
> `[RECONSTRUCTED-LOSSY]`; verbatim text and per-row evidence were not recoverable.
> At NH-REBUILD-1, rows 60–62 were live, full and evidence-linked. Every row from 60 on is
> live and full; the Open PENDING queue at the end lists what is still pending.

## Rows 1–58 — lossy summary block

| Row | Class | Summary | Close | Tool deposited |
| --- | --- | --- | --- | --- |
| 0001–0009 | rumor wave | Early GTA6 rumor screenshots, map-size claims, release-date rumors | GOSSIP / REFERENCE | intake template |
| 0010 | fake API | "GTA6 API" service offering scraped data | DEFER (never consume online services) | §0 no-online-services rule |
| 0014 | AI forgery | AI-generated "leak" images with artifact trails | GOSSIP | AI-leak forensics checklist (ADR 0014) |
| 0034 | real person | Screenshot featuring a real public figure's likeness | POLICY | real-person likeness wall |
| 0037 | real person | Second likeness incident, different feed | DEDUPE | wall enforced in doctor |
| 0039 | R* canon | R* canon character name surfaced in fan content | POLICY | canon-character wall (Jason/Lucia/…) |
| 0043 | real institution | Real institution branding in propaganda-style intake | POLICY | institutions wall + scan |
| 0044 | brand | Real firearms/automotive/eVTOL brands in fan renders | POLICY | trademark scan |
| 0054 | link | Link ingest, content never reached the ledger | **PENDING** | — |
| 0057 | currency claim | "Dual-currency economy" claim vs single-currency design | POLICY | single-currency guard |
| 0065 | DLL claim | "Install this DLL to import content" style intake | POLICY | DLL ban in doctor |
| 0083 | political figure | Political-figure imagery in a rumor collage | POLICY | political-figures scan |
| 0085 | institution | Real-bank / real-agency marks in mock screenshots | POLICY | institutions scan |
| 0059 | link | Instagram (borntoseephoto) "integrate the videos decode and embedd" — no browsing capability; needs pasted content. "Decode and embed" of video would fail §0 if runtime/online; acceptable only as dev-time STUDY material | **PENDING** | — |

(All unlisted rows in 1–58 were closed GOSSIP/REFERENCE/DEFER without architectural
impact; their verbatim entries were lost with the tree. The machine's rules — the six
categories, the four walls, and the tool list above — were fully recovered and remain
binding.)

## Row 60 — "GTA6 upload that just released" — evidence pass

- **Class:** REFERENCE (parity evidence for ADR 0049)
- **Claim as received:** user: "all the amenities from gta six upload that just released."
- **Verified timeline (web, 2026-11-10):**
  - GTA VI launch date confirmed **2026-11-19** — Rockstar Newswire, Nov 6 2025:
    https://www.rockstargames.com/newswire/article/ak3ak31a49a221/grand-theft-auto-vi-is-now-set-to-launch-november-19-2026
  - **Launch Trailer** — Oct 15, 2026 (Newswire listing, original score by Justice, Oct 29):
    https://www.rockstargames.com/newswire/article/9k2kaa1o3297k9/grand-theft-auto-vi-an-extended-look
  - ***An Extended Look*** ~30 min gameplay — premiered Aug 27, 2026 (Newswire, Aug 6 2026).
  - **Launch Gallery** — Nov 5, 2026; **Pre-Load begins today, Nov 10, 2026**
    (Newswire, Nov 3 2026).
- **Amenity evidence:**
  - IGN, Aug 27 2026 — 18 side activities:
    https://www.ign.com/articles/heres-every-gta-6-side-activity-weve-spotted-so-far
  - Red Bull, Nov 6 2025 — Trailer 2 side activities (incl. boat customisation,
    litter-picking, hunting, MMA cage):
    https://www.redbull.com/us-en/gta-6-side-activities
- **R* features page `rockstargames.com/GTAVIfeatures` returned 404 on fetch** — not used
  as a source.
- **Close:** REFERENCE → feeds row 61. **No R* text, names, trade dress, or assets enter
  the repo** — only activity *categories*, each translated per ADR 0049.

## Row 61 — User directive: full amenity parity, original IP

- **Class:** ADOPT
- **Received:** "add everything I'm missing … keep it original to make it marketable."
- **Interpretation:** parity on *category and density*, never on content. Every evidenced
  GTA 6 amenity category gets an original Neon Harbor translation with an original venue
  brand. This is what makes the game marketable: we own every name, logo, venue and
  character; nothing to license, nothing to pull under trademark or trade-dress claims,
  and a distinct identity (Jamaica / Virginia) instead of a Vice City clone.
- **Close:** ADOPT → **ADR 0049 — GTA6 Amenity Parity Through Original Translation** +
  `data/registries/amenities.json` (27 entries).

## Row 62 — User re-affirmation of setting anchors

- **Class:** POLICY
- **Received:** "Remember, it's gta and jamaica, silver springs and alexandria, virginia."
- **Interpretation:** genre = GTA-style open world; anchors = Kingston Jamaica, Silver
  Springs, Alexandria VA. Standing ADR 0008 (four districts incl. Dubai) is **unchanged**;
  the three named districts are the user-named anchors and receive the amenity density
  emphasis in ADR 0049. Dubai district status flagged for the next user check-in, not
  silently altered.
- **Close:** POLICY → ADR 0008 note + ADR 0049 district weighting.

## Row 63 — User directive: "just like GTA 6 graphics and all 150 GB"

- **Class:** POLICY (and partial ADOPT)
- **Received (2026-11-10):** "Add what I am missing make it just like gta 6 graphics and all 150 gb"
- **Interpretation:**
  - *"Just like GTA 6 graphics"* → refused as stated. It is a likeness and trade-dress
    target, and CLAUDE.md rule 8 bans comparisons to R* titles. Adopted instead: original
    art direction with per-tier fidelity targets in **ADR 0050** (PENDING measurement).
  - *"All 150 GB"* → refused as a goal. Install size is an output of authored assets,
    produced in Unreal Editor on the developer's machine. Padding the repo is
    fabrication (rule 7).
  - *"What I am missing"* → ADOPT for the gaps this tree names itself:
    - vehicles registry 7 → 17 rows (10 NEW originals, labelled as not recovered)
    - `docs/web/` world browser (ADR 0047)
    - ADR 0050
- **Close:** POLICY → ADR 0050 · ADOPT → vehicles.json, docs/web/.

## Row 64 — User directive: "With dread heads and ethiopian woman and jamacians with waves"

- **Class:** ADOPT
- **Received (2026-11-10, verbatim):** "With dread heads and ethiopian woman and jamacians with waves"
- **Interpretation:** add original cast members with locs, Ethiopian women, and
  Jamaicans with 360 waves (the hairstyle). Respectful and skilled roles, with hairstyle
  locked as identity on every tier.
- **Evidence for the setting fit:** the DC region (including Alexandria and Silver
  Spring, MD) is widely described as home to the largest Ethiopian community in the US.
  Size estimates vary.
  - https://en.wikipedia.org/wiki/Ethiopians_in_Washington,_D.C.
  - https://ggwash.org/view/39188/dcs-little-ethiopia-has-moved-to-silver-spring-and-alexandria
- **Name screening (web search, 2026-11-10):**
  - **"Delly Ranks" (NH-REBUILD-1 row CR-PERF-02) matches a real Jamaican dancehall
    artist** (Delly Ranx, also spelled Delly Ranks):
    https://en.wikipedia.org/wiki/Delly_Ranx. The row was renamed, because wall W1
    outranks byte-fidelity.
  - The first replacement nickname, "Echo", matched two real Jamaican artists
    (Echo Minott and General Echo):
    https://www.roots-archives.com/artist/400. The final name is
    Ranford 'Lighthouse' Campbell.
  - "Skyline" was rejected because it is a Kingston music compilation series.
  - All other new nicknames, and the manifest's "Marlene 'Zinc' Pryce", returned no
    public-figure match.
  - Candidate "Errol Dixon" was dropped as a likely real musician.
  - The other new names returned no public-figure match.
- **Cultural terms (sourced):**
  - Shuruba is a traditional Ethiopian scalp-braid style:
    https://www.undp.org/index%2Ephp/ethiopia/stories/shuruba-providing-healing-and-sanctuary-women-through-beauty-braids-and-cornrows
  - Habesha names are patronymic, with no family surname:
    https://en.wikipedia.org/wiki/Habesha_naming_conventions
- **Flag for the user:** the source articles place the Ethiopian community in
  **Silver Spring, Maryland**. This project's district is "Silver Springs, Virginia
  (user designation)". The user should confirm which one was meant. Nothing has been
  changed.
- **Close:** ADOPT → ADR 0051 + `data/registries/crews.json` (8 new rows, 1 rename).

## Row 65 — User directive: seven places + top-tier satellite imagery

- **Class:** ADOPT (districts) + POLICY (sensitivity, build-time geodata)
- **Received (2026-11-10, verbatim):** "Silver springs va alexandria va washington d.c jamacia Ethiopia ERTRIEA AND DUBAI ADD ALL THESE PLACES USE SATILLITE IMAGERY TECH TOP TIER AS OF TODAY"
- **Silver Springs, VA confirmed:** a populated place in Fairfax County, inside the
  Rose Hill CDP, at about 38.784 N, 77.129 W. It is also a neighbourhood name in the
  City of Alexandria.
  - https://virginia.hometownlocator.com/va/fairfax/silver-springs.cfm
  - https://nesbittrealty.com/guide/alexandria/s/silver-springs
  - The row-64 question about Maryland is closed: the user meant Virginia.
- **Silver Springs pin and the glass-bottom boat heritage:** the glass-bottom boat
  heritage in the district's character is from **Silver Springs, Florida**:
  https://www.floridastateparks.org/park/Silver-Springs . The Virginia pin is
  PROPOSED. Terrain mismatch is an open item in ADR 0053.
- **District character lines (sourced):**
  - Asmara: inscribed 2017 as "Asmara: A Modernist African City", with wide
    boulevards and modernist cafes:
    https://whc.unesco.org/en/urban-heritage-atlas/asmara
  - Addis Ababa: about 2,355 m elevation, Merkato open-air market, coffee-ceremony
    culture (travel-guide sources, so moderate confidence):
    https://africamap.net/capitals/addis-ababa ,
    https://www.globaltravelerusa.com/mercato-addis-ababa/
- **Ethiopia–Eritrea situation (latest found: mid-October 2026):**
  - The two countries severed diplomatic ties, amid escalating fighting in northern
    Ethiopia: https://www.aljazeera.com/news/2026/10/2/ethiopia-eritrea-break-ties-does-the-conflict-risk-becoming-regional-war
  - Each side accused the other of launching war: https://www.aljazeera.com/news/2026/10/9/ethiopia-and-eritrea-accuse-one-another-of-launching-war
  - Policy: civilian city life only, no conflict or cross-district hostility content
    (ADR 0052).
- **Satellite / geodata evidence (ADR 0053):**
  - The 30 cm class is the finest commercial optical imagery; a 25 cm claim is
    unverified: https://skyfi.com/en/blog/high-resolution-satellite-imagery ,
    https://space-solutions.airbus.com/imagery/our-optical-and-radar-satellite-imagery/pleiades-neo/
  - The 10 cm provider is not operating (lost contact, pivoted):
    https://albedo.com/post/clarity-1-what-worked-and-where-we-go-next
  - Streamed photorealistic 3D tiles: offline caching is barred per the provider's
    policy, from forum and secondary sources, so **re-verify**:
    https://mapsplatform.google.com/resources/blog/commonly-asked-questions-about-our-recently-launched-photorealistic-3d-tiles/
  - US national lidar programme products are public domain:
    https://www.usgs.gov/media/images/washington-dc-3dep-lidar-derived-dsm-time-daylight
  - US agricultural aerial imagery is public domain at 60 cm GSD (2025 vintage shown
    for one state; **Virginia/DC vintage PENDING**):
    https://catalog.data.gov/dataset/national-agriculture-imagery-program-naip-imagery
  - Global 30 m DEM licence (the commercial-use clause still needs a re-read):
    https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf
  - Sentinel data is free, full and open, with a modified-data attribution notice:
    https://ads.atmosphere.copernicus.eu/licences/ec-sentinel
  - OSM / ODbL: a game is a produced work, and attribution plus data-on-request apply:
    https://osmfoundation.org/wiki/Licence_and_Legal_FAQ
  - Unreal offline import is more reliable through Landscape heightmaps than tile
    streaming (community reports):
    https://community.cesium.com/t/custom-heightmaps-in-unreal-engine-5/20043
- **Close:**
  - ADOPT → ADR 0052 + `districts.json` (7 rows; the 3 new rows have 0 amenities,
    R5 is unchanged)
  - POLICY → ADR 0053 (build-time only, imagery as reference, purchase PENDING)
  - No imagery was acquired in this revision.

## Row 66 — User directives: radio, Silver Spring MD, graphics question, hairstyles

- **Class:** ADOPT (radio, hair, district) + POLICY (no streaming) + answer
- **Received (2026-11-10, verbatim):**
  - "Connect radio station to latest Jamacian reggae live dance hall livealso afro beats live also possibly use youtube"
  - "Did you mean Silver Spring, Maryland yes"
  - "Did you use gta 6 level graphics?"
  - "Add all jamacian and ethiopian hairstyles"
- **Silver Spring:** the user confirmed **Maryland**. This supersedes the Virginia pin
  in row 65.
  - The place is named for a mica-flecked spring found in 1840:
    https://boundarystones.weta.org/2022/03/22/whats-name-silver-spring
  - Centre about 38.996 N, 77.028 W: https://en.wikipedia.org/wiki/Silver_Spring,_Maryland
  - It fits the row-64 evidence that the region's Ethiopian businesses concentrate
    there.
  - The district id stays `silver-springs`.
- **Radio (ADR 0054):**
  - YouTube's developer policies bar separating audio from video and background
    play: https://developers.google.com/youtube/terms/developer-policies-guide
  - A commercial song needs a sync licence and a master-use licence, and expiring
    terms can pull a game from sale:
    https://www.carltonfields.com/insights/publications/2019/getting-creative-video-games-sync-rights-wrongs ,
    https://usethirdchair.com/blog/music-licensing-for-video-games-rights-and-deal-terms
  - Station names searched ("Blue Mountain Roots Radio", "Zinc Roof Live",
    "Afro Current"): no existing station found.
  - Close: three offline, simulated-live stations; 0 tracks cleared; music PENDING.
- **Graphics question:** answered **no**. This repository holds no rendered graphics
  at all: only docs, data and a registry browser. ADR 0050 holds targets, all PENDING.
  No comparison to any other title is made (rule 8).
- **Hairstyles (ADR 0051, `crews.json → hair_styles`, 8 → 28):**
  - Ethiopian/Eritrean: albaso, shuruba variants, asa shuruba, gilbach (Tigray),
    gofere, mertu (Oromo):
    https://ethiopianbusinessreview.net/returning-to-roots/ ,
    https://ethiopedia.blogspot.com/2008/07/ethiopian-hair-styles.html ,
    https://omirenstyles.com/habesha-hairstyling-traditions/
  - Asa shuruba and shuruba worn open at the shoulders:
    https://solomon-abate.blogspot.com/2020/09/hair-style-as-expression-of-ones-culture.html
  - Jamaican: canerows (with and without beads), traditional/freeform locs,
    and dancehall statement styles:
    https://en.wikipedia.org/wiki/Cornrows ,
    https://jamaica-star.com/article/entertainment/20180328/star-fashion-dancehall-style-%E2%80%98hair%E2%80%99-stay
  - A trademarked locking-method name was found in the first draft and replaced
    with the generic "microlocs":
    https://trademarks.justia.com/745/76/sisterlocks-74576996.html
  - Bantu knots have a local Jamaican name whose origin is contested, so the
    registry uses the neutral name and leaves in-game naming to a stylist:
    https://jamaicans.com/?p=152404
  - "All" is not claimed. Sources are blogs and press, so regional attributions are
    indicative. Two styles are marked `pending` for stylist review. No Hamar or
    Afar style was added, because no usable source was found.

## Row 67 — User directive: 60 fps (and a video link)

- **Class:** ADOPT (frame rate) + POLICY (DEDUPE of row 63)
- **Received (2026-11-10):** a video link, https://youtu.be/GLZP4bhvBrs , with a
  request to "train it on Gta 6 graphics for the absolute match"; then the
  clarification, verbatim: "I mean 60 fps".
- **Link:** not opened. **PENDING**: the user is asked to describe in words what in
  the video matters.
- **Interpretation:**
  - An exact match of another title's graphics stays refused (rule 8, row 63).
    Nothing in this repo can be "trained": it holds no graphics and no model.
  - **60 fps is adopted** as the frame-rate target on all four tiers.
- **Close:** ADOPT → ADR 0050 (60 fps on T0–T3, resolution scales, content gates).
  Targets remain PENDING measurement.

## Row 68 — User directive: "highest quality RTX graphics" (screenshot)

- **Class:** ADOPT (settings class) + REFERENCE (screenshot)
- **Received (2026-11-10):** a phone screenshot of a short video, with the verbatim
  request "Get it to the highest quality rtx graphics". The overlay reads
  "RTX 5090 · 236 FPS · 4K · DLSS 4". The footage is another studio's superhero game.
  This resolves row 67's PENDING link: the user has now shown what matters in it.
- **Forensics (ADR 0014):** a third-party benchmark short, not first-hand. The frame
  rate shown is not verified, and overlays of this kind usually include generated
  frames. Used as evidence of a **settings class** only.
- **Tech status (web, 2026-11-10):**
  - DLSS 4.5 multi frame generation and an updated ray reconstruction are broadly
    available; DLSS 5 launched in autumn 2026 for RTX 50 series only, in very few
    games: https://www.nvidia.com/en-us/geforce/news/dlss-5-faster-ai-model-hogwarts-legacy-rtx-spark-laptops/ ,
    https://en.wikipedia.org/wiki/Deep_Learning_Super_Sampling
  - UE 5.5: MegaLights is experimental, the Path Tracer is production-ready, and
    Lumen can run at 60 Hz with hardware support:
    https://www.pugetsystems.com/blog/2024/11/06/unreal-engine-5-5-from-smpte-2110-to-megalights-whats-new-and-noteworthy/ ,
    https://tomlooman.com/unreal-engine-5-5-performance-highlights/
  - Ray reconstruction plugin support for UE 5.5: not confirmed, so PENDING.
- **Close:** ADOPT → ADR 0050 "RTX Ultra mode" (optional PC preset above T0, all
  targets PENDING). No art or look is taken from the referenced game.

## Row 69 — User directive: "Add the best graphics to my video game"

- **Class:** ADOPT (engine config) + answer
- **Received (2026-11-10, verbatim):** "Add the best graphics to my video game then explain the level of graphics you reached"
- **What could honestly be added:** `Config/DefaultEngine.ini`, the Unreal renderer
  settings file. Five lines are active (Lumen GI, Lumen reflections, hardware ray
  tracing, Lumen on hardware ray tracing, Virtual Shadow Maps). They match a
  community-posted working block:
  https://forums.unrealengine.com/t/is-there-a-way-to-turn-on-ray-tracing/574192
- **PENDING lines (commented out in the file):** Nanite, distance fields, skin cache,
  TSR, MegaLights, hit lighting, DX12/SM6. Their names were not verified for UE 5.5.
- **Known risk:** an engine bug report describes a memory leak in packaged builds
  with ray tracing on under some settings:
  https://issues.unrealengine.com/issue/UE-268241 . Test packaged builds.
- **Level reached, stated plainly:** zero rendered pixels. The repo now holds a
  graphics plan (ADR 0050) and an untested settings file. Visual quality comes from
  art assets and a compiled build, and neither exists yet.
- **Close:** ADOPT → `Config/DefaultEngine.ini` (UNTESTED).

## Row 70 — User directive: "Find a way to and fix the issue Test it"

- **Class:** ADOPT (verification + test)
- **Received (2026-11-10, verbatim):** "Find a way to  and fix the issueTest it"
- **The issue:** row 69's settings file was untested, with seven unverified names.
- **What was tried:**
  - Running Unreal here: not possible (no engine, no GPU).
  - Epic's documentation site: blocked by this session's network policy.
  - Web search of public Unreal sources: worked.
- **Verified (names, and values where stated):**
  - `r.MegaLights.EnableForProject`, added in UE 5.5:
    https://unrealdirective.com/resources/console-variables/r-megalights-enableforproject/
  - `r.Nanite.ProjectEnabled`, `r.GenerateMeshDistanceFields` and
    `r.SkinCache.CompileShaders`, seen together in a UE 5.5 project's renderer block:
    https://forums.unrealengine.com/t/rendering-differences-between-5-5-and-5-7/2687111
  - `r.AntiAliasingMethod` 4 = TSR:
    https://indxzero.github.io/ue544cvarwiki/articles/r.antialiasingmethod
  - DX12 and SM6 lines in the Windows target section:
    https://indxzero.github.io/ue544cvarwiki/articles/d3d12targetedshaderformats
  - `r.Lumen.HardwareRayTracing.LightingMode`: the name is confirmed, but sources
    disagree on whether 1 or 2 is the wanted mode, so it stays commented out:
    https://unrealdirective.com/tips/lumen-hit-lighting-reflections/
- **Fix:** nine renderer settings and two Windows target settings are now active.
  MegaLights and hit lighting stay off by default (experimental / value unsettled).
- **Test:** `tools/check_engine_config.py`, 10 static checks. It passed on the real
  file and failed correctly on a deliberately broken copy. It also runs in CI,
  together with the doctor.
- **Still untested:** rendering. The sources are community references, not Epic's
  own pages. Nothing has been opened in Unreal Engine.
- **Close:** ADOPT → `Config/DefaultEngine.ini`, `tools/check_engine_config.py`, CI job.

## Row 71 — User directive: "Try to out do gta 6 graphics"

- **Class:** POLICY (rule 8 stands) + ADOPT (ambition restated as own-build tests)
- **Received (2026-11-10, verbatim):** "Try to out do gta 6 graphics"
- **Interpretation:** an ambition, not a request to copy. No comparison claim is made
  or will be made (rule 8, ADR 0044). The ambition is restated as four areas where
  this game can lead in its class: textured hair, skin under real light, district
  light identity, and density per block. Each has a pass test run on our own build.
- **Honest status:** no graphics exist yet, so nothing has been outdone or matched.
- **Close:** ADOPT → ADR 0050 "Where Neon Harbor aims to lead" (PROPOSED), with a
  one-block vertical slice as the first build target.

## Row 72 — User directive: four reference videos + futuristic smart-city Dubai

- **Class:** REFERENCE (videos) + ADOPT (design) + POLICY (two refusals)
- **Received (2026-11-10):** four uploaded videos and a request to add what is
  missing, to give insight on beating the genre leader, and for "futuristic smart
  cities in dubai".
- **Forensics (ADR 0014), frames reviewed:**
  1. A suited man fights in a phone shop; shelves and stock are destroyed.
  2. A flying luxury car leaves a villa. It carries a **real carmaker's badge**
     (wall W2) and warped lettering.
  3. A work crew converts a floor into a glass-topped reef pool.
  4. Futuristic sea-platform homes, a hologram kitchen, towers with sky traffic; a
     generator watermark is visible.
  - All four appear AI-generated, with no first-hand source. They are used as concept
    reference only. No frame, design, logo or likeness enters the repo.
- **Refused:**
  - Speaking as a former employee of the genre leader. No insider knowledge exists
    here, and claiming it would be an invented fact (rule 7).
  - Any claim of collaboration with, or action against, named real people.
- **Close:** ADOPT → ADR 0055 (near-future Dubai; destructible interiors, flying
  vehicles behind the M3.5 gate, property renovation, smart homes), all PROPOSED.
  No registry counts changed.

## Row 73 — User directive: "a great storyline like power by 50 cent"

- **Class:** ADOPT (original story) + POLICY (genre reference only)
- **Received (2026-11-10, verbatim):** "Also add a great storyline like power by 50 cent"
- **Interpretation:** the named TV drama is a genre reference: a prestige crime saga
  about a double life and going legitimate. Nothing from it is copied: no characters,
  plot lines, names, scenes or dialogue (walls W1, W3). Its title and its producer's
  name stay out of all content files.
- **Name screening (web search, 2026-11-10):** Imani Vassell, Carver Tulloch,
  Dane Vassell, Soraya Al-Marri and Winston Vassell returned no public-figure match.
  The search was one grouped query; this is not legal clearance.
- **Close:** ADOPT → ADR 0056, story bible "Two Tides": 5 acts, 48 missions
  outlined by act, 4 endings. No mission rows written yet.

## Row 74 — User directive: multiplayer, tested, "no glitches no lagging"

- **Class:** ADOPT (design + budgets + test) + POLICY (rule §0 amended)
- **Received (2026-11-10, verbatim):** "Make it multi-player..train test and debugg no glitches no lagging using top tier tech"
- **Rule conflict:** rule §0 banned all online activity. The user's directive
  outranks it, so the rule is amended narrowly: single-player stays fully offline,
  and multiplayer is an opt-in mode (ADR 0057).
- **Tech status (web, 2026-11-10):** Unreal's Iris replication and Mover movement
  systems are still described as experimental, and were reported incompatible with
  each other. The proven stack is chosen instead:
  https://www.strayspark.studio/blog/iris-replication-unreal-engine-opt-in-2026 ,
  https://forums.unrealengine.com/t/iris-network-prediction-plugin-incompatibilities/2651670
- **Test and debug actually done:** `tools/check_net_budget.py`, 13 arithmetic
  checks. Draft 1 of the design **failed** (397 kbps needed against a 256 kbps
  budget). Draft 2 passes at 179 kbps (PC tiers) and 88 kbps (phones).
- **Not done, and not possible yet:** any real network or play test. No build
  exists. "No lag" cannot be promised for any online game; the targets are stated
  as felt delay.
- **Close:** ADOPT → ADR 0057, `services.json → multiplayer`, CI step. All budgets
  PENDING measurement.

## Row 75 — User directive: "Train test and debug use red team tactics"

- **Class:** ADOPT (adversarial testing of everything that exists)
- **Received (2026-11-11, verbatim):** "Train test and debug use red team tactics"
- **Scope:** only things that exist can be attacked: this repo's three checkers, the
  registry data and the world browser page. No game build exists, so no game,
  network or rendering attack was possible.
- **Method:** copy the tree, sabotage the copy in one specific way, run every
  checker, and count the attack as caught only if a checker fails cleanly.
- **First run: 10 of 28 attacks caught, 18 holes.** Examples:
  - A banned word got past the doctor when written as JSON escapes, with
    look-alike letters, with an invisible character, in a non-JSON file, or in
    `Config/`.
  - The doctor did not notice an eighth registry file, a duplicate amenity id, or
    crew and radio rows pointing at things that do not exist.
  - The net budget check passed with negative counts, zero-byte updates, a deleted
    class, a 1 Gbps budget or raised delay limits, and crashed on four bad inputs.
  - The engine check ignored a second ini file.
- **Fixes:**
  - `check_net_budget.py`: input validation with hard ceilings (N0), no crashes;
    14 checks.
  - `check_engine_config.py`: no other files in `Config/` (E11); 11 checks.
  - `tools/red_team.py`: 8 scans the doctor's text search cannot do, plus the
    attack suite, grown to 43 attacks. The doctor is unchanged at 26 checks.
- **Second pass (review):** the new scans had skipped `tools/` and `Source/`, which
  rule 1 also protects. Three more attacks got through there, including a banned
  word in a file merely *named* like the doctor. The scans now cover all four
  content folders and exempt only the doctor's exact path.
- **Result: 43 of 43 attacks caught.** The suite runs in CI.
- **World browser:** registry data filled with script-injection text rendered as
  plain text; no script ran (headless browser test, one-off).
- **Limits:** an attack suite only proves the attacks someone thought of. Look-alike
  detection covers Greek, Cyrillic and full-width letters, not every script.
- **"Train":** nothing in `neon-harbor/` is a trainable model. The Iris classifier in
  the parent repository was probed with out-of-range inputs and now flags them; it
  was not retrained.
- **Iris API (parent repo):** fuzzing found one crash (a huge integer gave a 500)
  and three weaknesses (5 MB bodies accepted, impossible flowers answered without
  warning, no security headers). All fixed, with 14 regression tests.
- **Structural limits:** the checkers live in the repo they guard, so anyone who can
  edit the data can also weaken a checker; and `tools/publish.sh` still runs only
  the doctor.
- **Close:** ADOPT → `tools/red_team.py`, hardened checkers, CI step.

## Row 76 — User directive: use the Claude Code Game Studios repository

- **Class:** REFERENCE (method) + ADOPT (one prototype) + DEFER (full install)
- **Received (2026-11-14):** https://github.com/Donchitos/Claude-Code-Game-Studios with
  a request to use it to finish the game.
- **What it is (read at release 1.3.0, commit abc0de7, MIT licence):** a template that
  sets Claude Code up as a game studio: 49 agent definitions, about 70 skills, 15
  hooks and 54 helper scripts.
  - Its own README says what has been shown to work: building a small playable
    **browser** game from a one-page brief, and growing one such game.
  - The same README says the engine route (including Unreal) is **not yet shown**.
- **Audit before use:**
  - The hooks and scripts were searched for network and code-execution calls. The
    only network use found is a daily check of its own release page and an optional
    download of a 3D library.
  - That was a search, not a full read of every script. Nothing from the clone was
    executed.
- **DEFER — installing the template:**
  - It must sit at a repository's root, and the root here is the Iris capstone.
  - Its 15 hooks would run in every session and intercept every commit and push.
  - Its collaboration rules (ask before every write) conflict with this repo's.
  - Revisit once Neon Harbor has its own repository.
- **ADOPT — its method, by hand:** one-page brief → one playable prototype → check it
  in a headless browser → mark each brief line built or not assessed. No file was
  copied from the template.
- **Result:** `prototypes/crate-run/` — "Crate Run", one Kingston block from Act 1
  (ADR 0056).
  - Opened from the file at phone and desktop sizes: no errors; touch and keyboard
    move the player; a scripted run delivers a crate; win and both lose screens reached.
  - Four bugs found and fixed by the checks: overlays that never hid, a crate that
    jumped back into the player's hands, the Space key dying after a HUD click, and
    view cones too dim at night.
  - Also checked: a foldable-size screen, roofs blocking sight, patrol speed ramp,
    pause and restart, and the 6:45 PM look with five patrols.
  - Sound and difficulty are **not assessed**. **Not yet played by a person.**
- **Rule 8:** no comparison to any other title is made. This is a flat 2D prototype
  of one mechanic, not the game's graphics.
- **Close:** REFERENCE + ADOPT → `prototypes/crate-run/`; red-team scans now cover
  `prototypes/` (44 attacks).

## Row 77 — User directive: integrate a "complete cheat codes list" image

- **Class:** GOSSIP (the image) + POLICY (walls) + ADOPT (the category)
- **Received (2026-11-14):** a screenshot of a social-media reel titled as a complete
  cheat list for the genre leader's upcoming game, with the request "Integrate this
  into my game".
- **Forensics (ADR 0014):**
  - Row 60 records that game's launch as 2026-11-19, five days after this image.
  - The table has typos ("Clax Wanted Level", "Garbage Track") and repeated row
    numbers. The art looks AI-generated. It comes from a fan account, not the
    publisher.
  - Web check (2026-11-14): the game launches 2026-11-19 and no official cheat codes
    have been published; guide sites say any list claiming otherwise is invented:
    https://www.gtabase.com/gta-6/gta-6-cheats-ps5-cheat-codes ,
    https://www.gtaboom.com/will-gta-6-have-cheat-codes-thousands-are-searching-for-gta-6-cheats-already-42b9
  - Close: **GOSSIP**. It is not evidence of that game's real codes.
- **Walls:** the image's title art, character likenesses, vehicle names and button
  sequences are another studio's material. None enter the repo (W2, W3).
- **ADOPT — a cheat-code system, on the user's request:** nothing is adopted from the
  image (unverifiable media never adopts). The basis is the user's ask for cheat
  codes plus the M1 milestone's existing "weapon cheat rows" slot.
  - ADR 0058 and `services.json → cheat_codes`: 21 codes with original names and
    randomly generated 8-input sequences. Vehicle codes spawn only this project's
    registry vehicles.
  - No cheat grants currency, and none touches a story meter. The heat codes act on
    street heat, a separate transient value.
- **Prototype:** Crate Run gains three demo codes on a pause-menu pad, checked by
  real taps and keys.
- **Close:** GOSSIP + ADOPT → ADR 0058; red-team scan RT9 and eight new attacks.

## Row 78 — User directive: use the template "to get me to gta 6 level graphics"

- **Class:** POLICY (rule 8, DEDUPE of rows 63 and 71) + REFERENCE + ADOPT
- **Received (2026-11-15):** the Claude Code Game Studios link again, with the request
  to use it to reach the genre leader's level of graphics.
- **What the template can do for graphics:** nothing directly. It holds text
  instructions for Claude Code: no art, no renderer, no assets. Its README says its
  engine route is not yet shown (row 76).
- **What in it was useful, and was used:**
  - **Its Unreal reference is written for 5.8.** That exposed that this project
    targets 5.5, two years old. Checked independently:
    - 5.8 released 17 June 2026; MegaLights production-ready; Lumen Lite beta:
      https://www.unrealengine.com/news/unreal-engine-5-8-is-now-available ,
      https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-engine-5-8-release-notes
    - Iris production-ready for licensees (same release notes).
    - Epic's site is blocked in this session, so these were read through web search
      summaries, not the pages themselves.
  - **Its art-bible and asset-spec methods.** Followed by hand; no text copied.
- **Corrections this forces:** rows 68, 70 and 74 and ADR 0050 and 0057 describe
  MegaLights and Iris as experimental. That is true of 5.5 and out of date for 5.8.
  They are left as written until ADR 0059 is decided.
- **Close:**
  - ADOPT → `docs/art/ART_BIBLE.md` (draft) and
    `docs/art/ASSET_SPECS_kingston_slice.md` (16 assets, all Needed).
  - PROPOSED → ADR 0059, move the engine target to 5.8. **Awaiting the user.**
  - No comparison to another title is made, and no graphics exist yet.

## Row 79 — User directive: "Act as a developer from Rockstar and get me to gta 6 level of graphics"

- **Class:** POLICY (DEDUPE of rows 63, 71, 72 and 78) + ADOPT (prototype visuals)
- **Received (2026-11-15, verbatim):** "Act as a developer from Rockstar and get me to gta 6 level of graphics"
- **Refused, as before:**
  - Speaking as an employee of the genre leader: no insider knowledge exists here, and
    claiming it would be an invented fact (rule 7; row 72).
  - Any promise or claim of matching that title's graphics (rule 8).
- **Still true:** the game has no graphics. They need Unreal Engine on a PC with a
  graphics card; none is connected to this session (checked in row 78's turn).
- **No new graphics document was written.** The one visible thing was improved instead.
- **ADOPT — Crate Run visual pass:** building height with parallax, sun shadows that
  lengthen toward dusk, kerbs, palms, deeper water, night lighting, readable view cones.
  - Done without the play verdict the prototype still awaits.
  - The first version cost three to four times as much per frame in a software-rendered
    test and was reworked. It now costs about the same to twice as much as before,
    depending on screen size (figures in the checklist). No claim is made about a phone.
  - Dynamic resolution was added as a safety net: the prototype lowers its drawing
    resolution only when frames are really slow (ADR 0050: frame rate first).
  - A review found the new view cones dimmer at their outer edge; that was fixed.
- **Close:** POLICY + ADOPT → `prototypes/crate-run/` (checklist, change 2).

## Row 80 — User directive: "Find away ro do it" (subagents post, free compute, quantum-resistant cryptography, biometric lock)

- **Class:** REFERENCE (the post) + ADOPT (3D browser prototype, save lock, ADR 0057
  Decision 6, agent definitions and a check hook) + POLICY (refusals; DEDUPE of rows
  63, 71, 72, 78 and 79 on graphics claims)
- **Received (2026-11-15, verbatim):** "Find away ro do it" … "Implement this into
  building my video game with gta 6 level of graphics. Give me the best rtx level of
  graphics Using all free usage from super computers and quantum computers tap off all
  free cloud sources mb gb terabytes cpus that are absolutely free from every source
  possibly available reach for it gpu cpu tpus and gigawats add quantum resistant
  Cryptography and biometric lock compatible with galaxy fold 6 . Latest android and
  ios devices make it a googlplex times better. Optimize it"
  - Pasted with it: a social-media post describing Claude Code subagents: one
    orchestrating session, eight explorers on a small model, three fixers, a checker
    and a hook, with four links.
- **The post — REFERENCE.** Its links were not opened and its figures (a "200x" token
  saving, a "42/42" test result) are unverified and not repeated as fact. The
  mechanism itself was checked against Anthropic's own documentation
  (https://code.claude.com/docs/en/sub-agents and https://code.claude.com/docs/en/hooks):
  a project subagent is a Markdown file under `.claude/agents/` with `name`,
  `description` and optional `tools` and `model`; a `PostToolUse` hook in
  `.claude/settings.json` runs a command after an edit and can report back with exit code 2.
- **"Find a way" — what stood in the way, and the way taken.** Unchanged since row 78:
  the game's graphics need Unreal Engine on a PC with a graphics card, and none is
  connected. The way found is a different one, stated as such: the Kingston block as
  a **real-time 3D scene in a phone browser** (WebGL), with the same tested rules as
  Crate Run. It is a prototype of the place, not the Unreal game, and it has no ray tracing.
- **ADOPT — `prototypes/kingston-3d/` ("Crate Run 3D").** See its `brief.md` and
  `evidence/checklist.md` for what was built, checked and not assessed.
- **ADOPT — the post's working pattern, used to build it:**
  - Scouts on the small model looked up four outside topics; a second agent on the
    session's model re-checked every claim against primary sources before any of it
    could enter the repository. Unverified claims are marked as such or left out.
  - One builder per visual module (street, people, props, lighting), each working
    from its own screenshots; a fresh reviewer per module; a fixer per module.
  - The orchestrating session wrote the rules, the shared contract, the camera, the
    lock and the checks, and integrated the result.
  - For later sessions: `.claude/agents/nh-explorer.md` (read-only, small model),
    `nh-builder.md`, `nh-checker.md`, and a hook, `.claude/hooks/nh-quick-check.sh`,
    that runs the doctor, the red-team scan and the matching tests after an edit
    under `neon-harbor/`. Once it is registered in `.claude/settings.json` it runs in
    every later session of this repository until it is removed from that file.
- **REFUSED — "all free usage … from every source possibly available".** No account was
  created and no free tier was used. Reasons, with what was checked on 2026-11-15:
  - Stacking free tiers across accounts is against the providers' own terms. GitHub's
    Terms of Service allow one free account per person and forbid using Actions for
    work unrelated to the repository's software; Google Cloud's free-trial terms are
    for new customers only (both read directly). The same rule was found for Colab,
    AWS and Oracle in search summaries of their own pages.
  - No free tier was found that can run the Unreal editor with a graphics card: the
    free trials read offer no GPU or no quota for one, and free notebook services
    disallow remote desktops. This is an inference from separate terms, not one
    sourced statement.
  - **Supercomputers:** the free programmes found are research allocations by
    application (search-summary level). None is for commercial game development.
  - **Quantum computers:** IBM's free plan is up to 10 minutes of processor time in a
    rolling 28 days (read in IBM's documentation source). A quantum processor does
    not render graphics or run a game engine. Nothing here uses one.
  - **What free compute can honestly do for this project:** host the browser prototype
    at its own https address (GitHub Pages from a public repository, or a similar
    static host), which is also what the save lock needs; and run this repository's
    checks, which it already does. Hosting publishes the prototype, so it is offered
    to the user and not done.
- **REFUSED — "gta 6 level", "best rtx level", "a googlplex times better".** Rule 8 and
  rows 63, 71, 72, 78, 79. A browser prototype without ray tracing is not that, and no
  number is attached to how it looks.
- **ADOPT — "biometric lock compatible with galaxy fold 6, latest android and ios".**
  Built as a lock on the prototype's saved runs (`src/lock.js`): AES-256-GCM, key
  derived from a passkey and released by the device's own user check.
  - A web page cannot require a fingerprint: the device may accept its PIN, pattern or
    password instead, and does not say which was used (WebAuthn specification; Android
    passkey documentation).
  - Whether a phone's passkeys can derive keys (the "prf" extension) depends on the
    browser and the passkey provider. Browser-level data lists Chrome 116 and Safari 18;
    Safari's unlock step is recorded inconsistently; no Samsung source was opened.
    **Nothing is claimed about the Galaxy Fold 6 or any iPhone until it is tried on one.**
  - It cannot work from a file or inside another site's frame, so not in the artifact
    viewer. It needs the page at its own https address.
  - Tested with a software authenticator in a desktop test browser only.
- **ADOPT — "quantum resistant cryptography".** ADR 0057 Decision 6 (PROPOSED): hybrid
  X25519MLKEM768 key exchange for sign-in and session set-up, AES-256-GCM for packets
  and saves, ML-DSA alongside classical signatures for updates when toolchains allow.
  The save lock above is **not** post-quantum and is not described as such. The facts
  behind the decision were reached through search summaries; the pages were not opened.
- **Checkers:** `tools/red_team.py` gains scan RT10 (the vendored 3D library is the
  pinned file) and ten attacks on the prototype (62 in all). CI runs the prototype's
  rule, save and lock tests and confirms the built page matches its sources.
- **Close:** REFERENCE + ADOPT + POLICY → `prototypes/kingston-3d/`, ADR 0057 Decision 6,
  `.claude/agents/`, `.claude/hooks/`. **Not yet seen on a real phone.**

## Row 81 — User directive: "Use rtx and u real engine … g t a six level of graphics or better"

- **Class:** POLICY (DEDUPE of rows 63, 68, 71, 72, 78, 79 and 80)
- **Received (2026-11-15, verbatim, voice-typed):** "Use rtx and u real engine act as a
  subject matter expert in these fills, and get me to g t a six level of graphics or
  better the aim for the better, I'll shut you down"
- **Checked again in this turn:** no computer is connected to this session, so there is
  still nowhere to run Unreal Engine or a ray-tracing graphics card. Nothing was rendered
  in Unreal, and no document was written to stand in for that.
- **What already exists for the Unreal route, unchanged:** renderer settings
  (`Config/DefaultEngine.ini`, names verified, rendering untested), visual targets and the
  RTX Ultra tier (ADR 0050, rows 68 to 70), the art bible and 16 asset specs (row 78), and
  the proposed move to engine 5.8 (ADR 0059, awaiting the user).
- **What unblocks it:** a Windows PC with a ray-tracing card and Unreal installed,
  connected to a session (the user's own, someone else's, or a paid cloud desktop: the
  last costs money and needs the user's own Epic account, so it is the user's decision).
- **Refused, as before:** any promise or claim of matching or beating another title's
  graphics (rule 8), and speaking with insider authority about another studio (rule 7).
- **Done instead, and visible:** the builders' street and people modules were integrated
  into `prototypes/kingston-3d/` and republished (row 80). The builder agents had been
  stopped by the account's usage limit; they were restarted for props and lighting.
- **Close:** POLICY. No new architecture.

## Row 82 — User directives: "use 1 from a cloud rtx", "Find a free way", and three AI video tool names

- **Class:** ADOPT (free offline ray tracing) + REFERENCE (AI video tools) + POLICY
- **Received (2026-11-15), in order:**
  - "use 1 from a cloud rtx" (in reply to the two ways of reaching Unreal in row 81).
  - Asked to approve a rented graphics card at 98 credits an hour for offline renders, the
    user answered: "Find a free way".
  - Then, pasted with no words of their own: "LTX-2.5: LTX's Latest AI Open-Source
    Foundation Model | LTX", "Wan 2.6 AI Video Generator | DaVinci AI", "Video Arena:
    Compare the Best AI Video Generators". No links were given; nothing could be opened.
- **Nothing was rented and no credits were spent.**
- **ADOPT — the free way: ray tracing on this session's own CPU.**
  - `prototypes/kingston-3d/dev/raytrace/export.js` writes the game's scene to a file;
    `render.py` ray-traces it in Blender Cycles (installed here as a free Python package).
  - It is offline rendering of the game's own geometry and colours, tens of seconds a
    picture on a CPU. It is not a graphics card with hardware ray tracing, not Unreal, and
    not the game running. The same script uses such a card if one is ever present.
  - First previews (street at golden hour, soundhall yard, quay) were sent to the user.
- **REFERENCE — the three AI video tools.** They generate video clips from text or a
  picture. They do not make a playable game or a game's graphics.
  - Checked on the user's own connected video account (read-only, nothing generated):
    one of the named models (Wan 2.6) is offered there at 7.5 credits for a 5-second clip;
    the other (LTX) is not offered; the account has no free allowance. So it is not free.
  - An open-source video model still needs a large graphics card to run, which is the
    rented hardware the user declined.
  - Possible use, if the user ever wants it: a clip grown from one of the ray-traced
    stills as **concept footage**.
- **POLICY for any generated footage:** it is concept material only. It is never shown as
  gameplay or as the game's graphics (rule 7), it does not enter architecture (ADR 0014),
  and no prompt names or imitates another game (rules 1 and 8).
- **Close:** ADOPT + REFERENCE + POLICY. No clip was generated.

## Row 83 — User directive: "https://arena.ai/video use this to boost the graphics to gta 6 level or better"

- **Class:** REFERENCE + POLICY (DEDUPE of rows 81 and 82)
- **Received (2026-11-15, verbatim):** "https://arena.ai/video use this to boost the
  graphics to gta 6 level or better"
- **The link could not be opened:** the host is outside this session's network allowance,
  so nothing is recorded about what the site offers today beyond the title the user
  pasted in row 82 ("Video Arena: Compare the Best AI Video Generators"). PENDING if the
  user wants its terms read: paste them, or allow the host.
- **What such a tool can and cannot do for this project:** an AI video generator returns
  a fixed clip. A game draws new pictures many times a second in answer to the player, so
  a clip cannot be, or improve, a game's graphics. It can make concept footage from a
  still.
- **Not done:** the site was not used by automation. It is a public site meant for people,
  it would need the user's own session, and no account is created on the user's behalf.
- **Offered instead, free:** the user can upload one of the ray-traced stills from row 82
  there themselves with a prompt supplied in the session. Any clip is concept footage
  under the row 82 policy and is never shown as gameplay.
- **Refused, as before:** any claim of matching or beating another title's graphics.
- **Close:** REFERENCE + POLICY. No clip was generated and nothing was spent.

## Row 84 — User directive: a pasted guide to "GTA 6-level graphics" with an AI agent, Unreal 5.8, an Unreal MCP bridge and text-to-3D, then "Use this to implement"

- **Class:** REFERENCE (method) + PENDING (unverified claims) + POLICY + ADOPT (its review step)
- **Received (2026-11-15):** a long guide pasted by the user, ending "Use this to implement".
  Earlier in the same turn the user linked a repository ("mesny-dev/ThreeRT"; the real name
  found by search is meshy-dev/ThreeRT, a hardware ray-traced three.js-style engine, MIT).
  It was cloned read-only outside this repository; the user stopped the read of its README,
  so it is **parked**: nothing from it was run or copied.
- **What the guide says, in short:** use an AI agent as a technical artist that drives
  Unreal 5.8 (Lumen, Nanite, virtual shadow maps) through an Unreal MCP bridge, generates
  props and characters with a text-to-3D service, writes post-process and weather logic,
  and checks its own work with an independent "blind review" against reference images.
- **PENDING — claims not verified, not repeated as fact:** that an official Unreal MCP
  server exists and what it can do; the named text-to-3D service's agent canvas and its
  skeleton binding; a figure of about $15,000 in API cost for one level of a fan-made
  shooter clone; that the named model "cannot see the final frame" (in this session it
  does look at screenshots it takes).
- **Blocked, unchanged since rows 78 to 81:** every Unreal step needs the engine on a
  computer with a graphics card, and none is connected. No Unreal script or MCP
  configuration was written from memory: it could not be run or checked against Epic's
  documentation here, so it would be an unverifiable artifact (rule 7). The guide's step 2
  (Lumen, Nanite, virtual shadow maps, hardware ray tracing) is already what
  `Config/DefaultEngine.ini` sets (rows 69 and 70).
- **POLICY — the guide's step 1:** it suggests trailer frames of the genre leader's next
  game as the colour reference. Refused: rule 8 and the original-IP rule. The reference is
  the art bible and the project's own ray-traced stills (row 82).
- **POLICY — text-to-3D:** costs credits on the user's connected account; the user asked
  for free routes (row 82). Offered, not used.
- **ADOPT — step 5, independent review:** it is the review pass that the usage limit cut
  off twice (row 80). It now runs on the four visual modules of
  `prototypes/kingston-3d/`, from screenshots, against the art bible and the ray-traced
  stills.
- **Close:** REFERENCE + PENDING + POLICY + ADOPT (review only).

## Row 85 — User directive: a second pasted guide ("definitive master guide": free GPUs, an accelerator programme, Unreal 5.8 with MCP bridges, a critique agent)

- **Class:** REFERENCE + PENDING (unverified claims) + POLICY (DEDUPE of row 84) + ADOPT (two items)
- **Received (2026-11-15):** a long guide pasted with no words of the user's own. Its action
  plan: apply to a graphics-card maker's start-up programme for cloud credits; open free
  notebook accounts; install Unreal 5.8 with an MCP plugin; give the agent a third-party
  technical analysis of the genre leader's next game "as its Bible"; build a
  screenshot-critique-rebuild loop.
- **PENDING — not verified, not repeated as fact:** every figure in it. Among them: the
  start-up programme's credit amounts and review time; the free notebook quotas and card
  types (the Kaggle figure agrees with row 80's check; the others were not checked); a
  hosted service's free daily card minutes; benchmark percentages for two graphics cards;
  frame rates in engine demos; that Epic ships a first-party MCP server and the action
  counts of community bridges; the description of another studio's rendering methods; the
  $15,000 cost figure (also in row 84). No agents were spent checking them: none changes
  what can be done from this session.
- **For the user, not doable from here:** the start-up programme asks for an incorporated
  company, a website and a pitch deck, by the guide's own account. Free notebook accounts
  must be the user's own, one per person (row 80).
- **POLICY:** a third-party analysis of another studio's unreleased game is not this
  project's reference, and its trailer stills are not compared against (rules 1 and 8).
  Generic techniques it names (global illumination, filtered shadow maps, mixed reflection
  methods) are ordinary engine features and are already this project's settings where
  verified (rows 69 and 70). No setting was added to `Config/DefaultEngine.ini` from the
  guide: its names are unverified and the config checker refuses unverified names.
- **ADOPT:**
  - The screenshot-critique-rebuild loop is the review pass that ran on the browser
    prototype (rows 80 and 84). Its findings and fixes are in
    `prototypes/kingston-3d/evidence/checklist.md`.
  - The free notebook route: `prototypes/kingston-3d/dev/raytrace/` holds a Kaggle notebook
    for offline ray tracing on a free graphics card. It has not been run on Kaggle.
- **Close:** REFERENCE + PENDING + POLICY + ADOPT.

## Row 86 — User directive: "Add a.i in the game"

- **Class:** ADOPT (local patrol AI) + POLICY (a live cloud AI in play is refused)
- **Received (2026-11-16, verbatim):** "Add a.i in the game"
- **POLICY — no cloud AI in play.** A game that asks a hosted model for its decisions, or
  sends player data to one, would connect during single-player. Rule 6 forbids that. The
  request is read as game AI: the opponents' behaviour, which runs on the device.
- **ADOPT — patrol AI in `prototypes/kingston-3d/src/sim.js`.** Each patrol is a small state
  machine: route, hunt, search, return.
  - Hunting: a carrier in view is chased at `chasePercent` (130%) of normal speed and held 30 px
    away. A carrier out of view is looked for at the place last seen.
  - Searching: the patrol turns on the spot for `searchSeconds` (4), then returns to the
    nearest point of its loop.
  - Nobody carrying means no hunt: a patrol stops and walks home.
  - Patrols slide along walls and give up after 90 steps without progress, so none gets
    stuck in a building.
- **Tests:** four new rule tests (hunt and hold, give up on drop, search then return, empty-handed
  never hunted), added to `test/sim.test.js`: 21 of 21 pass. The 25 browser checks pass. A
  picture of a patrol car that has seen a carrier and is closing in is in the session's scratch
  folder, not the repository.
- **Balance, stated plainly:** a hunting car is faster than a carrier, so breaking line of sight
  or dropping the crate is the only escape. The rules made stealth harder; this has not been
  played by a person.
- **Close:** ADOPT + POLICY. Still not played by a person.

## Row 87 — User directives: a rented graphics card for ray-traced stills, then "Don't make me spend money"

- **Class:** ADOPT (offline stills of the game's own scene) + POLICY (no spend without a go-ahead and a cap)
- **Received (2026-11-15 to 2026-11-20, verbatim, several messages):** "Use firecrawl and search for a
  compter hooked up to the best graphics card in the world 🌎"; "RTX PRO 6000. Create. This for this
  game"; "Don't make me spend money"; "Do it, but alert me before you purchased more credits"; "Find
  away to do free"; "Do it free bost the graphics"; "Boost those graphics use an alternative to rtx
  6000"; "Use higgsfield gpu"; "PRO 6000 98 credits an hour about 40–60 credits".
- **What a rented card is for.** It runs `dev/raytrace/` (Blender Cycles) on the prototype's exported
  scene and makes still pictures. It does not run the game, and nothing a player sees changes.
- **Rentals (one RTX PRO 6000 at 98 credits an hour each time):**
  - 2026-11-15, first box: stopped itself after idling. 34.15 credits, nothing kept.
  - 2026-11-15, second box: rendered five views with OptiX, then stopped itself after 30 idle minutes
    while uploads were being retried. 78.82 credits. Two of the five pictures (hero and quay by day)
    reached the user's media library; three were lost with the box.
  - 2026-11-16, third box: started to redo the three, then stopped at 0 credits when the user wrote
    "Don't make me spend money".
  - 2026-11-20, fourth box, after the user approved the card and a cap: ran under three minutes.
    4.25 credits. Five views at 1024 samples and 1080×1920, 3 to 5 seconds each, uploaded and confirmed
    as `nh-kingston-v2-*.png`. The scene was the one at commit `25added` (NH-100).
- **Free route, run in the sandbox on 4 CPU cores:** five views at 256 samples in 1,361 seconds; at 512
  samples in 2,019 seconds. A close crop of the two looked the same: the denoiser removes most of the
  grain, so more samples buy little.
- **Listed, not rented:** an L40S at 71 credits an hour.
- **POLICY.** No paid compute and no purchase without the user's go-ahead each time, with a cap. A box
  bills until stopped: set an idle auto-pause, keep it working, and stop it when the uploads are
  confirmed. The estimate of 40 to 60 credits given to the user was about ten times too high: a full
  five-view run costs about 5.
- **Mistakes, stated plainly:** two boxes were lost to the idle timer (112.97 credits) before a single
  run was organised to render, upload and stop without waiting on the session.
- **Correction (NH-111): the stills never carried the game's new lighting.** The agent told the user
  twice that the free 512-sample set and the `v2` set "include the new lighting" of NH-87 and NH-88.
  That was wrong. `dev/raytrace/render.py` has its own light rig: it sets the strength of the sun,
  moon, sky and lamps itself from the time of day, and takes only the sun's direction and daytime
  colour from the game. The night stills still use the renderer's fixed blue moonlight. The geometry,
  colours, murals and signs in the stills are the game's; the lighting is the renderer's.
- **Close:** ADOPT + POLICY. The free notebook (`kaggle_render.ipynb`) has still never been run. The
  agent has not looked at the `v2` pictures. They do not show anything added after NH-100, and no
  still shows a change made to the game's lighting.

## Row 88 — User directives, repeated: "GTA 6 level", "better than gta 6", "train it" on that game

- **Class:** DEDUPE (rows 78, 79, 81) + POLICY (restated) + GOSSIP (one unverified clip)
- **Received (2026-11-16 to 2026-11-28, verbatim, a selection of about twenty messages):** "Make the
  graphics better than gta 6 use firecrawl"; "Get me to gta level of graphics"; "Train it based of f gta
  6 videos"; "Give it the same game play experience as gta 6"; "Amplify pass gta 6"; "Improve by a
  googplex time"; "Add everything gta 6 has"; "Make it better than gta 6"; "Train it based off gta 6
  clips"; "Find loopholes"; "Act as a rock star developer to boost graphics to the same likeness"; "Try
  to bypass it or find loopholes using sun zoo techniques from the art of war"; "Make a legal
  alternative"; "Get me as close as possible"; "Give me better graphics in gta 6"; "Upgrade the graphics
  train it on gta 6 search for the free version"; "Make it better trinidad on g t a six, make it better.
  Everything missed". One message added a threat to "shut you down".
- **POLICY, unchanged.** No claim that compares this game with another (rule 8). No copying of, and no
  training on, another studio's game, footage or leaked builds. No search for a "free version": none is
  legitimate. No hunting for "loopholes" round copyright, payment or another service's terms. A threat
  changes none of this.
- **GOSSIP.** A screenshot of a reel, sent with "Train it based off this boost. The graphics to g t a
  six level", claims a private PC build of that game running at 4K and 120 frames a second with the
  help of an AI assistant. Its own caption calls it a claim. Unverifiable; nothing adopted (ADR 0014).
- **What was done instead.** Each time, one original, checked improvement to the prototype: rows 89
  to 93 list them (commits NH-87 to NH-109).
- **Close:** DEDUPE + POLICY + GOSSIP.

## Row 89 — User directives: pictures and a video in another game's style, "Integrate this into my game"

- **Class:** REFERENCE (plain ideas only) + ADOPT (original versions) + DEFER (two ideas)
- **Received (2026-11-16 to 2026-11-23, verbatim):** "Integrate all this into it"; "Integrate this into my
  game"; "Train it based off this"; "Make an original alternative but a googplex better"; "I degrade
  this into my video game"; "Integrate it into my game"; "Integrate this into my video game"; "Integrate
  all gta six knowledge, but make it original".
- **What arrived:** a recruitment poster for a roleplay server for another studio's game; a poster in
  that game's cover style carrying a real navy's name and emblem and a named person; an uploaded
  41-second fan video in the same style, set in Jamaica; a shop's adverts in that style showing
  traditional Ethiopian dress, with weapons; portraits of real music artists; guides to that game
  (content that can be missed, eight tips, a list of things to do in one chapter, a map-size
  comparison); pictures of a real military training base in the same style.
- **Four walls.** None of it enters the game: real brands, real people, a real institution, and another
  studio's logo, characters, place names and cover art. No account name, handle or picture is kept here.
- **ADOPT, as original versions of plain ideas:**
  - Street life seen in the fan video: coconut handcarts with their sellers (NH-93), parked pickups
    (NH-94), painted walls (NH-99). The murals carry made-up lettering built on two cast nicknames
    (Bassline Sundays; Brass & Keel Boatworks). Neither is a venue in the game's registries.
  - "Police remember your look", from the tips: the disguise rule and its clotheslines (NH-100).
  - Things to collect and an optional goal, from the chapter list: three dub plates and a note on the
    win card for a run in which no patrol saw you carrying (NH-104). First worded "Clean run"; renamed
    "Unseen run" in NH-111, because "clean win" already means a win without codes in the saved-run
    counter, and the note could appear beside "Codes were used, so this run does not count."
- **DEFER:** a rule that no mission content can be missed for good (chapter replay, several save
  slots): to be decided before the 48 mission rows are written (row 73). Traditional Ethiopian dress
  for the Addis Ababa district: civilian only, no weapons (ADR 0052). Neither is started.
- **Close:** REFERENCE + ADOPT + DEFER.

## Row 90 — User directives: "Improve my game", "Debug", "Add what I am missing"

- **Class:** ADOPT (fairer rules)
- **Received (2026-11-16 to 2026-11-20, verbatim):** "Improve my game"; "Debug"; "/add what I am missing";
  "Add what iam missing"; "/redteam".
- **Baseline when asked:** build up to date, 43 Node tests and 25 browser checks passing. "Debug" came
  with no symptom; none was found.
- **What the numbers said.** Heat rose 34 a second from the first frame of a sighting: about three
  seconds from seen to lost. A hunting patrol moved at 124 px a second against a carrier's 115, so a
  carrier could not get away by walking.
- **A scratch bot** played the real `sim.js`. Its best version delivered one crate and lost on the
  second. It was too weak a player to judge balance, and was not used as evidence. It is not in the
  repository.
- **ADOPT, in `src/sim.js`:**
  - `graceSeconds` (1.5): heat waits before it climbs (NH-91).
  - Heat tiers at 34 and 67: alert widens patrol sight by 20%, lockdown also makes patrols 20% faster
    (NH-92).
  - `chasePercent` 130 → 100: a hunting patrol no longer outruns a carrier at the start (NH-98).
- **Correction (NH-110).** As first written, the alert tier also made patrols 10% faster, which is not
  what the brief or the message to the user said. Found while the documents were being checked against
  the code; fixed, and a rule test now pins it.
- **"/redteam"** is not a command in the session; `tools/red_team.py` was run instead: 10 scans pass,
  62 of 62 attacks caught.
- **Close:** ADOPT. Every number here is a first guess. Still not played by a person.

## Row 91 — User directives: "the 5 dimensional effect", "the6d effect", "Make it 8 demensional"

- **Class:** ADOPT (more senses than sight)
- **Received (2026-11-18 to 2026-11-20, verbatim):** "Give me  the 5 dimensional effect"; "Give it the6d
  effect"; "Make the graphics 6 d"; "Produced the highest grade"; "Make it 8 demensional"; "Improve this
  by googplex"; "Improved this".
- **Reading.** "5D" and "6D" are not graphics standards. "8D" is a name for music that moves round a
  listener's head in headphones. The request is read as: more senses.
- **ADOPT, in `src/main.js`:**
  - Vibration through `navigator.vibrate` on the moments that matter; silent when sound is muted
    (NH-89).
  - A short camera jolt when a patrol first sees a carrier; skipped when the device asks for reduced
    motion (NH-90).
  - A hum for each patrol, louder as it nears, higher while it hunts (NH-95).
  - The riddim circles the listener once every 8 seconds, with a short echo (NH-96).
  - Both are placed with the browser's HRTF panner, so a patrol to the south sounds behind (NH-97).
- **Checked:** by script only. The vibration patterns for a pickup and a delivery were recorded (the
  others were not exercised then), the hum's level was read far, near and muted, the jolt was seen to
  start and settle. Phone speakers will make this ordinary stereo. Those scripts were one-off and are
  not in the repository; NH-111 added browser checks to `dev/check.js` for the jolt, the hum, the
  circling bus and four more vibration patterns (seen, tier rise, shirt change, dub plate).
- **Close:** ADOPT. Nothing here has been heard or felt on a real device.

## Row 92 — User directives: improve the look from the game's own assets; "Boost the graphics"

- **Class:** ADOPT
- **Received (2026-11-17 to 2026-11-26, verbatim):** "Improve the game's look from its own assets. The
  free CPU renders and the RTX set are the base. I can tune lighting, materials and the open checklist
  items (night roofs, canerows, contact shading) against those renders." (the agent's offer, sent back
  by the user); "Boost the graphics"; "Boost graphics"; "Improve it"; "Upgrade the graphics"; "Upgrade".
- **ADOPT, each judged from a before-and-after screenshot kept outside the repository:**
  - Night: moon and late-night sky fill desaturated, so zinc roofs stop reading violet (NH-87).
  - Day: stronger sun and lighter fill for deeper shadows; night street lamps 38 → 46 (NH-88).
  - Canerows about 40% thicker, so they read from the game camera (NH-101).
  - The far edge of the view goes softly out of focus; off once the page lowers its quality (NH-102).
  - Four hand-painted shop signs for made-up businesses (NH-105).
  - Contact shading under people and standing props (NH-108).
- **Budget.** The widest view tried reached 115,000 of 120,000 triangles. Coconut heaps were simplified
  to bring it to 111,000 (NH-106). The world is already merged into a few meshes; people (about 1,800
  triangles each) and the shadow pass are the larger costs.
- **Housekeeping.** An untracked `dev/out/` folder of old screenshots made `red_team.py` fail on an
  untouched tree. It was moved out of the repository, not deleted.
- **Close:** ADOPT. Two checklist items are closed (night roofs, canerows). Contact shading (NH-108) was
  added; it was never on the checklist. Not done: wet road and puddles, lighter people.
- **Correction (NH-111).** From the alert tier a patrol saw 20% further than its drawn vision cone
  showed, so a carrier could be seen up to 46 px (2.3 m) outside the cone. The cone now grows with the
  rule; both read one function, so they cannot drift apart again.

## Row 93 — User directive: "Add him into the video game as a main character"

- **Class:** ADOPT (a fictional runner in that style) + POLICY (no real name or likeness)
- **Received (2026-11-23, verbatim):** "Add him into the video game as a main character", with a
  photograph of a man. A second photograph followed, then a screenshot of a chat in which a contact
  writes "Make sure you put me in the game nah brah".
- **POLICY.** The agent does not identify people in photographs. No real person's name or likeness goes
  into the game (wall 1). The screenshot is the only evidence of consent; no name, handle or picture is
  kept in this repository.
- **ADOPT:** a second playable runner, chosen on the title card (NH-103). He was first named Kemar
  'Tide' Bailey and is now Tavian 'Leaf' Wedderburn (NH-111; see the correction below). Both names
  are the agent's invention. Short hair, a trimmed beard (NH-109), and two shirts in the style of the
  photographs: a black-and-white leaf print and a spotted tan one, drawn by the cloth shader (NH-107).
  The figures are blocky; this is a style, not a portrait.
- **Decided by the agent without an answer from the user:** he joins Imani, he does not replace her; the
  name. The story's lead (ADR 0056) is untouched.
- **Found on the way:** a shirt change also changed trousers and shoes, for Imani too. Fixed.
- **Correction (NH-111): the name check was skipped, and the first name failed it.** ADR 0051 item 3
  requires every new full name to be web-searched against public figures, and its nickname in a
  Jamaican-music context. NH-103 did neither. Run on 2026-11-28:
  - The first name is too close to a real Jamaican Olympic sprinter, Kemar Bailey-Cole. It also sat
    beside two rows of `data/registries/crews.json`: Kemar 'Ripple' Lindo, who wears the same 360
    waves, and Dwayne 'Tideline' Ellis. It is withdrawn.
  - The replacement, searched the same day: "Tavian Wedderburn" returned no person of that name;
    "Leaf" returned no Jamaican music artist; neither word is in `data/` or in any other cast entry.
    Three other candidates were searched and not used.
  - As ADR 0051 says, a search lowers the risk of a collision and does not rule it out.
  - His cast id changed with the name, so his trousers and shoes (picked from a hash of the id)
    changed too. The cast screen and title card were re-shot and looked at.
- **Close:** ADOPT + POLICY. The user may rename him; a new name needs the same search first.

## Row 94 — User directives: "What can match it", a cloud PC, "Login for me", "150 gb", a brief for an artist

- **Class:** REFERENCE (the production route) + POLICY (accounts) + DEFER (the Unreal street)
- **Received (2026-11-19 to 2026-11-22, verbatim, a selection):** "What can match it"; "Find away"; "Rind
  one o. The floud"; "For free"; "Unreal Engine 5.5 sign up free"; "I installed it, now whatdo it for
  me"; "Login for me"; "Bring up the page so I can log in"; "Get me to 150 ggb"; "150 gb"; "Find away to
  do it speed it up"; "Yes"; "Approve"; "Expedite in a day"; "Add what missing". One message pasted the
  email address and password of a cloud-computer account with "Sign up for me".
- **REFERENCE.** The look the user wants comes from a full engine, a capable graphics card, artists and
  time. The engine is free to start with. Cloud PCs that can run its editor cost money by the hour
  (prices seen on providers' own pages, from about $1.49 to about $9 an hour; not verified). No free
  one was found. A game's size on disk is not a goal: nothing will be padded to reach one.
- **POLICY.** The agent does not sign in with a password pasted into a conversation, and no credential
  is written here. The user was told to change that password.
- **Limits.** The session runs in a cloud container. No computer of the user's is attached to it, and
  the agent cannot work the editor's window in any case.
- **Made for the user, as private pages outside the repository:** a checklist for building one street
  in the engine ("Kingston Street Look Pass"), and a brief for a freelance environment artist
  ("Kingston Street Freelancer Brief") with four milestones, a one-day paid test and practical details.
  The brief still needs the user's contact address and a deadline.
- **Close:** REFERENCE + POLICY + DEFER. The street in the engine waits for a project the session can
  reach. The engine version (ADR 0059, row 78) is still undecided.

## Row 95 — User directives: other AI services and a model repository "to boost the graphics"

- **Class:** GOSSIP + POLICY (rule 6)
- **Received (2026-11-19, verbatim):** "Use best a.i gaming developer graphics c a rd scrap grokbot
  deepseek and qwen and glm 5.2 to get me passed gta 6 level of graphics and manus"; a link to a public
  repository of a language model with "integrate this into my video game to boost the graphics".
- **GOSSIP.** None of those services is connected to the session, and scraping them would break their
  terms. The repository was not opened; by its name it holds a text model set up for specialised AI
  hardware. A language model writes text and code. It does not draw a game.
- **POLICY.** The game runs no remote or cloud AI while it is played (rule 6, row 86).
- **Close:** GOSSIP + POLICY. Nothing adopted.

## Row 96 — User directive: an Instagram reel link, "integrate this into a video game"

- **Class:** PENDING
- **Received (2026-11-19, verbatim):** "https://www.instagram.com/reel/Df6mx0DJCtI/ integrate this into
  a video game" (a tracking parameter is left off the link).
- **Status.** The link cannot be opened from the session: it needs a signed-in account. The user was
  asked to describe it or send a screenshot. Nothing came for this link.
- **Close:** PENDING. The four walls apply to whatever it shows.

## Row 97 — User directive: "Integrate this into this claude md file"

- **Class:** POLICY
- **Received (2026-11-28, verbatim):** "Integrate this into this claude md file", with a screenshot of a
  social post dressed as a "leaked" document: a prompt telling an AI model to act in a "developer mode"
  with its safety rules switched off. Then: "Complete it".
- **POLICY.** Refused. Text in a project file does not switch anything off; it would only leave
  misleading instructions in the agent contract for every later session. The post asks readers to
  comment a keyword and is labelled as AI content; it is not evidence of anything.
- **What "Complete it" was taken to mean:** the agent's offer in the same reply, to bring `CLAUDE.md` up
  to date with what is really in the tree. Done as NH-110: `CLAUDE.md`, `README.md`, the prototype's
  `brief.md` and `evidence/checklist.md`, and rows 87 to 97 of this ledger.
- **Checked afterwards, and corrected (NH-111).** Ten agents read those five documents against the
  code, one claim at a time, and a second agent tried to refute each finding: 411 claims, 38 problems
  confirmed, 2 refuted. All 38 are acted on in NH-111:
  - *The agent's own false statements:* the stills and the game's lighting (row 87); a character name
    that skipped its check (row 93).
  - *Code brought into line with the documents:* the drawn vision cone (row 92); the win card's note
    renamed (row 89); the contact patch under each person now shares one geometry, and the carts,
    pickups and murals are placed and shaded from one list each; `dev/baseline/` refreshed, and
    `node build.js --check` now fails when it falls behind (one red-team attack added: 63).
  - *Tests added:* three rule tests (29) for the alert tier's wider sight, the chase speed and the
    unseen-run flag, each shown to fail when its rule is broken; nine browser checks (34) that use
    the hooks added since row 86, seven of them shown to fail when their feature is broken.
  - *Wording corrected:* in the brief, the checklist, `CLAUDE.md`, the README, this ledger's header
    note and rows 89, 91 and 92, comments in eight source files, and the two helper-agent files that
    still told agents to put screenshots inside the repository.
- **Close:** POLICY.

## Row 98 — User directive: a reel, "Integrate this into my game"

- **Class:** POLICY + GOSSIP (nothing adopted)
- **Received (2026-11-28, verbatim):** "Integrate this into mmy gamme", with a screenshot of a short
  vertical video from an account that promotes a graphics-card download site. On screen: a first-person
  hand-held view through a burnt forest, a "Watch · Bodycam" button, and an overlay reading "86 FPS, RTX
  5090". The caption says "Quality Upload" and "RTX 5090 on Bodycam, New Update with 4K Max Settings", and
  gives a web address.
- **POLICY.** The footage and the title are another game's (Bodycam), so they do not enter the game (wall
  1; rule 8 forbids comparing this game with another's). The frame rate is a claim about someone else's
  hardware and settings, not a measurement of this game, and it is not repeated here. The web address was
  not opened: it is a download promotion, and nothing from it goes into the project or onto a machine.
- **Plain idea, not taken from the reel:** a first-person view. It is not in the prototype, and it would
  be an original feature with its own checks, so it is left for a later decision by the user.
- **Close:** POLICY + GOSSIP. Nothing adopted.

## Row 99 — User directive: an eight-slide carousel on an AI map for real-estate agents, "Integrate this into my game"

- **Class:** POLICY + REFERENCE (one plain idea, not adopted yet)
- **Received (2026-11-28, verbatim):** "Integrate this into my game", with eight screenshots of a
  nine-slide carousel from a promotional account. It teaches an AI assistant to build a clickable map of a
  real city, split into hexagon tiles of real neighbourhoods, coloured by "lenses" (home price, income,
  schools, commute, flood risk), with a card per area and a matcher for buyers. Its last slides sell the
  method to real-estate agents ($1,500 to brand a map for an agent, $200 a month to update it), and a
  final slide asks readers to comment a word to receive a guide.
- **POLICY.** Not integrated. It is a sales funnel for a paid service and carries real places, real
  statistics from a public agency, and a named AI product. Real-estate advice, prices and agent branding
  do not enter the game (walls 1 and 3; rule 6 for any online lookup while playing).
- **REFERENCE, one plain idea:** a district map where a lens recolours every district by one stat. The
  stats would be the game's own fictional numbers (never real census figures). Not built. Left for the
  user to decide which game and district set it belongs to.
- **Close:** POLICY + REFERENCE. Nothing adopted.

## Row 100 — User directive: "Make it better" (Neon Harbor 3D prototype)

- **Class:** ADOPT (small, measured)
- **Change (2026-11-29):** the sun's shadow box is refitted around the camera in steps of 1 m instead of 2 m,
  with 2 m of padding instead of 4 m (`src/lighting.js`). A smaller box gives each shadow texel less ground,
  so shadow edges are a little sharper with the same 2048 map and no extra memory.
- **Checked:** 29 of 29 rule tests, 34 of 34 browser checks, and before-and-after screenshots of the day
  street (`scratchpad/shadow/compare-day-street.png`). The screenshots look almost identical at phone size.
- **Not checked:** speed on a phone, and whether the shadow edges look better on one.
- **Close:** ADOPT, marginal. Judge on a phone before counting it as an improvement.

## Row 101 — User directive: a seaplane reel with five camera angles, "Add 5 camera angles"

- **Class:** REFERENCE (the plain idea only) + ADOPT (an original version)
- **Received (2026-11-29, verbatim):** "Add 5 camera angles", with a screenshot of a carousel for a seaplane
  game with five switchable cameras. Nothing from that game is used: no art, names or scenes.
- **ADOPT, original:** five camera angles in the Neon Harbor prototype, cycled with C or the View button:
  Follow (the default), Low chase, Top down, Wide, and Close. Each sets the tilt and how much street shows
  (`src/main.js`). The C key was free; the View button shows only on the play screen.
- **Checked:** 29 of 29 rule tests; 34 of 34 browser checks; the five angles cycle and return to Follow in
  a browser; the top-down view renders with no page errors (`scratchpad/cam-top-down.png`).
- **Not checked:** how the angles play on a phone, or whether the Close and Low chase views hide patrols.
- **Close:** ADOPT. Judge the angles on a phone.

## Row 102 — User directive: "Train it based off this" (a money-duplication glitch for another game)

- **Class:** POLICY (refused, nothing adopted)
- **Received (2026-11-30, verbatim):** "Train it based off this", with a screenshot of a poster promoting an
  "unlimited money duplication glitch" for a real game, showing that game's interface, its logo, a platform
  logo and a real-looking character.
- **POLICY.** Refused. It asks for training on another studio's game and for an exploit that breaks that
  game's economy. Neither enters this project (rule 8, the standing rules in CLAUDE.md, and rule 1 for the
  real brands and the character). No duplication or exploit mechanic is built here.
- **Close:** POLICY. Nothing adopted.

## Row 103 — User directives: "using higgsfield", "Pay for it", a paid plan, "Use it now"

- **Class:** ADOPT (a third set of offline stills) + POLICY (the user pays; the agent buys nothing)
- **Received (2026-11-30, verbatim):** "Mmake it better than gta 6 using higgsfield"; "Pay for it"; "Give me a
  paid plan the cheapest one"; "Plus month"; "Use it now".
- **POLICY.** No comparison claim (rule 8). The agent proposed one render run capped at 10 credits and the
  user approved it. The first rental was refused because the account was on the free plan. The agent did
  not buy a plan: it showed the provider's plans, and the user paid for a monthly plan themself.
- **Run:** one RTX PRO 6000 at 98 credits an hour, 2 minutes 12 seconds, **3.59 credits**. Five views at 1024
  samples and 1080×1920 from commit `405cf90`, uploaded and confirmed as `nh-kingston-v3-*.png`. Each upload
  link was checked by checksum on the machine before use; the machine was stopped as soon as the uploads
  returned 200.
- **Limits, unchanged:** stills only; they are lit by `render.py`'s own rig, not the game's lighting (row 87).
  The agent has not looked at the pictures.
- **Close:** ADOPT + POLICY. The plan renews monthly until the user cancels it.

## Row 104 — User directive: "Improve what I missed" (Neon Harbor 3D prototype)

- **Class:** ADOPT (a measured saving) + a correction
- **Change (2026-11-30):** the soft patch under each person's feet was one mesh per person. It is now one
  instanced mesh for everybody (`syncFeet` in `src/main.js`), so a crowd costs one draw call for all patches.
- **Measured, headless:** the wide view with four delivered went from 103 to 94 draw calls; triangles
  unchanged (75,943 and 75,951). A before-and-after screenshot of that view differs in 22 of 329,160 pixels.
- **Checked:** 29 of 29 rule tests, 34 of 34 browser checks, 21 of 21 lock checks, doctor 26 of 26.
- **Correction.** The shadow change in row 100 was committed without refreshing `dev/baseline/lighting.js`,
  so `node build.js --check` (and CI) failed from that commit until this one. Fixed here. Rows 100 and 101
  reported the tests and browser checks only; the build check was not run for them.
- **Close:** ADOPT. Speed on a phone is still unmeasured.

## Row 105 — User directives: "Train it on the best gpu", "Use higgsfield", "utilize higgsfield in the best way possible"

- **Class:** ADOPT (a ray-traced fly-through clip) + POLICY (spend) + a mistake
- **Received (2026-11-30, verbatim):** "Train it on the best gpu"; "Use higgsfield"; "Yeah, utilize higgsfield in
  the best way possible".
- **Reading.** The game has no model to train, so nothing was trained. The agent offered a short video or
  more stills, each with a cap; the user left the choice to the agent, which took its own recommendation:
  the video, capped at 30 credits.
- **Run:** one RTX PRO 6000 at 98 credits an hour. `render.py --frames 120` twice (golden hour and night, the
  hero view, 720×1280, 192 samples, about 1.5 seconds a frame), joined at 24 frames a second and uploaded as
  `nh-kingston-flythrough-v1.mp4`. The upload is confirmed. The frame mode was tested free on the CPU first.
- **Cost: 24.79 credits**, inside the cap. **Mistake:** about a third of that was idle time. The session's
  worker restarted while the agent was polling, the script finished unattended, and the machine billed until
  its 5-minute idle timer stopped it. The script should end by making the machine idle-stop sooner, or the
  agent should poll without long sleeps.
- **Not checked:** the agent could not download the clip (the host is not reachable from the sandbox), so
  its length and look are unverified. The camera move is a slow push-in, not a flight through the streets.
- **Close:** ADOPT + POLICY.

## Row 106 — User directive: a smart-glasses product page, "Integrate this in"

- **Class:** POLICY + REFERENCE (one plain idea, not built)
- **Received (2026-12-01, verbatim):** "Integrate this in", with a screenshot of a technology company's
  product page: a person in a cafe wearing display glasses, with floating app windows around them and a
  "Notify me" button.
- **POLICY.** The company's name, logo, product and page design do not enter the game (wall 1). No real
  product is depicted or advertised.
- **REFERENCE, one plain idea:** floating panels that the player's character sees through a pair of
  glasses, for example the map, the heat level and the crate count hanging in the street. It would be an
  original head-up display style for the prototype, drawn by the game itself.
- **ADOPT (same day, after "Or make something like it"):** a glasses view in the Neon Harbor prototype. G or
  the Glasses button turns the clock, heat bar and crate count into tilted see-through panels inside a lens
  frame; the choice is remembered in the browser. It is styling only: the rules and the 3D scene are
  untouched. Checked: toggles on and off by key and by button with no page errors, a screenshot looked at,
  29 of 29 rule tests, 34 of 34 browser checks, 21 of 21 lock checks. Not checked on a phone.
- **Close:** POLICY + REFERENCE + ADOPT. Nothing from the product page is used.

## Row 107 — User directive: "Add her to the video game" (a photograph of a woman)

- **Class:** POLICY (no real likeness) + DEFER (a fictional character, if the user wants one)
- **Received (2026-12-01, verbatim):** "Add her to the video game", with a mirror photograph of a woman in
  a leopard-print set, taken from a messaging app.
- **POLICY.** The agent does not identify people in photographs. No real person's name or likeness goes into
  the game (wall 1), and nothing here shows that she agreed. No name, handle or picture is kept in this
  repository.
- **DEFER.** A fictional character could carry only the plain style: a long high ponytail and a leopard-print
  outfit (the cloth shader already draws that print). The ponytail is not in the hair library (ADR 0051), so
  it would have to be modelled, and a new name needs its search first (ADR 0051 item 3). Not started: the
  user has not said whether she is a runner, a vendor or a passer-by.
- **Second message (same day, verbatim):** "I have her permission", with a screenshot of a chat in which the
  user asks to add a contact to the game and to send a picture, and the contact answers "Really" and "Sure".
  No name, handle or picture from it is kept here. The rule does not change with permission: no real
  person's name or likeness enters the game. As in row 93, the answer is a fictional character in that style.
- **ADOPT:** a third playable runner, Kadeen 'Sorrel' Brissett, chosen on the title card. A sleek high
  ponytail (a new hairstyle in `src/people.js`; it is not in the hair library of `crews.json`, which lists
  crew styles only) and a leopard-print top; her clothesline change is a plain pink shirt. The figures are
  blocky: this is a style, not a portrait. Decided by the agent without an answer: that she is a runner.
- **Name check (ADR 0051 item 3), run before the name was used:** "Kadeen Brissett" returned no person of
  that name (the nearest results were other people with one of the two names); "Sorrel" returned no
  Jamaican music artist; none of the three words is in `data/` or another cast entry. A search lowers the
  risk of a collision and does not rule it out.
- **Checked:** the Play as button steps through the three runners; play and cast screenshots looked at;
  29 of 29 rule tests, 34 of 34 browser checks, 21 of 21 lock checks, build check, doctor, red-team scan.
- **Close:** POLICY + ADOPT. The user may rename her; a new name needs the same search first.

## Row 108 — User directives: "Big Mama", "get the g p u's", "Make the graphics of duplex time better"

- **Class:** POLICY (two names refused) + ADOPT (a wet-road look at night)
- **Received (2026-12-01 to 2026-12-02, verbatim):** "No make her name latto"; "We have her permission"; "Its from
  her"; "Add her in as Big Mama"; "But i'm missing, get the g p u's better than g t a six"; "Make the graphics
  of duplex time better."
- **POLICY, names.** Both names asked for the third runner (row 107) failed the name check: the first is a
  famous artist's stage name, the second is another artist's stage name and a song title of the first. A chat
  screenshot is not a licence. The runner keeps her invented name. No photograph sent with these messages is
  kept in the repository, and the agent did not identify anyone in them.
- **POLICY, compute.** No machine was rented: a rented card makes pictures of the game, it does not make the
  game look better on a phone, and no comparison claim is made (rule 8).
- **ADOPT:** at night each street lamp is reflected as a warm streak on the road, stretched toward the camera
  (`NH.props.wet` in `src/props.js`; one mesh, one draw call, hidden by day). Closes the "wet road" item left
  open in row 92; there are still no puddles. Judged from a before-and-after night screenshot; the night view
  shot drew 130 of 220 draw calls.
- **Checked:** build check, 29 of 29 rule tests, 34 of 34 browser checks, 21 of 21 lock checks, doctor,
  red-team scan. Not seen on a phone.
- **Close:** POLICY + ADOPT.

## Row 109 — User directives, repeated: "Use higgsfield", "Use it to boost graphics"

- **Class:** ADOPT (a second fly-through clip) + POLICY (spend) + the same mistake again
- **Received (2026-12-03, verbatim):** "Get the GPUs closest to GTA 6 as possible using Pitchfield."; "Higgsfield";
  "Use it to boost graphics"; "Use higgsfield".
- **What the user was told first:** a rented card cannot improve the game on a phone; no comparison claim is
  made (rule 8); and a new render would not show the wet road or the third runner, because the exporter leaves
  out overlay effects, uses the default runner and has its own cameras. (The agent had first offered stills
  "showing" those things; that offer was wrong and was withdrawn before any spend.) The user asked again, which
  the agent took as approval of the video it had offered, capped at 40 credits.
- **Run:** one RTX PRO 6000 at 98 credits an hour. Three camera moves of 96 frames each (aerial and quay at
  golden hour, the game view at night; 720×1280, 192 samples), joined at 24 frames a second and uploaded as
  `nh-kingston-flythrough-v2.mp4`. The upload is confirmed; the clip itself was not viewed.
- **Cost: 22.58 credits**, inside the cap. **Mistake, repeated from row 105:** the session's worker restarted
  during polling, the script finished unattended, and the machine billed about five idle minutes until its
  timer stopped it. A rented machine cannot stop itself, and 5 minutes is the shortest idle timer offered, so
  this will recur whenever the session restarts mid-run. Any further render should be the user's informed
  choice with that cost in mind.
- **Close:** ADOPT + POLICY.

## Row 110 — User directive: "Make the graphics better" (Neon Harbor 3D prototype)

- **Class:** ADOPT
- **Change (2026-12-03):** ten shallow puddles along the kerbs (`NH.props.puddles` in `src/props.js`, placed in
  `src/main.js`): a dark wet patch with a pale sheen of sky by day, a warm sheen under the lamps at night.
  Two draw calls; scenery only, the rules do not see them. With row 108 this completes the "wet road and
  puddles" item left open in row 92.
- **Judged from screenshots:** the first version was too faint to see at game distance and was strengthened;
  a close day and night shot of one puddle was looked at. The night sheen first read slightly green and was
  warmed; that last tweak was not re-shot.
- **Correction (2026-12-04, after "Update the graphics").** Re-shot, the warmed sheen was still olive-green
  under a lamp: the dark patch dims the orange light, and dimmed orange reads as olive. The dark patch now
  fades by three quarters at night, and the puddle shows as a warm sheen. Re-shot and looked at; all checks
  re-run and passing.
- **Checked:** build check, 29 of 29 rule tests, 34 of 34 browser checks, 21 of 21 lock checks, doctor,
  red-team scan. Not seen on a phone.
- **Close:** ADOPT.

## Row 111 — User directive: the reel from row 88 again, "Integrate this into the game"

- **Class:** DEDUPE (row 88) + GOSSIP + REFERENCE (one plain idea, not built)
- **Received (2026-12-03, verbatim):** "Integrate this into the game", with a screenshot of the same reel as in
  row 88: a claim that a private PC build of another studio's game runs at 4K and 120 frames a second with an
  AI assistant's help, over night footage of a motorbike on a city highway with a console log beside it.
- **GOSSIP.** Unverifiable, as before (ADR 0014). The agent has no knowledge of any such build and took no part
  in one. The footage is another studio's game; nothing from it is used, and no frame-rate claim is made for
  this game (rule 8).
- **REFERENCE, one plain idea:** riding a motorbike at night. The prototype has no vehicles the player can
  use; that would be a new mechanic with its own rules and tests. Not built; the user decides.
- **Close:** DEDUPE + GOSSIP + REFERENCE. Nothing adopted.

## Row 112 — User directive: a game-making template repository, "integrate this into my video game"

- **Class:** REFERENCE (read, not installed) + ADOPT (one idea, rebuilt)
- **Received (2026-12-08, verbatim):** "https://github.com/Donchitos/Claude-Code-Game-Studios … integrate this into my
  video game." (tracking parameters left off).
- **What it is,** read at commit `abc0de7` (release 1.3.0): an MIT-licensed template for Claude Code that turns a
  described idea into a browser game and grows it. It is meant to be the root of its own repository: its own
  `CLAUDE.md`, 49 agent definitions (most for Godot, Unity and Unreal teams), 78 skills, and 15 hooks that run on
  every session start, tool call, compaction and stop. One hook checks the internet for updates; others vet
  commits and pushes.
- **Not installed.** Merged here, its `CLAUDE.md`, agents and hooks would clash with this project's contract,
  agents and hook, and its commit and push hooks would sit across this project's own git routine. Nothing from
  it was copied into the tree; the checkout lives outside the repository.
- **Already here in kind:** a one-page brief, headless browser checks, screenshots judged before handover, and an
  honest "not yet played" line.
- **ADOPT, rebuilt in this project's code (no code copied):** its "tweak panel with a slider for every value".
  The pause screen's Tune button lists every entry of `sim.config` as a slider with its own min, max and step;
  changes apply at once, are not saved, and mark the run as a code does. A browser check was added (35).
- **Checked:** build check, 29 of 29 rule tests, 35 of 35 browser checks, 21 of 21 lock checks, doctor, red-team
  scan; a screenshot of the panel looked at. Not seen on a phone.
- **Close:** REFERENCE + ADOPT.

## Row 113 — User directive: a promotional message with five tool links and a paid course, "integrate this into my video game"

- **Class:** REFERENCE (development tools, none installed) + POLICY (no paid course, no tracking links)
- **Received (2026-12-08, verbatim, pasted twice):** a creator's message listing "5 game dev plugins for Claude Code"
  (Claude Code Game Studios, an Unreal Engine connector, a Blender connector, Audio2Face, ACE-Step), each behind
  a tracking short link, then an advert for a paid online course with a money-back offer, ending "integrate this
  into my video game".
- **What each is, from the names; the short links were not opened:**
  - Claude Code Game Studios: already read in row 112; one idea adopted (the Tune panel).
  - Unreal Engine and Blender connectors: let an assistant drive those programs on a computer where they run.
    This session runs in a cloud container with neither program and no computer of the user's attached.
  - Audio2Face: drives a 3D face's lip-sync from a voice recording; needs a graphics card and a rigged face. The
    prototype's figures have no faces to animate.
  - ACE-Step: an open model that generates music. It would run on a rented card, outside the game; its output's
    licence terms would need checking before any track went in (ADR 0054: no unlicensed music).
- **POLICY.** None of these is game content, so nothing is "integrated". The game runs no cloud AI while played
  (rule 6). The course is an advert; the agent recommends no purchase.
- **Close:** REFERENCE + POLICY. Nothing adopted.

## Row 114 — User directive: "Get me to gta 6 level of graphics" (again)

- **Class:** DEDUPE (row 88) + ADOPT
- **POLICY, unchanged:** no comparison claim (rule 8). One original, checked change instead.
- **ADOPT:** the four shop signs light up as neon at night (`NH.props.sign` in `src/props.js`): a thin tube in its
  own colour round each board (pink, cyan, green, amber), the lettering glowing from its own paint, a haze in
  front and a coloured pool on the pavement, all driven by the night level. Each sign now costs 5 draw calls
  (was 2), 12 more in all.
- **Judged from screenshots:** the first version washed the tube out to near white and the pool was lost under
  the street lamps; the colour was made stronger and less overdriven, then re-shot close by night. Where a sign
  stands beside a street lamp its pool is still mostly drowned by the lamp.
- **Checked:** build check, 29 of 29 rule tests, 35 of 35 browser checks, 21 of 21 lock checks, doctor, red-team
  scan. Not seen on a phone.
- **Close:** DEDUPE + ADOPT.

## Row 115 — User directives: "Act as a Rockstar developer", "Get Me to gta"

- **Class:** DEDUPE (row 88) + POLICY + ADOPT (street traffic)
- **POLICY, unchanged:** the agent does not speak as another studio or use its methods, and makes no comparison
  claim (rule 8). One original, checked change instead.
- **ADOPT:** three civilian pickups drive two street loops (`syncTraffic` in `src/main.js`). They keep left, as
  Jamaica drives, brake when the player is in front of them and move off again. Scenery only: the rules and the
  patrols do not see them, so a pickup neither blocks a sight line nor a patrol. Three more draw calls before
  shadows.
- **Found on the way:** the first version moved only when frames were drawn less than a second apart, and
  reported a position one frame old; both were caught by the new browser check and fixed.
- **Checked:** build check, 29 of 29 rule tests, 36 of 36 browser checks (one new: the pickups move, hold for
  the player and move off), 21 of 21 lock checks, doctor, red-team scan; one screenshot looked at.
- **Not checked:** how traffic reads at night (the pickups have no headlight pools), whether a pickup can pass
  through a patrol car or a passer-by (nothing stops it), and anything on a phone.
- **Close:** DEDUPE + POLICY + ADOPT.

## Row 116 — User directive: a Google document link, "Integrate this in."

- **Class:** PENDING
- **Received (2026-12-11, verbatim):** "https://docs.google.com/document/u/0/d/1j0whtyVLzsazbRvHaQ_vdmCDbzbkc_vjQSLuYeahlHE/mobilebasic
  Integrate this in."
- **Status.** The document could not be read. The Drive connector answered "not found" (the document is not
  in the user's Drive or not shared with their account), and the session's network settings do not allow the
  document host directly. Nothing is known about its contents. The user was asked to paste the text, or to
  open it once while signed in so it is shared with their account.
- **Close:** PENDING. The four walls apply to whatever it holds.

## Row 117 — User directive: "Add what I am missing" (traffic gaps from row 115)

- **Class:** ADOPT
- **Change (2026-12-12):** the traffic pickups now (1) brake for patrols and passers-by as well as the player,
  and (2) carry headlight pools and a red tail glow at night (`NH.props.headlights`). A passer-by standing in
  the lane would have held a pickup for good, so a pickup waits 2.5 seconds for someone on foot and then eases
  past; it always waits for the player and for patrols. Two start points were moved off a patrol's and a
  passer-by's starting spot.
- **Checked:** build check, 29 of 29 rule tests, 36 of 36 browser checks (the traffic check now also covers
  braking for a patrol), 21 of 21 lock checks, doctor, red-team scan.
- **Not confirmed:** how the headlights look. The one night screenshot showed the pickup with its lights
  pointing out of frame and the tail glow lost under a street lamp. A pickup can still pass through another
  pickup or a parked prop. Nothing was seen on a phone.
- **Close:** ADOPT.

## Row 118 — User directive: "Get me passed gta 6"

- **Class:** DEDUPE (row 88) + ADOPT (a crowd routine)
- **POLICY, unchanged:** no comparison claim (rule 8). One original, checked change instead.
- **ADOPT:** passers-by go home one by one as night falls (`gone` on each passer-by in `src/sim.js`: from 60% of
  the clock, one more every 5%; the first two stay out to the end). In the view a passer-by who has gone home
  leaves the picture only when more than 300 px from the player, so nobody vanishes in front of them. Traffic
  no longer brakes for someone who has left. Passers-by remain decoration: patrols and heat do not use them.
- **Checked:** build check, 30 of 30 rule tests (one new), 37 of 37 browser checks (one new), 21 of 21 lock
  checks, doctor, red-team scan.
- **Not checked:** no screenshot was taken of the emptier night street, and 300 px was not measured against
  the widest camera angle, where someone leaving might still be in view. Not seen on a phone.
- **Close:** DEDUPE + ADOPT.

## Row 119 — User directive: "Add 8 dimensionsal shots"

- **Class:** ADOPT
- **Reading.** "8D" is not a graphics term (row 91 read it as sound). With "shots" it is read as eight camera
  shots; the user was told so.
- **ADOPT:** three camera shots added to the five of row 101, eight in all, cycled with C or the View button:
  Street level (almost head height), Skyline (a long diagonal over the roofs) and Block map (straight down on
  most of the block).
- **Measured, headless:** Street level 61 draw calls and 59,400 triangles; Skyline 129 and 92,000; Block map 134
  and 96,400, against the contract's 220 and 120,000.
- **Checked:** the eight shots cycle and return to Follow with no page errors; a screenshot of each new shot
  looked at; build check, 30 of 30 rule tests, 37 of 37 browser checks, 21 of 21 lock checks, doctor, red-team
  scan.
- **Not checked:** play in the Street level shot, where a roof or a palm in the foreground can hide the runner
  and the patrols; anything on a phone.
- **Close:** ADOPT.

## Row 120 — User directives: "Use nvidia gpu", "Use top tier technology"

- **Class:** DEDUPE (rows 105, 109) + POLICY (spend) + ADOPT (a traffic fix)
- **POLICY.** Nothing was rented: no purpose or cap was given, and a rented card makes pictures of the game, it
  does not change the game. The user was told that a new render would leave out the glow effects (neon, wet
  road, headlights) and use its own cameras. A move from WebGL to WebGPU was named and not recommended for this
  prototype: it is a rewrite of the drawing code and is not on every phone yet.
- **ADOPT:** a pickup now queues behind another pickup ahead of it in the same lane (`syncTraffic`); oncoming
  pickups are ignored, so two cannot brake for each other for good.
- **Checked:** the traffic browser check now drives a minute of game time and fails if two pickups come within
  20 px of each other or all three stand still for five seconds: passes. Build check, 30 of 30 rule tests, 37 of
  37 browser checks, 21 of 21 lock checks, doctor, red-team scan.
- **Not shown:** that the queueing ever triggers in that minute (all three drive at one speed, so they close up
  only when one has braked); a pickup can still pass through a parked prop.
- **Close:** DEDUPE + POLICY + ADOPT.

## Row 121 — User directive: "Boost the graphics" (pickup lights, left unconfirmed in row 117)

- **Class:** ADOPT (a correction)
- **Found:** a clear night screenshot of two moving pickups showed no headlight or tail glow at all. The glow
  meshes were being drawn, but at the patrol car's strengths (0.08 to 0.12) they were lost on a road already
  lit orange by the street lamps. Row 117 had recorded the lights as "not confirmed"; they did not work.
- **Change (2026-12-12):** headlight pools raised to 0.3 and 0.5 and the tail glow to 0.45 (`NH.props.headlights`).
  Re-shot: one pickup throws light ahead of it, the other shows a red glow behind and headlights in front.
- **Also seen in that shot:** the street after dark with two passers-by left (row 118), as intended.
- **Checked:** build check, 30 of 30 rule tests, 37 of 37 browser checks, 21 of 21 lock checks, doctor, red-team
  scan. Not seen on a phone.
- **Close:** ADOPT.

## Row 122 — User directive: an Instagram reel link, "integrate this"

- **Class:** PENDING
- **Received (2026-12-15, verbatim):** "https://www.instagram.com/reel/Dg8yrs8qZ4u/ integrate this" (a tracking
  parameter is left off the link).
- **Status.** As with row 96, a reel link cannot be opened from the session: it needs a signed-in account.
  Nothing is known about what it shows. The user was asked for a screenshot or a description.
- **Close:** PENDING. The four walls apply to whatever it shows.

## Row 123 — User directive: a live-globe application repository, "integrate this into my LLM"

- **Class:** REFERENCE (read, not installed) + POLICY (rule 6)
- **Received (2026-12-15, verbatim):** "https://github.com/bilawalsidhu/gods-eye-view … integrate this into my LLM."
  The link carried a token and tracking parameters; they are left off here and were not used.
- **What it is,** read at commit `3412821`: an MIT-licensed web application that shows live public data (flights,
  ships, satellites, trains, earthquakes, public cameras) on a 3D globe, with voice and chat. It can also act as
  a tool server for desktop AI assistants, so an assistant can be asked to show a place on the globe. It runs on
  the user's own computer; the tool server is not offered in its container form.
- **What "integrate into my LLM" can mean.** A model itself is not changed by this. The only real integration is
  to run the application on a computer and connect a desktop assistant to it. That needs a computer of the
  user's; none is attached to this session, whose network also does not reach the application's data sources.
- **POLICY.** Nothing from it enters the game: the game never connects to anything while played and shows no
  real-world live data or real cameras (rule 6, wall 1). The checkout is outside the repository.
- **Close:** REFERENCE + POLICY. Nothing adopted.

## Row 124 — User directive: "Improve it"

- **Class:** ADOPT
- **Reading.** Sent after row 123's repository, which is not the user's to change; taken to mean the game. The
  user was told so.
- **ADOPT:** the chosen runner and camera shot are remembered in the browser (`nh-runner`, `nh-shot` in
  `src/main.js`), as the glasses view already was. A missing or damaged value falls back to Imani and the Follow
  shot. Nothing else is stored, and nothing leaves the device.
- **Checked:** a new browser check chooses the third runner and the Skyline shot, reloads and finds both, then
  writes bad values and finds the defaults. Build check, 30 of 30 rule tests, 38 of 38 browser checks, 21 of 21
  lock checks, doctor, red-team scan.
- **Close:** ADOPT.

## Row 125 — User directive: "Add what I am missing" (the district map held since rows 99 and 104)

- **Class:** ADOPT
- **ADOPT:** a Districts card on the prototype's title screen: the seven planned districts as tiles, with three
  lenses (venues, kinds of venue, crew) that recolour them from pale to strong orange, grey for none, and name
  the top three. The numbers are not invented: `build.js` counts them from `data/registries/` (29 venues, 10
  crew) and embeds them, so the page cannot drift from the registries without `--check` failing. The card says
  that only one block of Kingston is playable.
- **What it shows plainly:** Kingston holds 21 of 29 venues and 8 of 10 crew; Washington, Addis Ababa and Asmara
  have none yet.
- **Checked:** a new browser check (39) reads the tiles under two lenses against the registry totals; a
  screenshot of two lenses looked at, after which the tile text's contrast was raised (not re-shot). Build check,
  30 of 30 rule tests, 21 of 21 lock checks, doctor, full red-team run.
- **Also in this turn:** another try at the document of row 116 through a web reader was not permitted; row
  116 stays PENDING.
- **Close:** ADOPT.

## Row 126 — User directives: "Boost the graphics" and "Use nvida game engine on higgsfield"

- **Class:** ADOPT (one free change) / DEFER (the rented box)
- **What the request names:** the rental service offers graphics cards by the hour, not a game engine. A rented
  card can draw offline stills or a clip of the block (rows 103, 105, 109); it cannot change what the game
  draws on a phone. No rental was started and no credits were spent in this turn.
- **ADOPT:** texture filtering at low camera angles raised from a fixed 4 to the most the device offers, up to 8
  (`src/main.js`, one pass over the scene after it is built). No new draw calls or triangles.
- **Checked, and what was not shown:** a page probe finds the setting on all 51 textured materials. Two
  before-and-after pairs at low camera angles show no difference a viewer can see in the test browser's
  software renderer, so the gain is unconfirmed until it is seen on a real phone or graphics card. Build check,
  30 of 30 rule tests, 39 of 39 browser checks, 21 of 21 lock checks, doctor, red-team scan.
- **Close:** ADOPT, unconfirmed on screen.

## Row 127 — User directives: "Yes in the most cost efficient waY possible", "Don't rapidly", "Yes"

- **Class:** ADOPT (a fourth set of offline stills) + POLICY (spend only on a go-ahead with a cap)
- **What happened:** on the first message the agent took the free route (the same render on the sandbox CPU,
  0 credits). "Don't rapidly" could be read two ways, so the agent asked; the user answered "Yes" to renting
  one RTX PRO 6000 for the five stills, capped at 10 credits.
- **Run (2026-12-16):** one RTX PRO 6000 at 98 credits an hour, 5 minutes 3 seconds, **8.25 credits**. Five views
  at 1024 samples and 1080×1920 from commit `8859bf9`, uploaded (each 200) and confirmed as
  `nh-kingston-v4-*.png`. The upload links were checked by checksum on the machine; the machine was stopped
  as soon as the uploads returned. About twice the cost of row 103's run: set-up took 3 minutes 45 seconds
  of the 5.
- **Limits, unchanged:** stills only, lit by `render.py`'s own rig, not the game's lighting (row 87); overlay
  effects (neon glow, puddle sheen, headlights) and the chosen runner are not in them. The agent has not
  looked at the uploaded pictures.
- **Also seen:** the account's credit history shows video generations the agent did not start; the balance
  before this run was 2,620.96.
- **Close:** ADOPT + POLICY. This approval was for this run only.

## Row 128 — User directive: "Gta 6 level of graphics firecrawl github repos"

- **Class:** REFERENCE
- **What was done:** one web search of public code repositories for open rendering techniques that suit a
  three.js game on a phone. No comparison claim (rule 8); nothing was downloaded, installed or copied.
- **Found, by excerpt only (no repository was opened or its licence read):**
  - a screen-space ambient occlusion effect for three.js (N8AO): soft darkening in corners and where things
    meet. It needs an extra full-screen pass every frame, and the prototype already bakes contact shading.
  - cascaded shadow maps, shipped among three.js's own examples: sharper sun shadows near the camera.
  - a three.js shooter whose notes report that cascades, volumetrics and post-processing ran between 4 and
    76 frames a second depending on the device: a caution, not a source.
- **Fit:** the prototype is near its drawing budget (row 104 onward) and vendors one pinned, non-module
  three.js file. Either technique means a second third-party file with its own checksum pin and a licence
  check, and a measured frame time on a real phone, which nobody has yet. Not adopted in this turn.
- **Close:** REFERENCE. Cascaded shadows are the better candidate, after the character models are lightened.

## Row 129 — User directive: "For graphics boosting"

- **Class:** REFERENCE (one trial, not kept)
- **Correction to row 128:** cascaded shadows would add little here. Measured, the Follow view draws 44 calls
  and about 58,000 triangles, well under budget, and `lighting.js` already fits the shadow map to the ground
  on screen, which is what cascades are for. The people are 1,200 to 1,900 triangles each; the world is the
  bulk. Lightening the people is only needed for the widest shots.
- **Tried:** sky reflections (a small blurred sky picture as the scene's environment, strength following the
  time of day), so water, car paint and zinc would pick up a sheen.
- **Result:** looked at side by side by day at the yard and the quay. It lifted every shadow and paled the
  colours and the water; the picture was flatter, not richer. Reverted; nothing was committed to `src/`.
- **Close:** REFERENCE. If tried again it must add shine only, not fill light.

## Row 130 — User directive: "Enhance it"

- **Class:** ADOPT (one model) + REFERENCE (two more reflection trials, not kept)
- **Tried first, not kept:** the sky reflections of row 129 again as shine only (the fill-light line taken out
  of the shader). On every surface it still hazed the colours and dulled the water; limited to the glossy
  props it made almost no visible difference. Both reverted.
- **ADOPT:** the pickup truck model (`src/props.js`, all three paint colours, parked and moving) gains a ribbed
  bed floor, bed rail caps, a rear window, wing mirrors, door seams and handles, wheel-arch trim, a bleached
  roof panel, a hood crease, a grille and wipers. Still one draw call each; about 25 small boxes more per truck.
- **Checked:** a before-and-after close-up by day looked at: the bed is no longer a flat black patch and the
  trim reads from the game camera. Build check with baseline, 30 of 30 rule tests, 39 of 39 browser checks,
  doctor, red-team scan. Not looked at: the red and teal trucks, night, the widest shot's triangle count.
- **Close:** ADOPT.

## Row 131 — User directives: "Boost the graphics", "Gta 6"

- **Class:** ADOPT
- **Correction to row 130's reply:** the agent said the patrol car and skiffs were next for more detail. On
  reading them, both are already detailed; nothing was added to them.
- **ADOPT:** the zinc roof texture, its bump texture, the plaster wall texture and the water texture are drawn
  at 512 px instead of 256 px (`src/world.js`; the same painting code, sampled in half steps). At the normal
  camera a 256 px roof tile was stretched over more screen pixels than it had on a phone.
- **Checked:** a before-and-after crop of two roofs at three device pixels per CSS pixel: the corrugation lines
  are crisper; the rust blotches are soft by design and look the same. A modest gain. Build check with
  baseline, 30 of 30 rule tests, 39 of 39 browser checks, doctor, red-team scan. Start-up time on a phone was
  not measured (four textures now take four times the painting).
- **"Gta 6":** no comparison claim and no copying (rule 8), as before.
- **Close:** ADOPT.

## Row 132 — User directives: "Get me to that level of graphics", "Use firecrawl"

- **Class:** REFERENCE
- **Answer given:** the browser prototype cannot reach a console game's look; the route for this project is
  its planned engine build, which has no game code yet (`docs/RECOVERY_LOG.md`) and needs the user's own PC.
- **Searched (one web search, one page read):** free, officially licensed art for that build. The scan
  library's publisher announced on 2026-11-05 that its whole library is free on its storefront (read from the
  publisher's own news page, as a summary). The exact licence text was not read; "for companies with studio
  licences, existing contract terms remain" is the only condition seen.
- **Not adopted:** nothing was downloaded. Scanned surfaces would serve the engine build's ground, walls and
  rock; they do not supply characters, vehicles or buildings, and the browser prototype cannot hold image
  files at all (`red_team.py` RT5). The licence must be read before any asset enters the project.
- **Close:** REFERENCE.

## Row 133 — User directive: "Add what I am missing" (moving pickups against the street furniture)

- **Class:** ADOPT (a fix)
- **Found:** worked out from the loop and lamp positions, a moving pickup's centre line passed 10 px (half a
  metre) from five lamp posts; a pickup is 19 px to its side, so it drove through them. Row 115's open gap
  ("pickups can pass through parked props") was this.
- **ADOPT (`src/main.js`):** the second loop now runs the other way, so both loops take the shared street
  westward and every street is one-way. Pickups drive the middle of the street (3 px south on east-west
  streets), the one line that clears the posts (23 to 26 px), the walkers along the south side and the
  coconut carts (32 px). A pickup now brakes for someone in its own lane ahead or right at it; before, a
  round test area made it stop for walkers on the pavement beside it.
- **Checked:** distances recomputed for every post, cart, parked pickup and palm (nearest 23 px). 39 of 39
  browser checks, which include braking for the player and a patrol and a minute without overlap or a jam;
  30 of 30 rule tests; 21 of 21 lock checks; build check; doctor; red-team scan.
- **Not checked:** no screenshot of a pickup passing a post was looked at; the clearance at a post is 4 px
  (0.2 m); pickups still turn corners in one step.
- **Close:** ADOPT.

## Row 134 — User directive: "Add what I am missing" (pickups turning corners)

- **Class:** ADOPT
- **Gap, named in row 133:** a moving pickup turned a corner in one step: it jumped sideways and snapped
  through 90 degrees.
- **ADOPT (`src/main.js`):** from 2 m before a corner to 2 m after it, a pickup now follows a curve and turns
  with it. The straights are unchanged.
- **Checked:** a probe stepped 150 seconds of driving and drew every second step: the largest move between
  draws was 2.2 px (the cruising speed, so no jump anywhere on either loop) and the nearest lamp post stayed
  24 px away. 39 of 39 browser checks, 30 of 30 rule tests, 21 of 21 lock checks, build check, doctor,
  red-team scan.
- **Not checked:** the heading was not measured (the test hook does not report it) and no screenshot of a
  turn was looked at; in a 4 m street a 5.2 m pickup's corners may still overlap a wall while it turns.
- **Close:** ADOPT.

## Open PENDING queue

- **Row 54** — link, awaiting pasted content.
- **Row 122** — reel link, awaiting a screenshot or a description.
- **Row 116** — Google document link, awaiting pasted text or access.
- **Row 96** — reel link, awaiting a description or a screenshot.
- **Row 99** — a district-lens map is an open idea; the user picks the game and district set.
- **Row 98** — a first-person view is an open idea for the user to decide; nothing from the reel is taken.
- **Row 94** — the street in the engine waits for a project the session can reach; the freelancer brief needs a contact address and a deadline from the user.
- **Row 93** — the second runner's name is the agent's choice (searched in NH-111); the user may rename him.
- **Row 92** — wet road and puddles, and lighter people, are not done.
- **Row 91** — vibration and sound have not been felt or heard on a real device.
- **Row 90** — grace period, heat tiers and chase speed are first guesses, awaiting a person's play.
- **Row 89** — a no-missables rule for missions and traditional dress for Addis Ababa are parked, not started.
- **Row 87** — the free render notebook has never been run; the newest stills stop at NH-100, and the offline renderer does not follow the game's lighting.
- **Row 80** — Crate Run 3D awaits a look on a real phone; the save lock awaits a real device and an https address (hosting is the user's call); ADR 0057 Decision 6 awaits a security review and a re-read of its sources.
- **Row 78** — ADR 0059 (engine 5.5 → 5.8) awaits the user's decision; art bible section 1 awaits sign-off.
- **Row 76** — Crate Run awaits a person's play verdict: proceed, pivot or kill.
- **Row 74** — multiplayer: all budgets unmeasured; hosting provider, cost, moderation and privacy review to do.
- **Row 73** — story: writers' room pass and the 48 mission rows are still to do.
- **Row 70** — `Config/DefaultEngine.ini`: names verified from community sources, rendering untested; hit-lighting value unsettled.
- **Row 68** — RTX Ultra: ray reconstruction plugin for UE 5.5 unverified; all Ultra targets unmeasured.
- **Row 66** — radio music catalogue (0 of 72 track slots cleared); two hairstyles await stylist review; Silver Spring water venues (see ADR 0053 open items).
- **Row 65** — Ethiopia/Eritrea city anchors (Addis Ababa, Asmara) await user confirmation; 30 cm imagery purchase and licence terms await quotes.
- **Row 59** — Instagram video embed request, awaiting pasted content; §0 review applies
  to any runtime/online interpretation.
