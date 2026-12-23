"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

const DIRECTIONS = [
  "slow dolly in", "crane shot rising", "handheld", "aerial orbit", "rack focus",
  "golden hour light", "high-contrast noir lighting", "anamorphic wide shot", "shallow depth of field",
];
const LOOKS = [
  ["", "None"],
  ["shot on 35mm film, natural grain", "35mm film"],
  ["black-and-white film noir", "Film noir"],
  ["documentary realism, natural light", "Documentary"],
  ["hand-drawn animation", "Hand-drawn animation"],
  ["neon-lit science fiction", "Neon sci-fi"],
  ["sun-drenched Caribbean colour", "Caribbean sun"],
];
const WORDING = {
  video: ["Scene", "A lighthouse keeper climbs the spiral stairs at dusk, lantern swinging, storm clouds rolling in over the sea"],
  image: ["Scene", "A lighthouse keeper climbs the spiral stairs at dusk, lantern swinging, storm clouds rolling in over the sea"],
  music: ["Music", "Warm roots reggae groove, offbeat guitar skank, deep melodic bass, steady one-drop drums"],
  voice: ["Script", "In a town by the sea, one lighthouse keeper refused to let the light go out."],
};
const VISUAL = new Set(["video", "image"]);

const state = {
  config: null, kind: "video", model: null, jobs: new Map(),
  directions: new Set(), start: null, show: "all",
  cut: { clips: [], voice: null, music: null, volume: 0.35 },
  battles: [], leaderboard: {}, dismissed: new Set(), looks: [],
  justVoted: new Set(),   // battles voted in this visit stay on screen so the reveal can be read
};

async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}
const postJson = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

const mediaUrl = (job) => `/media/${encodeURIComponent(job.file)}`;
const isDone = (id) => state.jobs.get(id)?.status === "done";

function fillSelect(select, options, keep) {
  const previous = keep ? select.value : null;
  select.replaceChildren(...options.map(([value, label]) => el("option", { value, textContent: label })));
  if (previous && options.some(([v]) => String(v) === previous)) select.value = previous;
}

function currentModel() {
  return state.config.models.find((m) => m.id === state.model);
}

function renderControls() {
  const models = state.config.models.filter((m) => m.kind === state.kind);
  if (!models.some((m) => m.id === state.model)) state.model = models[0].id;

  document.querySelectorAll(".seg button").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.kind === state.kind)));

  $("models").replaceChildren(...models.map((m) => {
    const card = el("button", { type: "button", className: "model" },
      el("b", {}, m.name, el("span", { textContent: `${m.licence} · free` })),
      el("em", { textContent: m.blurb }));
    card.setAttribute("aria-pressed", String(m.id === state.model));
    card.onclick = () => { state.model = m.id; renderControls(); };
    return card;
  }));

  const model = currentModel();
  const kind = state.kind;
  const visual = VISUAL.has(kind);
  const battle = visual && $("battle").checked;
  $("battleField").hidden = !visual;
  $("modelField").hidden = battle;
  $("action").textContent = battle ? "Start battle" : "Action!";

  $("aspectField").hidden = !visual;
  $("dirField").hidden = !visual;
  $("lookField").hidden = !visual;
  $("secondsField").hidden = kind !== "video";
  $("countField").hidden = kind !== "image" || battle;
  $("lyricsField").hidden = kind !== "music";
  $("beatField").hidden = kind !== "music";
  $("contextField").hidden = kind === "voice";   // voiceovers speak the scene itself
  if (kind === "voice" && dictation) dictation.stop();
  $("musicSecondsField").hidden = kind !== "music";
  $("voiceField").hidden = kind !== "voice";
  $("speedField").hidden = kind !== "voice";
  $("more").hidden = kind === "voice" || battle;
  $("negativeField").hidden = !model.supports_negative;

  if (visual) fillSelect($("aspect"), state.config.aspects[kind].map((a) => [a, a]), true);
  if (kind === "video") {
    const longest = battle
      ? Math.min(...models.map((m) => m.max_seconds))   // both sides must be able to run the same length
      : model.max_seconds;
    const lengths = [];
    for (let s = 2; s <= longest; s += s < 6 ? 1 : 2) lengths.push([s, `${s} s`]);
    fillSelect($("seconds"), lengths, true);
    if (!$("seconds").dataset.touched) $("seconds").value = String(Math.min(5, longest));
  }
  if (kind === "voice") fillSelect($("voice"), model.voices, true);

  // Start frame: only for video models that can animate a picture.
  const canStart = kind === "video" && (battle || model.supports_start_image);
  if (state.start && !state.jobs.has(state.start)) state.start = null;
  $("startField").hidden = !canStart;
  const start = canStart && state.start ? state.jobs.get(state.start) : null;
  $("startThumb").hidden = !start;
  $("startClear").hidden = !start;
  if (start) $("startThumb").src = mediaUrl(start);
  $("startHint").textContent = start ? "This picture will be the first frame." : "Press “Animate” on an image take, or";

  const [label, placeholder] = WORDING[kind];
  $("promptLabel").textContent = label;
  $("prompt").maxLength = kind === "voice" ? 5000 : 2000;
  $("prompt").placeholder = start
    ? "Describe what happens next: the camera pushes in as the lantern flickers and rain begins"
    : placeholder;
}

function renderChips() {
  $("chips").replaceChildren(...DIRECTIONS.map((text) => {
    const chip = el("button", { type: "button", className: "chip", textContent: text });
    chip.setAttribute("aria-pressed", String(state.directions.has(text)));
    chip.onclick = () => {
      const on = !state.directions.has(text);
      on ? state.directions.add(text) : state.directions.delete(text);
      chip.setAttribute("aria-pressed", String(on));
    };
    return chip;
  }));
}

function animate(job) {
  state.kind = "video";
  state.start = job.id;
  renderControls();
  $("slate").scrollIntoView({ behavior: "smooth", block: "start" });
  $("prompt").focus({ preventScroll: true });
}

/* ---------- Movie cut ---------- */

function takeNumbers() {
  const ordered = [...state.jobs.values()].sort((a, b) => a.created - b.created);
  return new Map(ordered.map((job, i) => [job.id, i + 1]));
}

function renderCut() {
  const cut = state.cut;
  cut.timing ||= {};      // take id -> {hold, start, length}, as typed
  cut.clips = cut.clips.filter(isDone);
  if (cut.voice && !isDone(cut.voice)) cut.voice = null;
  if (cut.music && !isDone(cut.music)) cut.music = null;
  const numbers = takeNumbers();
  const anything = cut.clips.length || cut.voice || cut.music;
  $("cut").hidden = !anything;
  if (!anything) return;

  $("cutHint").textContent = cut.clips.length
    ? `${cut.clips.length} take${cut.clips.length === 1 ? "" : "s"}, played in this order`
    : "Add picture or video takes with “Add to movie”";

  $("cutClips").replaceChildren(...cut.clips.map((id, i) => {
    const job = state.jobs.get(id);
    const thumb = job.media === "video"
      ? el("div", { className: "clip-video", textContent: "▶" })
      : el("img", { src: mediaUrl(job), alt: "" });
    const controls = el("div", { className: "ctl" });
    if (i > 0) controls.append(el("button", { type: "button", className: "link", textContent: "Earlier", onclick: () => {
      [cut.clips[i - 1], cut.clips[i]] = [cut.clips[i], cut.clips[i - 1]];
      renderCut();
    } }));
    if (i < cut.clips.length - 1) controls.append(el("button", { type: "button", className: "link", textContent: "Later", onclick: () => {
      [cut.clips[i + 1], cut.clips[i]] = [cut.clips[i], cut.clips[i + 1]];
      renderCut();
    } }));
    controls.append(el("button", { type: "button", className: "link", textContent: "Remove", onclick: () => {
      cut.clips.splice(i, 1);
      renderCut();
    } }));
    // Timing: a still can be held longer or shorter; a video can be trimmed. Blank keeps the default.
    const timing = cut.timing[id] || (cut.timing[id] = {});
    const field = (key, label, hint) => {
      const input = el("input", { type: "number", min: "0", step: "0.5", value: timing[key] ?? "", placeholder: hint, className: "clip-time" });
      input.setAttribute("aria-label", `${label} seconds for take ${numbers.get(id)}`);
      input.oninput = () => { timing[key] = input.value; };
      return el("label", { className: "clip-field" }, label, input);
    };
    const times = el("div", { className: "ctl" });
    if (job.media === "image") times.append(field("hold", "Hold", "3"));
    if (job.media === "video") times.append(field("start", "From", "0"), field("length", "For", "all"));
    return el("li", {}, thumb, `Take ${numbers.get(id)}`, controls, times);
  }));

  const tracks = [];
  for (const [key, label] of [["voice", "Voiceover"], ["music", "Soundtrack"]]) {
    if (!cut[key]) continue;
    const row = el("div", {}, el("b", { textContent: `${label}:` }), el("span", { textContent: `Take ${numbers.get(cut[key])}` }));
    if (key === "music") {
      const slider = el("input", { type: "range", min: "0", max: "1", step: "0.05", value: String(cut.volume) });
      slider.setAttribute("aria-label", "Soundtrack volume");
      slider.oninput = () => { cut.volume = Number(slider.value); };
      row.append(el("span", { textContent: "volume" }), slider);
    }
    row.append(el("button", { type: "button", className: "link", textContent: "Remove", onclick: () => {
      cut[key] = null;
      renderCut();
    } }));
    tracks.push(row);
  }
  $("cutTracks").replaceChildren(...tracks);
  $("cutGo").disabled = cut.clips.length === 0;
  $("cutBeat").disabled = !cut.music;          // the beat comes from the soundtrack
  if (!cut.music) $("cutBeat").checked = false;
  // Sound finish: a row is shown only while the tracks it works on are in the cut.
  $("cutDuckRow").hidden = !(cut.voice && cut.music);
  $("cutVoiceRow").hidden = !cut.voice;
  $("cutFadeRow").hidden = !cut.music;
  $("cutDuckAmount").disabled = !$("cutDuck").checked;
  showLookPreview();
  renderCaptions();
}

/* ---------- Picture finish: transitions, film fades and looks ---------- */

const lookName = (id) => state.looks.find((look) => look.id === id)?.name || "";
const transitionName = (id) => state.config.transitions.find((t) => t.id === id)?.name || "";

// The list of looks: the built-in ones, then the colour files added here. `choose` is the one to select.
function fillLooks(choose) {
  fillSelect($("cutLook"), state.looks.map((look) => [look.id, look.yours ? `${look.name} (yours)` : look.name]), true);
  if (choose) setOption($("cutLook"), choose);
  showLookChoice();
}

// The first clip of the cut with the chosen look on it, so the grade can be judged before the film is cut.
function showLookPreview() {
  const look = $("cutLook").value || "none";
  const first = state.cut.clips.map((id) => state.jobs.get(id)).find((job) => job && job.status === "done");
  const img = $("cutLookPreview");
  if (!first || look === "none") { img.hidden = true; return; }
  const src = `/api/jobs/${first.id}/look-preview?look=${encodeURIComponent(look)}`;
  if (img.getAttribute("src") !== src) img.src = src;
  img.alt = `The first clip with the ${lookName(look)} look`;
  img.hidden = false;
}

function showLookChoice() {
  const look = state.looks.find((one) => one.id === $("cutLook").value);
  $("cutCubeRemove").hidden = !(look && look.yours);      // only a colour file added here can be removed
  showLookPreview();
}

function setupPictureFinish() {
  state.looks = state.config.looks;
  fillSelect($("cutTransition"), [["cut", "Cut"], ...state.config.transitions.map((t) => [t.id, t.name])]);
  const showOverlap = () => { $("cutOverlapField").hidden = $("cutTransition").value === "cut"; };
  $("cutTransition").onchange = showOverlap;
  showOverlap();
  fillLooks("none");
  $("cutLook").onchange = showLookChoice;
  $("cutLookPreview").onerror = () => { $("cutLookPreview").hidden = true; };
  $("cutCubeAdd").onclick = () => $("cutCube").click();
  $("cutCube").onchange = async () => {
    const file = $("cutCube").files[0];
    $("cutCube").value = "";
    if (!file) return;
    showError("");
    const form = new FormData();
    form.append("cube", file);
    try {
      const added = await api("/api/looks", { method: "POST", body: form });
      state.looks = (await api("/api/looks")).looks;
      fillLooks(added.id);
    } catch (e) {
      showError(e.message);
    }
  };
  $("cutCubeRemove").onclick = async () => {
    showError("");
    try {
      await api(`/api/looks/${encodeURIComponent($("cutLook").value)}`, { method: "DELETE" });
      state.looks = (await api("/api/looks")).looks;
      fillLooks("none");
    } catch (e) {
      showError(e.message);
    }
  };
}

// The picture finish as the movie request takes it. A blank fade is sent blank, which means none.
function pictureFinish() {
  const transition = $("cutTransition").value || "cut";
  return {
    transition, transition_seconds: transition === "cut" ? "" : $("cutOverlap").value,
    film_fade_in: $("cutFilmFadeIn").value, film_fade_out: $("cutFilmFadeOut").value,
    look: $("cutLook").value || "none",
  };
}

// The sound finish as the movie request takes it. A row that is hidden does not apply to this cut,
// so its setting is sent as off. A blank box is sent blank, and the server uses its default.
function soundFinish(cut) {
  return {
    duck: cut.voice && cut.music && $("cutDuck").checked ? Number($("cutDuckAmount").value) : 0,
    voice_start: cut.voice ? $("cutVoiceStart").value : "",
    fade_in: cut.music ? $("cutFadeIn").value : "",
    fade_out: cut.music ? $("cutFadeOut").value : "",
    mute_clips: $("cutMute").checked,
    loudness: $("cutLoudness").value,
  };
}

$("cutDuck").onchange = () => { $("cutDuckAmount").disabled = !$("cutDuck").checked; };

/* ---------- Captions: the lines, their times, and tapping them to the sound ---------- */

// The captions of the cut being built. `lines` holds one entry for each line of the text box, with
// the second it starts at once it has one. `next` is the line the next tap times. `clock` says what
// the times are counted from: the start of the film, or the start of the voiceover when the lines
// were tapped to it. The film puts the voiceover where its cut says, so the server moves those.
function captionsOf(cut) {
  return cut.captions ||= { lines: [], next: 0, clock: "film" };
}

const untimed = (text) => ({ text, start: null, end: null, words: [] });
const hundredths = (seconds) => Math.round(seconds * 100) / 100;
const captionTexts = () => $("capText").value.split("\n").map((line) => line.replace(/\s+/g, " ").trim()).filter(Boolean);

function clockTime(seconds) {
  const t = hundredths(seconds);
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;
}

function captionStatus(text) {
  $("capStatus").textContent = text || "";
  $("capStatus").hidden = !text;
}

// What the status line says when a tap is not counted. It comes down again as soon as the sound
// plays or a tap is counted, unless the line has been given something else to say since.
let tapRefused = "";
function refuseTap(text) {
  tapRefused = text;
  captionStatus(text);
}
function tapsCount() {
  if (tapRefused && $("capStatus").textContent === tapRefused) captionStatus("");
  tapRefused = "";
}

// The lines as the text box now has them, keeping the times already given. A reworded line keeps
// its time. When lines were added or removed, a line keeps its time if its words are still there, in order.
function syncCaptions() {
  const caps = captionsOf(state.cut), texts = captionTexts(), old = caps.lines;
  if (texts.length === old.length) {
    caps.lines = texts.map((text, i) => (text === old[i].text ? old[i] : { ...old[i], text, words: [] }));
  } else {
    let from = 0;
    caps.lines = texts.map((text) => {
      const at = old.findIndex((line, i) => i >= from && line.text === text);
      if (at < 0) return untimed(text);
      from = at + 1;
      return old[at];
    });
  }
  const first = caps.lines.findIndex((line) => line.start == null);
  caps.next = first < 0 ? caps.lines.length : first;
  renderCaptions();
}

// The sounds of this cut that lines can be tapped to: [which, take id, what the page calls it].
function tapSources(cut) {
  return [["music", cut.music, "the soundtrack"], ["voice", cut.voice, "the voiceover"]].filter(([, id]) => id);
}

// One row of the list: the line's time, its words, and the two small buttons that move it.
function captionLine(caps, line, i) {
  const n = i + 1, has = line.start != null;
  const above = caps.lines.slice(0, i).reverse().find((one) => one.start != null);
  const late = has && above && line.start <= above.start;          // it would come up before the line above it
  const time = el("button", { type: "button", className: "cap-time", textContent: has ? clockTime(line.start) : "no time" });
  time.dataset.line = i;
  time.dataset.part = "time";
  time.setAttribute("aria-label", `Line ${n} ${has ? `starts at ${clockTime(line.start)}` : "has no time"}${late ? ", before the line above it" : ""}. Press to tap from this line.`);
  time.onclick = () => { caps.next = i; renderCaptions({ line: i, part: "time" }); };
  time.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      nudgeCaption(i, e.key === "ArrowLeft" ? -0.1 : 0.1, "time");
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      $("capLines").querySelector(`[data-line="${i + (e.key === "ArrowUp" ? -1 : 1)}"][data-part="time"]`)?.focus();
    }
  };
  const nudge = (part, by, sign) => {
    const button = el("button", { type: "button", className: "cap-nudge", textContent: sign, disabled: !has });
    button.dataset.line = i;
    button.dataset.part = part;
    button.setAttribute("aria-label", `Line ${n} a tenth of a second ${part}`);
    button.onclick = () => nudgeCaption(i, by, part);
    return button;
  };
  const row = el("li", { className: late ? "cap-line late" : "cap-line" }, time,
    el("span", { className: "cap-words", textContent: line.text }), nudge("earlier", -0.1, "−"), nudge("later", 0.1, "+"));
  if (i === caps.next) row.setAttribute("aria-current", "true");
  return row;
}

// Draws the Captions group for the cut as it stands. `focus` names the control to put the keyboard
// back on, because the list is built again each time: {line, part}.
function renderCaptions(focus) {
  const cut = state.cut, caps = captionsOf(cut), on = $("capOn").checked, player = $("capPlayer");
  const voice = cut.voice ? state.jobs.get(cut.voice) : null;
  const spoken = Boolean(voice && voice.words && voice.words.length);       // this voiceover knows when each word is said
  $("capBody").hidden = !on;
  $("capVoiceRow").hidden = !spoken;
  if (!spoken) $("capVoice").checked = false;
  $("capOwn").hidden = $("capVoice").checked;

  const sources = tapSources(cut);
  const source = sources.length > 1 ? sources.find(([which]) => which === $("capAgainst").value) : sources[0];
  $("capAgainstField").hidden = sources.length < 2;
  if (!source || !on || $("capVoice").checked) player.pause();
  if (!source) {
    player.removeAttribute("src");
    delete player.dataset.take;
  } else if (player.dataset.take !== source[1]) {       // set only when it changes, or the sound would start over
    player.src = mediaUrl(state.jobs.get(source[1]));
    player.dataset.take = source[1];
    player.dataset.clock = source[0] === "voice" ? "voice" : "film";
  }
  const some = caps.lines.length > 0;
  $("capTapRow").hidden = !source || !some;
  $("capTapHint").hidden = !source || !some;
  $("capNoSound").hidden = Boolean(source) || !some;
  $("capSource").textContent = source ? source[2] : "the sound";
  $("capPlay").textContent = player.paused ? "Play" : "Pause";
  $("capTap").disabled = caps.next >= caps.lines.length;
  const timed = caps.lines.filter((line) => line.start != null).length;
  $("capCount").textContent = !some ? "" : `${caps.lines.length} line${caps.lines.length === 1 ? "" : "s"}, `
    + (timed ? `${timed} timed` : "not timed")
    + (timed && caps.clock === "voice" ? ". The times are counted from where the voiceover starts." : "");
  $("capLines").replaceChildren(...caps.lines.map((line, i) => captionLine(caps, line, i)));
  if (focus) $("capLines").querySelector(`[data-line="${focus.line}"][data-part="${focus.part}"]`)?.focus();
}

// Gives the next line the time the sound is at now, and says whether it did. A tap counts only while
// the sound plays. Before Play every tap would read 0:00.00 and after the end every tap would read
// the sound's last moment, so those are not counted, and the status line says what to do instead.
function tapCaption() {
  const caps = captionsOf(state.cut), player = $("capPlayer");
  if (!player.dataset.take || !caps.lines.length) return false;
  if (caps.next >= caps.lines.length) {
    refuseTap("Every line has its time. Press a line's time to tap from that line again.");
    return false;
  }
  if (player.paused || player.ended) {
    const bare = caps.lines.filter((line) => line.start == null).length;
    refuseTap(!player.ended ? "Press Play first. A tap counts only while the sound plays."
      : `The sound has ended${bare ? `, and ${bare} line${bare === 1 ? " still has" : "s still have"} no time` : ""}. Press Play to hear it again.`);
    return false;
  }
  tapsCount();
  if (player.dataset.clock !== caps.clock) {
    // Times counted from the film's start and times counted from the voiceover's cannot share a list.
    if (caps.lines.some((line) => line.start != null)) {
      caps.lines = caps.lines.map((line) => untimed(line.text));
      captionStatus("The earlier times were counted from another sound, so they were cleared.");
    }
    caps.clock = player.dataset.clock;
  }
  Object.assign(caps.lines[caps.next], { start: hundredths(player.currentTime), end: null, words: [] });
  caps.next += 1;
  const stay = document.activeElement === $("capTap");
  renderCaptions();
  if (stay && $("capTap").disabled) $("capPlay").focus();        // the last line is timed: the keyboard is not left on a dead button
  $("capLines").children[Math.min(caps.next, caps.lines.length - 1)]?.scrollIntoView({ block: "nearest" });
  return true;
}

// Moves a line a little earlier or later, with its end and its words if it was read from a file with them.
function nudgeCaption(i, by, part) {
  const line = captionsOf(state.cut).lines[i];
  if (!line || line.start == null) return;
  const to = Math.max(0, hundredths(line.start + by)), moved = to - line.start;
  if (line.end != null) line.end = hundredths(line.end + moved);
  line.words = line.words.map((word) => ({ ...word, start: hundredths(word.start + moved), end: hundredths(word.end + moved) }));
  line.start = to;
  renderCaptions({ line: i, part });
}

// The captions as the movie request takes them, or nothing when they are off. It throws with a plain
// reason when the lines cannot be sent as they stand, so no film is cut with half its lines timed.
function captionRequest(cut) {
  if (!$("capOn").checked) return undefined;
  const style = $("capStyle").value || "clean";
  if ($("capVoice").checked) return { style, from_voice: true };
  const caps = captionsOf(cut), lines = caps.lines, limits = state.config.captions;
  if (!lines.length) throw new Error("Write the caption lines, one to a line, or turn Captions off.");
  if (lines.length > limits.max_lines) throw new Error(`A film can hold up to ${limits.max_lines} caption lines. This one has ${lines.length}.`);
  const long = lines.findIndex((line) => line.text.length > limits.max_chars);
  if (long >= 0) throw new Error(`Caption line ${long + 1} is longer than ${limits.max_chars} characters. Break it in two.`);
  if (lines.every((line) => line.start == null)) return { style, lines: lines.map((line) => ({ text: line.text })) };   // the film spreads them
  const missing = lines.findIndex((line) => line.start == null);
  if (missing >= 0) {
    throw new Error(`Caption line ${missing + 1} has no time yet. Tap a time for every line, or clear the times and the lines are spread evenly.`);
  }
  if (caps.clock === "voice" && !cut.voice) {
    throw new Error("These caption lines were tapped to the voiceover, and it is no longer in the movie. Put it back, or clear the times.");
  }
  const sent = lines.map((line, i) => {
    const next = lines[i + 1];
    if (next && next.start <= line.start) throw new Error(`Caption line ${i + 2} starts before the line above it. Move it later, or tap it again.`);
    // A line stays up until the next one starts, though not for ever. A line read from a file keeps its own end.
    const own = line.end != null && line.end > line.start && (!next || line.end <= next.start);
    const end = own ? line.end : next ? Math.min(next.start, line.start + limits.hold) : line.start + limits.last;
    const words = line.words.every((word) => word.start >= line.start && word.end <= end) ? line.words : [];
    return { text: line.text, start: line.start, end: Math.round(end * 1000) / 1000, ...(words.length ? { words } : {}) };
  });
  return { style, lines: sent, ...(caps.clock === "voice" ? { timed_to: "voice" } : {}) };
}

// Puts a film's captions back in the panel, for Reuse. `cut` is the cut already rebuilt from the film.
function restoreCaptions(job, cut) {
  const had = job.captions, caps = captionsOf(cut);
  $("capOn").checked = Boolean(had);
  captionStatus("");
  if (!had) { $("capText").value = ""; return; }
  setOption($("capStyle"), had.style);
  $("capVoice").checked = Boolean(had.from_voice);       // unticked again by renderCaptions() if that voiceover is gone
  // Lines tapped to the voiceover are counted from its start again, so they follow it if it is moved.
  const back = had.timed_to === "voice" && cut.voice ? had.voice_at || 0 : 0;
  caps.clock = back || (had.timed_to === "voice" && cut.voice) ? "voice" : "film";
  caps.lines = (had.lines || []).map((line) => (had.spread ? untimed(line.text) : {
    text: line.text, start: hundredths(line.start - back), end: hundredths(line.end - back),
    words: (line.words || []).map((word) => ({ ...word, start: hundredths(word.start - back), end: hundredths(word.end - back) })),
  }));
  caps.next = had.spread ? 0 : caps.lines.length;
  $("capText").value = caps.lines.map((line) => line.text).join("\n");
}

function setupCaptions() {
  const about = state.config.captions;
  fillSelect($("capStyle"), about.styles.map((style) => [style.id, style.name]));
  if (!about.filter) {
    $("capHint").textContent += " This studio's ffmpeg cannot draw subtitles, so the studio draws each line itself, and a karaoke line is not filled word by word.";
  }
  $("capOn").onchange = () => renderCaptions();
  $("capVoice").onchange = () => renderCaptions();
  $("capAgainst").onchange = () => { $("capPlayer").pause(); renderCaptions(); };
  $("capText").addEventListener("input", syncCaptions);
  $("capTap").onclick = tapCaption;
  $("capPlay").onclick = () => {
    const player = $("capPlayer");
    if (!player.paused) return player.pause();
    player.play().catch((e) => captionStatus(`The sound could not be played: ${e.message}`));
    if (!$("capTap").disabled) $("capTap").focus();       // so that Space taps from here on
  };
  $("capPlayer").onplay = $("capPlayer").onpause = () => {
    $("capPlay").textContent = $("capPlayer").paused ? "Play" : "Pause";
    if (!$("capPlayer").paused) tapsCount();        // "Press Play first" has been done
  };
  $("capAgain").onclick = () => {
    const caps = captionsOf(state.cut), player = $("capPlayer");
    caps.lines = caps.lines.map((line) => untimed(line.text));
    caps.next = 0;
    caps.clock = "film";
    player.pause();
    if (player.dataset.take) player.currentTime = 0;
    captionStatus("");
    renderCaptions();
  };
  $("capImport").onclick = () => $("capFile").click();
  $("capFile").onchange = async () => {
    const file = $("capFile").files[0];
    $("capFile").value = "";
    if (!file) return;
    captionStatus("");
    const form = new FormData();
    form.append("captions", file);
    try {
      const { lines } = await api("/api/captions/read", { method: "POST", body: form });
      Object.assign(captionsOf(state.cut), { lines, next: lines.length, clock: "film" });
      $("capText").value = lines.map((line) => line.text).join("\n");
      captionStatus(`${lines.length} line${lines.length === 1 ? "" : "s"} read from the file, with ${lines.length === 1 ? "its time" : "their times"}.`);
      renderCaptions();
    } catch (e) {
      captionStatus(e.message);
    }
  };
  // Space is the tap key, and a tap is timed when the key goes down. A button waits for the key to
  // come up before it is pressed, which would time every line late by as long as the key was held,
  // so Space is taken here, on its way down, wherever a tap is what it means:
  //   on the Tap button, which is where Play leaves the keyboard;
  //   on a line's time or one of its two small buttons, while the sound plays;
  //   anywhere on the page that is not a control, while the sound plays or the tap row is in sight.
  // A text box still takes its space, and Play, Clear, Import and the player are still pressed by it.
  // A tap that cannot count, because the sound is not playing, changes the status line and nothing else.
  let held = false;            // Space is down and this took it, so nothing more happens until it comes up
  const inSight = (node) => { const box = node.getBoundingClientRect(); return box.bottom > 0 && box.top < window.innerHeight; };
  document.addEventListener("keydown", (e) => {
    const on = e.target instanceof Element ? e.target : null;
    if (e.key === "Enter" && e.repeat && on === $("capTap")) e.preventDefault();      // Enter held down is one tap too
    if (e.code !== "Space" || e.ctrlKey || e.metaKey || e.altKey) return;
    if ($("cut").hidden || $("capBody").hidden || $("capOwn").hidden || $("capTapRow").hidden) return;
    const player = $("capPlayer"), playing = !player.paused && !player.ended;
    const line = on && on.closest("#capLines button");
    const taps = on === $("capTap") ? true
      : line ? playing
      : on && on.closest("textarea, input, select, button, a, audio, video, summary, dialog") ? false
      : playing || inSight($("capTapRow"));
    if (!taps) return;
    e.preventDefault();          // or the page scrolls down a screen, or the button is pressed when the key comes up
    if (e.repeat) return;        // a key held down is one tap
    held = true;
    if (line && line.dataset.part === "time") captionsOf(state.cut).next = Number(line.dataset.line);   // the line the keyboard is on
    // The list is built again after a tap, so the keyboard would be left nowhere. It goes to Tap, where the next press is expected.
    if (tapCaption() && line) ($("capTap").disabled ? $("capPlay") : $("capTap")).focus({ preventScroll: true });
  });
  // Some browsers still press the button the keyboard is on when the key comes up. That press was counted on the way down.
  document.addEventListener("keyup", (e) => {
    if (e.code !== "Space" || !held) return;
    e.preventDefault();
    setTimeout(() => { held = false; }, 0);          // after any click this release brings
  });
  $("cutCaptions").addEventListener("click", (e) => {
    if (held && e.detail === 0 && e.target.closest("#capTap, #capLines")) { e.preventDefault(); e.stopPropagation(); }
  }, true);
  window.addEventListener("blur", () => { held = false; });       // the key may come up in another window
}

$("cutGo").onclick = async () => {
  showError("");
  const cut = state.cut;
  let captions;
  try {
    captions = captionRequest(cut);
  } catch (e) {
    showError(e.message);
    return $("cutCaptions").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  $("cutGo").disabled = true;
  try {
    const job = await postJson("/api/movie", {
      clips: cut.clips.map((id) => ({ id, ...cut.timing[id] })), voice: cut.voice, music: cut.music,
      music_volume: cut.volume, title: $("cutTitle").value,
      title_card: $("cutTitleCard").checked, credits: $("cutCredits").value,
      beat_sync: $("cutBeat").checked, ...soundFinish(cut), ...pictureFinish(), captions,
    });
    state.jobs.set(job.id, job);
    state.cut = { clips: [], voice: null, music: null, volume: cut.volume, timing: {} };
    $("cutTitle").value = "";
    $("cutCredits").value = "";
    // The captions were this film's own words, like its title: the next film starts without them.
    $("capOn").checked = false;
    $("capVoice").checked = false;
    $("capText").value = "";
    captionStatus("");
    renderCut();
    renderTakes();
  } catch (e) {
    showError(e.message);
    $("cut").scrollIntoView({ behavior: "smooth", block: "nearest" });
    $("cutGo").disabled = false;
  }
};

/* ---------- Arena ---------- */

async function loadArena() {
  try {
    const data = await api("/api/arena");
    state.battles = data.battles;
    state.leaderboard = data.leaderboard;
  } catch { /* keep what we have */ }
  renderArena(true);
}

function sideStage(job) {
  const stage = el("div", { className: "stage" });
  if (!job) {
    stage.append(el("div", { className: "status bad", textContent: "This take was deleted." }));
    return stage;
  }
  stage.style.aspectRatio = `${job.width} / ${job.height}`;
  if (job.status === "done" && job.media === "video") {
    stage.append(el("video", { src: mediaUrl(job), controls: true, loop: true, muted: true, playsInline: true, preload: "metadata" }));
  } else if (job.status === "done") {
    stage.append(el("img", { src: mediaUrl(job), alt: "", loading: "lazy" }));
  } else if (job.status === "error") {
    stage.append(el("div", { className: "status bad", textContent: job.error || "This take failed." }));
  } else {
    const bar = el("div", { className: "bar" });
    bar.style.width = `${job.progress * 100}%`;
    const label = job.status === "queued" ? "Waiting…" : `Rolling… ${Math.round(job.progress * 100)}%`;
    stage.append(el("div", { className: "status", textContent: label }), bar);
  }
  return stage;
}

let arenaSignature = "";
function renderArena(force) {
  const list = state.battles.filter((b) => !state.dismissed.has(b.id) && (!b.winner || state.justVoted.has(b.id)));
  const signature = list.map((b) => [b.id, b.winner, ...["a", "b"].map((s) => {
    const job = state.jobs.get(b[s]);
    return job ? `${job.status}:${job.progress}` : "gone";
  })].join(":")).join("|");
  if (!force && signature === arenaSignature) return;
  arenaSignature = signature;

  const hasBoard = Object.keys(state.leaderboard).length > 0;
  $("arena").hidden = list.length === 0 && !hasBoard;

  $("battles").replaceChildren(...list.map((b) => {
    const takes = { a: state.jobs.get(b.a), b: state.jobs.get(b.b) };
    const ready = takes.a?.status === "done" && takes.b?.status === "done";
    const sides = el("div", { className: "sides" }, ...["a", "b"].map((s) => {
      const name = b.winner ? `${s.toUpperCase()} · ${b.models[s]}` : `Take ${s.toUpperCase()}`;
      const side = el("div", { className: b.winner === s ? "side won" : "side" }, el("span", { textContent: name }), sideStage(takes[s]));
      return side;
    }));
    const votes = el("div", { className: "votes" });
    if (b.winner) {
      const verdict = b.winner === "tie" ? "You called it a tie." : `You picked ${b.winner.toUpperCase()}: ${b.models[b.winner]}.`;
      votes.append(verdict + (b.counts ? "" : " Practice round: placeholder takes do not count on the leaderboard."));
      votes.append(el("button", { type: "button", className: "link", textContent: "Dismiss", onclick: () => {
        state.dismissed.add(b.id);
        renderArena(true);
      } }));
    } else {
      for (const [value, text] of [["a", "A is better"], ["tie", "Tie"], ["b", "B is better"]]) {
        votes.append(el("button", { type: "button", className: "pick", textContent: text, disabled: !ready, onclick: async () => {
          try {
            await postJson(`/api/battles/${b.id}/vote`, { winner: value });
          } catch (e) { return showError(e.message); }
          state.justVoted.add(b.id);
          const { jobs } = await api("/api/jobs");          // model names are revealed now
          state.jobs = new Map(jobs.map((j) => [j.id, j]));
          lastSignature = "";
          renderTakes();
          await loadArena();
        } }));
      }
      if (!ready) votes.append("Voting opens when both takes finish.");
      votes.append(el("button", { type: "button", className: "link", textContent: "Discard", onclick: async () => {
        try { await api(`/api/battles/${b.id}`, { method: "DELETE" }); } catch (e) { return showError(e.message); }
        const { jobs } = await api("/api/jobs");
        state.jobs = new Map(jobs.map((j) => [j.id, j]));
        lastSignature = "";
        renderTakes();
        await loadArena();
      } }));
    }
    const duel = el("div", { className: "duel" }, el("p", { textContent: b.prompt }));
    if (b.context) duel.append(el("p", { className: "ctx", textContent: `Context: ${b.context}` }));
    duel.append(sides, votes);
    return duel;
  }));

  const tables = Object.entries(state.leaderboard).map(([kind, rows]) => el("table", {},
    el("caption", { textContent: `${kind} models` }),
    el("thead", {}, el("tr", {}, ...["#", "Model", "Rating", "Won", "Lost", "Tied"].map((h) => el("th", { textContent: h })))),
    el("tbody", {}, ...rows.map((r, i) => el("tr", {}, ...[i + 1, r.name, r.rating, r.wins, r.losses, r.ties]
      .map((v) => el("td", { textContent: String(v) })))))));
  $("boardBody").replaceChildren(...(tables.length ? tables
    : [el("p", { textContent: "No counted votes yet. Votes count once the takes are real model output." })]));
}

/* ---------- Context box and speech input ---------- */

// The browser's own speech recogniser: free, and no model to install. Chrome and Edge send the
// audio to their speech service; Firefox has no recogniser, so the button is disabled there.
const SpeechRecognizer = window.SpeechRecognition || window.webkitSpeechRecognition || null;
const SPEECH_ERRORS = {
  "not-allowed": "The microphone is blocked. Allow it for this page, on localhost or an https address.",
  "service-not-allowed": "This browser does not allow speech recognition here.",
  "audio-capture": "No microphone was found.",
  network: "The browser's speech service could not be reached. Check the connection and try again.",
  "no-speech": "No speech was heard. Press Speak and try again.",
};
let dictation = null;   // the running recogniser, or null while the microphone is off

// tone: "live" while listening, "warn" for a limit, "bad" for an error, or "" for plain information.
function setContextStatus(text, tone = "") {
  const status = $("contextStatus");
  status.textContent = text || "";
  status.className = `hint status ${tone}`.trim();
  status.hidden = !text;
}

function setMicOn(on) {
  $("contextMic").setAttribute("aria-pressed", String(on));
  $("contextMicLabel").textContent = on ? "Stop" : "Speak";
  $("context").readOnly = on;   // the words are being written in; typing now would be overwritten
  $("context").classList.toggle("listening", on);
}

// The counter shows how much of the 1000-character limit is used, so it is not a surprise on submit.
function updateContextCount() {
  const box = $("context");
  const count = $("contextCount");
  const used = box.value.length;
  count.textContent = `${used} / ${box.maxLength}`;
  count.classList.toggle("near", used >= box.maxLength * 0.9 && used < box.maxLength);
  count.classList.toggle("full", used >= box.maxLength);
}

// Drops the microphone at once. Anything the recogniser still sends is ignored, so it cannot
// overwrite text that was put in the box meanwhile (for example by Reuse).
function cancelDictation() {
  const rec = dictation;
  if (!rec) return;
  dictation = null;
  rec.abort();
  setMicOn(false);
  setContextStatus("");
}

function toggleDictation() {
  if (dictation) return dictation.stop();   // the last phrase still arrives, then onend runs
  const box = $("context");
  const before = box.value.slice(0, box.selectionStart);
  const after = box.value.slice(box.selectionEnd);
  let committed = "";      // finished phrases; the interim guess is shown but not kept
  let failed = false;
  let full = false;
  const rec = new SpeechRecognizer();
  rec.lang = navigator.language || "en-US";
  rec.continuous = true;
  rec.interimResults = true;
  const build = (words) => {
    const lead = words && before && !/\s$/.test(before) ? " " : "";
    const tail = words && after && !/^\s/.test(after) ? " " : "";
    return { text: before + lead + words + tail + after, caret: (before + lead + words).length };
  };
  rec.onresult = (event) => {
    if (dictation !== rec) return;   // cancelled: ignore what is still arriving
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const result = event.results[i];
      if (result.isFinal) committed += result[0].transcript;
      else interim += result[0].transcript;
    }
    let spoken = (committed + interim).trim();
    let written = build(spoken);
    // Typed text is capped by maxlength, but a value set in code is not, so cap the speech here.
    const excess = written.text.length - box.maxLength;
    if (excess > 0) {
      spoken = spoken.slice(0, Math.max(0, spoken.length - excess)).trimEnd();
      written = build(spoken);
      full = true;
      setContextStatus("The context box is full, so dictation has stopped.", "warn");
      rec.stop();
    }
    box.value = written.text;
    box.setSelectionRange(written.caret, written.caret);
    updateContextCount();
  };
  rec.onerror = (event) => {
    if (dictation !== rec) return;
    failed = true;
    setContextStatus(SPEECH_ERRORS[event.error] || `Speech stopped (${event.error}).`, "bad");
  };
  rec.onend = () => {
    if (dictation !== rec) return;   // cancelled, or a newer dictation has started
    dictation = null;
    setMicOn(false);
    if (!failed && !full) setContextStatus("");
  };
  dictation = rec;
  setMicOn(true);
  setContextStatus("Listening. Press Stop when you are done.", "live");
  try {
    rec.start();
  } catch (e) {
    dictation = null;
    setMicOn(false);
    setContextStatus(`Could not start listening: ${e.message}`, "bad");
  }
}

function setupSpeech() {
  if (SpeechRecognizer) return;
  $("contextMic").disabled = true;
  $("contextMic").title = "Speech input needs Chrome, Edge or Safari. Type your context instead.";
  $("contextHint").textContent = "Speech input needs Chrome, Edge or Safari. Type your context here instead.";
}

$("contextMic").onclick = toggleDictation;
$("context").addEventListener("input", updateContextCount);

/* ---------- Reel ---------- */

function takeCard(job, number) {
  const sound = job.kind === "music" || job.kind === "voice";
  const stage = el("div", { className: sound ? "stage sound" : "stage" });
  if (!sound && job.width) stage.style.aspectRatio = `${job.width} / ${job.height}`;
  const src = job.file ? mediaUrl(job) : null;
  const done = job.status === "done";

  if (done && job.media === "audio") {
    stage.append(el("audio", { src, controls: true, preload: "metadata" }));
  } else if (done && job.media === "video") {
    stage.append(el("video", { src, controls: true, loop: job.kind !== "movie", playsInline: true, preload: "metadata" }));
  } else if (done) {
    const img = el("img", { src, alt: job.prompt, loading: "lazy", className: "zoomable", title: "View full size" });
    img.onclick = () => { $("viewerImg").src = src; $("viewerImg").alt = job.prompt; $("viewer").showModal(); };
    stage.append(img);
  } else if (job.status === "error") {
    stage.append(el("div", { className: "status bad", textContent: job.error || "This take failed." }));
  } else {
    const waiting = job.kind === "movie" ? "Waiting for the cutting room…" : "Waiting for the camera…";
    const working = job.kind === "movie" ? "Cutting" : sound ? "Recording" : "Rolling";
    const label = job.status === "queued" ? waiting : `${working}… ${Math.round(job.progress * 100)}%`;
    const bar = el("div", { className: "bar" });
    bar.style.width = `${job.progress * 100}%`;
    stage.append(el("div", { className: "status", textContent: label }), bar);
  }

  const info = [`Take ${number}`, job.model_name];
  if (job.aspect) info.push(job.aspect);
  if (job.kind === "movie") info.push(`${job.clips.length} take${job.clips.length === 1 ? "" : "s"}`);
  if (job.seconds) info.push(`${job.seconds} s`);
  if (job.voice) info.push(job.voice, `pace ${job.speed}×`);
  if (job.lyrics) info.push("with lyrics");
  if (job.bpm) info.push(`cut to ${job.bpm} BPM`);
  if (job.kind === "movie" && job.transition && job.transition !== "cut") info.push(transitionName(job.transition) || "transitions");
  if (job.kind === "movie" && job.look && job.look !== "none") info.push(`${job.look_name || lookName(job.look) || "a removed"} look`);
  if (job.lufs != null) info.push(`${job.lufs} LUFS`, `peak ${job.true_peak} dBTP`);
  const captioned = job.kind === "movie" && job.captions && job.captions.lines && job.captions.lines.length > 0;
  if (captioned) info.push(`${job.captions.style === "karaoke" ? "karaoke " : ""}captions`);
  if (job.kind === "movie" && job.voice_file) info.push("voiceover");
  if (job.kind === "movie" && job.music_file) info.push("soundtrack");
  if (job.start_take) info.push("from start frame");
  if (job.seed !== undefined && job.kind !== "voice") info.push(`seed ${job.seed}`);
  if (job.elapsed) info.push(`${job.elapsed} s render`);

  const tools = el("div", { className: "tools" });
  const button = (text, onclick) => tools.append(el("button", { type: "button", textContent: text, onclick }));
  if (done && job.media === "image") button("Animate", () => animate(job));
  if (done && (job.media === "video" || job.media === "animation") && job.kind !== "movie") {
    button("Continue", () => continueFromVideo(job));   // the last frame becomes the start of the next shot
  }
  if (done && !sound) button("Add to movie", () => { state.cut.clips.push(job.id); renderCut(); });
  if (done && job.kind === "voice") button("Use as voiceover", () => { state.cut.voice = job.id; renderCut(); });
  if (done && job.kind === "music") button("Use as soundtrack", () => { state.cut.music = job.id; renderCut(); });
  if (done && job.media === "audio" && !job.mastered_from) {
    // One press: the vocal chain for a voice, a streaming master for music.
    button(job.kind === "voice" ? "Master vocal" : "Master", () => masterTake(job, job.kind === "voice" ? "vocal" : "music"));
  }
  if (src && done) tools.append(el("a", { href: src, download: job.file, textContent: "Download" }));
  if (done && captioned) {
    // The same lines as files, for a player or a site that shows captions of its own.
    for (const kind of ["srt", "lrc"]) {
      tools.append(el("a", { href: `/api/jobs/${job.id}/captions.${kind}`, download: `${job.id}.${kind}`, textContent: `Download .${kind}` }));
    }
  }
  if (!job.uploaded && !job.masked) button("Reuse", () => reuseTake(job));
  if (job.status !== "running") button(job.status === "queued" ? "Cancel" : "Delete", async () => {
    let result;
    try { result = await api(`/api/jobs/${job.id}`, { method: "DELETE" }); } catch (e) { return showError(e.message); }
    state.jobs.delete(job.id);
    renderControls();
    renderCut();
    renderTakes();
    if (job.battle) loadArena();
    if (result.undo) showToast(`Take ${number} deleted.`, () => undoDelete(job));
  });

  const meta = el("div", { className: "meta" }, el("p", { textContent: job.prompt }));
  if (job.context) meta.append(el("p", { className: "ctx", textContent: `Context: ${job.context}` }));
  if (done && job.placeholder) meta.append(el("span", { className: "tag", textContent: "Placeholder, not model output" }));
  if (job.note) meta.append(el("p", { className: "note", textContent: job.note }));
  meta.append(el("div", { className: "info", textContent: info.join(" · ") }), tools);
  return el("article", { className: "take" }, stage, meta);
}

const shown = (job) => state.show === "all" || job.kind === state.show
  || (state.show === "sound" && (job.kind === "music" || job.kind === "voice"));

let lastSignature = "";
function renderTakes() {
  const jobs = [...state.jobs.values()].sort((a, b) => b.created - a.created);
  // Skip the rebuild when nothing changed, so playing media is not reset by polling.
  const signature = state.show + "#" + jobs.map((j) => `${j.id}:${j.status}:${j.progress}`).join("|");
  if (signature === lastSignature) return;
  lastSignature = signature;
  const cards = [];
  jobs.forEach((job, i) => { if (shown(job)) cards.push(takeCard(job, jobs.length - i)); });
  $("takes").replaceChildren(...cards);
  $("empty").hidden = cards.length > 0;
  $("empty").textContent = jobs.length
    ? "Nothing of that kind in the reel yet."
    : "No takes yet. Describe a scene and call “Action!”";
  $("filter").hidden = jobs.length === 0;
  const waiting = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  $("count-label").textContent = jobs.length
    ? `${jobs.length} take${jobs.length === 1 ? "" : "s"}${waiting ? ` · ${waiting} in the queue` : ""}`
    : "";
}

// Puts a take's settings back in the form, as they were chosen. Only values the form still offers are set.
function setOption(select, value) {
  if (value != null && [...select.options].some((o) => o.value === String(value))) select.value = String(value);
}

function reuseTake(job) {
  cancelDictation();
  if (job.kind === "movie") {
    const idOf = (file) => file && [...state.jobs.values()].find((j) => j.file === file && isDone(j.id))?.id || null;
    state.cut = {
      clips: (job.clips || []).map((c) => c.id).filter(isDone),
      voice: idOf(job.voice_file), music: idOf(job.music_file),
      volume: job.music_volume ?? state.cut.volume,
      timing: Object.fromEntries((job.clips || []).map((c) => [c.id, { hold: c.hold, start: c.start, length: c.length }])),
    };
    $("cutTitle").value = job.title || "";
    $("cutTitleCard").checked = Boolean(job.title_card);
    $("cutCredits").value = job.credits || "";
    // The sound finish comes back for the tracks this film had. A row it did not use keeps what it shows.
    if (job.voice_file && job.music_file) {
      $("cutDuck").checked = job.duck > 0;
      if (job.duck > 0) $("cutDuckAmount").value = job.duck;
    }
    if (job.voice_file) $("cutVoiceStart").value = job.voice_start ?? "";
    if (job.music_file) {
      $("cutFadeIn").value = job.fade_in || "";
      $("cutFadeOut").value = job.fade_out || "";
    }
    $("cutMute").checked = Boolean(job.mute_clips);
    setOption($("cutLoudness"), job.loudness || "off");
    // The picture finish. A look that was removed since, or a transition this studio no longer offers,
    // is not in its list. The box then goes back to plain, and the page says so: left as it was, the
    // re-cut would quietly take whatever was chosen for another film.
    const gone = [];
    const restore = (select, value, plain, what) => {
      const has = [...select.options].some((o) => o.value === String(value));
      select.value = has ? String(value) : plain;
      if (!has) gone.push(what);
    };
    restore($("cutTransition"), job.transition || "cut", "cut", "transition");
    $("cutOverlapField").hidden = $("cutTransition").value === "cut";
    if (job.transition_seconds) $("cutOverlap").value = job.transition_seconds;
    $("cutFilmFadeIn").value = job.film_fade_in || "";
    $("cutFilmFadeOut").value = job.film_fade_out || "";
    restore($("cutLook"), job.look || "none", "none", "look");
    showLookChoice();
    restoreCaptions(job, state.cut);
    renderCut();
    showError(!gone.length ? "" : gone.length > 1
      ? "This film's transition and look are no longer in the studio, so they are set to plain here."
      : `This film's ${gone[0]} is no longer in the studio, so it is set to plain here.`);
    $("cut").scrollIntoView({ behavior: "smooth", block: "nearest" });
    return;
  }
  state.kind = job.kind; state.model = job.model;
  state.start = job.start_take && state.jobs.has(job.start_take) ? job.start_take : null;
  state.directions = new Set(job.directions || []);
  renderControls();
  $("prompt").value = job.scene || job.prompt;
  $("context").value = job.context || "";
  updateContextCount();
  $("negative").value = job.negative_prompt || "";
  if (job.seed !== undefined) $("seed").value = job.seed;
  if (VISUAL.has(job.kind)) {
    setOption($("look"), job.look || "");
    setOption($("aspect"), job.aspect);
    if (job.kind === "video") setOption($("seconds"), Math.round(job.seconds));
  }
  if (job.kind === "music") {
    $("lyrics").value = job.lyrics || "";
    setOption($("musicSeconds"), Math.round(job.seconds));
  }
  if (job.kind === "voice") { setOption($("voice"), job.voice); setOption($("speed"), String(job.speed)); }
  renderChips();
  $("prompt").focus();
}

async function continueFromVideo(job) {
  showError("");
  try {
    const picture = await postJson(`/api/jobs/${job.id}/last-frame`, {});
    state.jobs.set(picture.id, picture);
    renderTakes();
    animate(picture);
  } catch (e) {
    showError(e.message);
  }
}

// The beat maker: a built-in drum and bass sequencer. Picking a style sets its usual tempo.
function setupBeatMaker() {
  const styles = state.config.beat_styles;
  fillSelect($("beatStyle"), styles.map((b) => [b.id, b.name]));
  fillSelect($("beatBars"), [2, 4, 8, 16].map((n) => [n, `${n} bars`]));
  $("beatBars").value = "4";
  const VOICE_NAMES = { open: "open hat" };
  let rows = {};          // the pattern on the grid, one sixteen-character row per sound
  let edited = false;     // only a pattern the person changed is sent; otherwise the style plays as written
  const drawGrid = () => {
    $("beatGrid").replaceChildren(...state.config.beat_voices.map((voice) => {
      const name = VOICE_NAMES[voice] || voice;
      const steps = [...rows[voice]].map((mark, i) => {
        const step = el("button", { type: "button", className: "step" });
        step.setAttribute("aria-pressed", String(mark !== "."));
        step.setAttribute("aria-label", `${name}, step ${i + 1}`);
        step.onclick = () => {
          const on = rows[voice][i] === ".";
          rows[voice] = rows[voice].slice(0, i) + (on ? "x" : ".") + rows[voice].slice(i + 1);
          step.setAttribute("aria-pressed", String(on));
          edited = true;
        };
        return step;
      });
      return el("div", { className: "beat-row" }, el("span", { textContent: name }), ...steps);
    }));
  };
  const useStyle = () => {
    const style = styles.find((b) => b.id === $("beatStyle").value);
    $("beatBpm").value = style.bpm;
    rows = { ...style.rows };
    edited = false;
    drawGrid();
  };
  $("beatStyle").onchange = useStyle;
  $("beatReset").onclick = useStyle;
  useStyle();
  $("beatGo").onclick = async () => {
    showError("");
    $("beatGo").disabled = true;
    try {
      const request = { style: $("beatStyle").value, bpm: $("beatBpm").value, bars: $("beatBars").value };
      if (edited) request.pattern = rows;
      const beat = await postJson("/api/beat", request);
      state.jobs.set(beat.id, beat);
      renderTakes();
    } catch (e) {
      showError(e.message);
    } finally {
      $("beatGo").disabled = false;
    }
  };
}

async function masterTake(job, preset) {
  showError("");
  try {
    const mastered = await postJson(`/api/jobs/${job.id}/master`, { preset });
    state.jobs.set(mastered.id, mastered);
    renderTakes();
  } catch (e) {
    showError(e.message);
  }
}

async function undoDelete(job) {
  showError("");
  hideToast();
  try {
    const restored = await api(`/api/jobs/${job.id}/restore`, { method: "POST" });
    state.jobs.set(restored.id, restored);
    renderControls();
    renderCut();
    renderTakes();
    if (restored.battle) loadArena();
  } catch (e) {
    showError(e.message);
  }
}

let toastTimer = null;
function hideToast() {
  clearTimeout(toastTimer);
  $("toast").hidden = true;
}
function showToast(text, undo) {
  $("toastText").textContent = text;
  $("toastUndo").onclick = undo;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(hideToast, 10000);
}

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

async function poll() {
  const active = [...state.jobs.values()].some((j) => j.status === "queued" || j.status === "running");
  if (active) {
    try {
      const { jobs } = await api("/api/jobs");
      state.jobs = new Map(jobs.map((j) => [j.id, j]));
      renderTakes();
      renderArena();
    } catch { /* server briefly unreachable; try again on the next tick */ }
  }
  setTimeout(poll, 1000);
}

$("slate").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");
  if (dictation && state.kind !== "voice") return showError("Press Stop first, so the last words reach the context box.");
  const text = $("prompt").value.trim();
  if (!text) return showError(`Write a ${WORDING[state.kind][0].toLowerCase()} first.`);
  const model = currentModel();
  const visual = VISUAL.has(state.kind);
  const body = { model: state.model, prompt: text };
  if (visual) {
    body.prompt = [text, $("look").value, ...state.directions].filter(Boolean).join(", ");
    body.scene = text;                       // kept apart so Reuse can restore the settings, not the joined text
    body.look = $("look").value;
    body.directions = [...state.directions];
    body.aspect = $("aspect").value;
    body.negative_prompt = model.supports_negative ? $("negative").value : "";
    body.seconds = $("seconds").value;
    body.count = state.kind === "image" ? $("count").value : 1;
    body.start_take = state.kind === "video" && model.supports_start_image ? state.start : null;
  }
  if (state.kind === "music") { body.lyrics = $("lyrics").value; body.seconds = $("musicSeconds").value; }
  if (state.kind === "voice") { body.voice = $("voice").value; body.speed = $("speed").value; }
  if (state.kind !== "voice") body.context = $("context").value.trim();
  if (state.kind !== "voice") body.seed = $("seed").value;

  const battle = visual && $("battle").checked;
  if (battle) body.kind = state.kind;
  $("action").disabled = true;
  try {
    const { jobs } = await postJson(battle ? "/api/battle" : "/api/generate", body);
    jobs.forEach((j) => state.jobs.set(j.id, j));
    renderTakes();
    if (battle) await loadArena();
  } catch (e) {
    showError(e.message);
  } finally {
    $("action").disabled = false;
  }
});

for (const id of ["prompt", "context"]) {
  $(id).addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("slate").requestSubmit();
  });
}

$("startUpload").addEventListener("change", async () => {
  const file = $("startUpload").files[0];
  $("startUpload").value = "";
  if (!file) return;
  showError("");
  const form = new FormData();
  form.append("image", file);
  try {
    const job = await api("/api/upload", { method: "POST", body: form });
    state.jobs.set(job.id, job);
    state.start = job.id;
    renderControls();
    renderTakes();
  } catch (e) {
    showError(e.message);
  }
});
$("startClear").onclick = () => { state.start = null; renderControls(); };

/* ---------- Add your own ---------- */

// The line under the button: `text` says what happened, and `problems` follows it in the colour for
// things that went wrong. The line is hidden while there is nothing to say.
function setOwnStatus(text, problems = "") {
  const parts = [];
  if (text) parts.push(problems ? `${text} ` : text);
  if (problems) parts.push(el("span", { className: "problem", textContent: problems }));
  $("ownStatus").replaceChildren(...parts);
  $("ownStatus").hidden = parts.length === 0;
}

// Which upload field a file goes in. This is only the browser's guess from the file's name. The server
// looks inside the file and has the last word, so an unknown type is sent as video and sorted out there.
function ownField(file) {
  if (file.type.startsWith("image/")) return "image";
  return file.type.startsWith("audio/") ? "audio" : "video";
}

// Sends the chosen files one at a time, so the status line can say which one the studio is working on.
async function addOwn(files) {
  const limits = state.config.upload;
  const added = [];
  const problems = [];
  $("ownPick").disabled = true;
  for (const [i, file] of files.entries()) {
    const field = ownField(file);
    const most = field === "image" ? limits.picture_bytes : limits.media_bytes;
    if (file.size > most) {      // said here, so a file that is too large is never sent
      const what = field === "image" ? "Pictures" : "Sound and video files";
      problems.push(`${file.name} was not added. ${what} are limited to ${Math.floor(most / 1048576)} MB.`);
      continue;
    }
    const which = files.length > 1 ? `${i + 1} of ${files.length}: ` : "";
    setOwnStatus(`Adding ${which}${file.name}. The studio makes its own copy, so a long file takes a while.`);
    const form = new FormData();
    form.append(field, file);
    if ($("ownSpeech").checked) form.append("speech", "1");
    try {
      const job = await api("/api/upload", { method: "POST", body: form });
      state.jobs.set(job.id, job);
      // A new take must not land out of sight behind the reel's filter.
      if (!shown(job)) document.querySelector('#filter button[data-show="all"]').click();
      renderTakes();
      added.push(file.name);
    } catch (e) {
      const why = e instanceof TypeError ? "The studio server could not be reached." : e.message;
      problems.push(`${file.name} was not added. ${why}`);
    }
  }
  $("ownPick").disabled = false;
  const done = added.length > 1 ? `Added ${added.length} files to the reel.` : added.length ? `Added ${added[0]} to the reel.` : "";
  setOwnStatus(done, problems.join(" "));
}

$("ownPick").onclick = () => $("ownFile").click();
$("ownFile").addEventListener("change", () => {
  const files = [...$("ownFile").files];
  $("ownFile").value = "";       // so the same file can be chosen again
  if (files.length) addOwn(files);
});

document.querySelectorAll(".seg button").forEach((b) => {
  b.onclick = () => { state.kind = b.dataset.kind; renderControls(); };
});
document.querySelectorAll("#filter button").forEach((b) => {
  b.onclick = () => {
    state.show = b.dataset.show;
    document.querySelectorAll("#filter button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderTakes();
  };
});
$("seconds").addEventListener("change", () => { $("seconds").dataset.touched = "1"; });
$("battle").addEventListener("change", renderControls);
$("viewer").addEventListener("click", (event) => { if (event.target === $("viewer")) $("viewer").close(); });

(async function start() {
  try {
    state.config = await api("/api/config");
    const { jobs } = await api("/api/jobs");
    state.jobs = new Map(jobs.map((j) => [j.id, j]));
  } catch (e) {
    return showError(`Could not reach the studio server: ${e.message}`);
  }
  $("engine").textContent = state.config.ready.visual ? "Local GPU engine" : "Preview engine";
  if (state.config.engine_note) {
    $("notice").textContent = state.config.engine_note;
    $("notice").hidden = false;
  }
  fillSelect($("count"), Array.from({ length: state.config.max_batch }, (_, i) => [i + 1, String(i + 1)]));
  fillSelect($("look"), LOOKS);
  fillSelect($("musicSeconds"), [15, 30, 60, 90, 120].map((s) => [s, s < 60 ? `${s} s` : `${s / 60} min`]));
  $("musicSeconds").value = "30";
  fillSelect($("speed"), [["0.8", "Slower"], ["1", "Normal"], ["1.2", "Faster"]]);
  $("speed").value = "1";
  renderChips();
  setupSpeech();
  setupBeatMaker();
  setupPictureFinish();
  setupCaptions();
  updateContextCount();
  renderControls();
  renderCut();
  renderTakes();
  await loadArena();
  poll();
})();
