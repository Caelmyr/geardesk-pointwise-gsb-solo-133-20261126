"use strict";

const $ = (id) => document.getElementById(id);
const S = {
  assets: [], groups: [], tools: [], asset: null, tool: null, setup: null,
  result: null, inputs: null, entry: null, reading: [], marker: null, cropStart: null, cropEnd: null,
  generation: 0, request: 0, proofURL: "", dossierURL: "", pdfURL: "",
};
const paint = {mint:"#8ce2c8", amber:"#ffd078", violet:"#d9c4f9", ghost:"#e9ece0a0", coral:"#ff9a86", sky:"#8fc7ff"};
const scalar = (value) => value === null || value === undefined ? "—" :
  typeof value === "object" ? JSON.stringify(value) : String(value);

function node(tag, label, style) {
  const element = document.createElement(tag);
  if (label !== undefined) element.textContent = label;
  if (style) element.className = style;
  return element;
}
function button(label, style, callback) {
  const element = node("button", label, style);
  element.type = "button";
  element.addEventListener("click", callback);
  return element;
}
function api(path, init = {}) {
  const request = {...init};
  if (init.body && !(init.body instanceof FormData)) {
    request.headers = {"Content-Type":"application/json"};
    request.body = JSON.stringify(init.body);
  }
  return fetch("/api" + path, request).then(async (response) => {
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || "The workbench could not complete this operation.");
    }
    if (init.blob) return response.blob();
    if (response.status === 204) return null;
    return response.json();
  });
}
function path(suffix = "") {
  return "/assets/" + S.asset.id + suffix;
}
function status(label, detail = "", failed = false) {
  $("read-state").textContent = label;
  $("read-state").classList.toggle("error", failed);
  $("status-message").textContent = detail;
  $("status-message").classList.toggle("error", failed);
}
function failed(error) {
  status("Check settings", error.message, true);
}
function chooseField(field, value) {
  let input;
  if (field.mode === "select" || field.mode === "asset") {
    input = node("select");
    if (field.mode === "asset") {
      input.append(new Option("Choose original", ""));
      for (const asset of S.assets.filter((item) => item.id !== S.asset.id)) {
        input.append(new Option(asset.title, asset.id));
      }
    } else {
      for (const choice of field.choices) input.append(new Option(choice, choice));
    }
    input.value = value ?? "";
  } else {
    input = node("input");
    input.type = "number";
    input.step = field.step ?? "any";
    input.value = value ?? "";
  }
  input.dataset.option = field.key;
  return input;
}
function renderLibrary() {
  $("asset-total").textContent = S.assets.length;
  const target = $("asset-list");
  target.replaceChildren();
  for (const item of S.assets) {
    const row = button("", "asset-button", () => switchAsset(item).catch(failed));
    row.setAttribute("aria-current", String(item.id === S.asset?.id));
    row.title = item.title;
    const small = node("img");
    small.loading = "lazy";
    small.src = "/api/assets/" + item.id + "/preview?scale=0.1";
    small.alt = "";
    row.append(small, node("span", item.title, "asset-label"));
    target.append(row);
  }
}
function renderNavigation() {
  const root = $("tool-list");
  const opened = new Set([...root.querySelectorAll("details[open]")].map((element) => element.dataset.group));
  root.replaceChildren();
  for (const group of S.groups) {
    const details = node("details", undefined, "nav-group");
    details.dataset.group = group.id;
    details.open = opened.has(group.id) || S.tool?.group === group.id;
    details.append(node("summary", group.title));
    const list = node("section");
    for (const item of S.tools.filter((tool) => tool.group === group.id)) {
      const choose = button(item.name, "", () => switchTool(item.id).catch(failed));
      choose.setAttribute("aria-current", String(item.id === S.tool?.id));
      choose.dataset.tool = item.id;
      list.append(choose);
    }
    details.append(list);
    root.append(details);
  }
}
function setToolFields(override = {}) {
  const group = S.groups.find((item) => item.id === S.tool.group);
  $("tool-group").textContent = group.title;
  $("tool-title").textContent = S.tool.name;
  $("tool-description").textContent = S.tool.help;
  const options = S.asset.metadata?.tool_options?.[S.tool.id] || {};
  const target = $("tool-fields");
  target.replaceChildren();
  for (const field of S.tool.fields) {
    const label = node("label", field.label, field.mode === "asset" ? "wide" : "");
    const control = chooseField(field, override[field.key] ?? options[field.key] ?? field.default);
    label.append(control);
    if (field.note) label.append(node("small", field.note));
    target.append(label);
  }
}

const RULER_PICK_MODES = [
  ["ruler-zero", "Point zero line"],
  ["ruler-direction", "Direction point"],
  ["ruler-work", "Near-workpiece group"],
];
function renderRulerPanel() {
  const root = $("ruler-panel");
  if (!root) return;
  if (S.tool?.id !== "caliper") {
    root.hidden = true;
    root.replaceChildren();
    return;
  }
  root.hidden = false;
  root.replaceChildren();
  const ruler = S.setup?.ruler || {};
  const info = S.result?.payload?.ruler || null;
  const adopted = ruler.adopt || info?.adopted || "manual";

  const picker = node("div", undefined, "ruler-picker");
  for (const [mode, label] of RULER_PICK_MODES) {
    const pick = button(label, "quiet ruler-pick" + ($("mark-mode").value === mode ? " active" : ""), () => {
      $("mark-mode").value = mode;
      $("stage").focus();
      setStatusHint(mode);
      renderRulerPanel();
    });
    pick.setAttribute("aria-pressed", String($("mark-mode").value === mode));
    picker.append(pick);
  }
  root.append(picker);

  const where = node("p", undefined, "ruler-hint");
  if (ruler.zero) {
    where.textContent = `Zero anchored at original (${ruler.zero.x}, ${ruler.zero.y}). `
      + "Set mm per division and long-every in the fields, then Find tick marks.";
  } else {
    where.textContent = "Choose “Point zero line” and click the zero engraved tick. "
      + "The ruler direction follows Scale A→B, or mark a direction point.";
  }
  root.append(where);

  const actions = node("div", undefined, "ruler-actions");
  if (!ruler.zero && S.setup?.scale?.a) {
    actions.append(button("Use Scale A as zero", "secondary", () => {
      saveParameter((item) => { if (item.scale?.a) setAt(item, "ruler.zero", {x: item.scale.a.x, y: item.scale.a.y}); });
      renderRulerPanel();
      return runReading().then(renderRulerPanel).catch(failed);
    }));
  }
  actions.append(button("Find tick marks", ruler.zero ? "secondary" : "quiet",
    () => runReading().then(renderRulerPanel).catch(failed)));
  root.append(actions);

  if (info?.counts) {
    const chips = node("div", undefined, "ruler-chips");
    const c = info.counts;
    for (const [label, value, tone] of [
      ["True marks", c.visible, "mint"], ["Inferred / covered", c.inferred, "amber"],
      ["Unnumbered scratches", c.rejected, "coral"], ["Reliable", c.reliable, "sky"]]) {
      chips.append(node("span", `${value} ${label}`, "ruler-chip " + tone));
    }
    root.append(chips);
    if (info.verification?.message) root.append(node("p", info.verification.message, "ruler-verify"));
  }

  const cards = node("div", undefined, "scale-cards");
  cards.append(manualScaleCard(adopted));
  if (info?.global) cards.append(scaleProposalCard("global", info.global, adopted));
  if (info?.local) cards.append(scaleProposalCard("local", info.local, adopted));
  root.append(cards);

  if (adopted === "local" || adopted === "global") {
    const go = button("Continue to Cross-section intensity →", "primary ruler-continue",
      () => switchTool("section").then(() => { $("mark-mode").value = "start"; }).catch(failed));
    root.append(go);
    root.append(node("p", adopted === "local"
      ? "On Cross-section intensity, Distance mm is filled only inside the local true-mark span; beyond it Distance px remains."
      : "On Cross-section intensity, the full-ruler ratio converts the whole line.", "ruler-hint"));
  }
}
function setStatusHint(mode) {
  const hints = {
    "ruler-zero": "Click the zero engraved line.",
    "ruler-direction": "Click a point towards increasing division numbers.",
    "ruler-work": "Click near the workpiece whose local scale matters.",
  };
  if (hints[mode]) $("last-point").textContent = hints[mode];
}
function manualScaleCard(adopted) {
  const scale = S.setup?.scale || {};
  const ratio = scale.mm_per_px ?? scale.mm_per_pixel;
  const card = node("div", undefined, "scale-card manual" + (adopted === "manual" ? " adopted" : ""));
  card.append(node("h4", undefined, "Manual two-point ruler"));
  card.append(node("p", ratio ? `${scalar(ratio, 6)} mm/px · ${scale.distance_mm} mm` : "No reference distance set", "scale-value"));
  card.append(node("small", "The original Scale A/B calibration, kept unchanged."));
  if (adopted === "manual") card.append(node("strong", "✓ In use", "adopt-state"));
  else card.append(button("Use manual ruler", "quiet", () => adoptRuler("manual", null).catch(failed)));
  return card;
}
function scaleProposalCard(kind, proposal, adopted) {
  const card = node("div", undefined, "scale-card " + kind + (adopted === kind ? " adopted" : ""));
  card.append(node("h4", proposal.name || kind));
  card.append(node("p", `${scalar(proposal.mm_per_pixel, 6)} mm/px`, "scale-value"));
  const detail = kind === "global"
    ? `Farthest reliable marks ${proposal.first_index} ↔ ${proposal.last_index} · ${proposal.span_mm} mm`
    : `True marks ${proposal.k_min}–${proposal.k_max} near the work · ${proposal.mark_count} lines`;
  card.append(node("small", detail));
  if (adopted === kind) card.append(node("strong", "✓ Adopted", "adopt-state"));
  else card.append(button("Adopt " + (kind === "global" ? "full-ruler" : "local") + " scale",
    "secondary", () => adoptRuler(kind, proposal.calibration).catch(failed)));
  return card;
}
async function adoptRuler(kind, calibration) {
  const inputs = currentInputs();
  const setup = inputs.setup;
  setup.ruler = setup.ruler || {zero: null, direction: null, work: null};
  setup.ruler.adopt = kind;
  if (kind === "manual") setup.ruler.calibration = null;
  else setup.ruler.calibration = calibration;
  S.setup = setup;
  setSetupFields();
  renderRulerPanel();
  const saved = await api(path("/setup"), {method: "PUT", body: S.setup});
  S.setup = saved;
  setSetupFields();
  await runReading();
  renderRulerPanel();
}
function coordOptions() {
  return [
    ["Inspection crop", [["box.x","Left"],["box.y","Top"],["box.width","Width"],["box.height","Height"]]],
    ["Wheel marks", [["center.x","Shaft X"],["center.y","Shaft Y"],["mate.x","Mate X"],["mate.y","Mate Y"],
      ["inner","Inner radius"],["outer","Outer radius"],["radius_mate","Mate radius"],["phase","Index angle"]]],
    ["Section ends", [["start.x","Section A X"],["start.y","Section A Y"],["end.x","Section B X"],["end.y","Section B Y"]]],
    ["Ruler ticks", [["ruler.zero.x","Ruler zero X"],["ruler.zero.y","Ruler zero Y"],
      ["ruler.direction.x","Direction X"],["ruler.direction.y","Direction Y"],
      ["ruler.work.x","Near-work X"],["ruler.work.y","Near-work Y"]]],
    ["Scale reference", [["scale.a.x","Scale A X"],["scale.a.y","Scale A Y"],["scale.b.x","Scale B X"],["scale.b.y","Scale B Y"],["scale.distance_mm","Known distance (mm)"]]],
  ];
}
function objectAt(object, key) {
  return key.split(".").reduce((entry, name) => (entry == null ? undefined : entry[name]), object);
}
function setAt(object, key, value) {
  const parts = key.split(".");
  const name = parts.pop();
  const entry = parts.reduce((source, part) => {
    if (source[part] == null || typeof source[part] !== "object") source[part] = {};
    return source[part];
  }, object);
  entry[name] = value;
}
function setSetupFields() {
  const root = $("setup-fields");
  root.replaceChildren();
  for (const [name, controls] of coordOptions()) {
    const set = node("fieldset", undefined, "coords");
    set.append(node("legend", name));
    for (const [key, title] of controls) {
      const label = node("label", title);
      const input = node("input");
      input.type = "number";
      input.step = "any";
      input.dataset.coord = key;
      input.value = objectAt(S.setup, key);
      label.append(input);
      set.append(label);
    }
    root.append(set);
  }
}
function currentInputs() {
  const setup = structuredClone(S.setup);
  for (const control of $("setup-fields").querySelectorAll("[data-coord]")) {
    setAt(setup, control.dataset.coord, control.value === "" ? null : Number(control.value));
  }
  const options = {};
  for (const control of $("tool-fields").querySelectorAll("[data-option]")) {
    if (control.value !== "") options[control.dataset.option] = control.type === "number" ? Number(control.value) : control.value;
  }
  return {setup, options};
}
function refreshImage() {
  if (!S.asset) return;
  const qs = new URLSearchParams({tone:$("view-tone").value, orientation:$("view-rotation").value, scale:"1"});
  $("asset-image").src = "/api" + path("/preview") + "?" + qs;
}
function switchAssetLabels() {
  const asset = S.asset;
  $("asset-title").textContent = asset.title;
  $("asset-area").textContent = asset.metadata?.tag || "Uploaded original";
  $("asset-description").textContent = asset.metadata?.issue || asset.filename;
  $("asset-size").textContent = asset.width + " × " + asset.height + " px · " + asset.id.slice(0, 8);
  $("sample-state").hidden = !asset.metadata?.simulated;
  $("original-hint").textContent = asset.format + " · " + asset.mode;
  $("original-download").href = "/api" + path("/original");
  $("original-download").hidden = false;
}
async function switchAsset(selected) {
  const ticket = ++S.generation;
  status("Opening");
  S.asset = selected;
  S.marker = null;
  S.cropStart = null;
  S.cropEnd = null;
  const view = await api(path());
  if (ticket !== S.generation) return;
  S.asset = view.asset;
  S.setup = view.setup;
  S.result = null;
  S.inputs = null;
  S.entry = null;
  renderLibrary();
  switchAssetLabels();
  setSetupFields();
  refreshImage();
  await switchTool(view.asset.metadata?.primary_tool || "outline");
}
async function switchTool(id) {
  const match = S.tools.find((item) => item.id === id);
  if (!match || !S.asset) return;
  const ticket = ++S.generation;
  S.tool = match;
  S.entry = null;
  S.result = null;
  S.inputs = null;
  S.marker = null;
  $("record-title").value = "";
  $("record-note").value = "";
  $("record-list").replaceChildren();
  resetProof();
  clearResult();
  resetProbe();
  renderNavigation();
  setToolFields();
  composeOutputs();
  renderEntry();
  renderRulerPanel();
  await Promise.all([runReading(ticket), loadReadings(ticket)]);
}
function clearResult() {
  $("measurement-heading").textContent = S.tool?.name || "Measurement";
  $("metrics").replaceChildren();
  $("notices").replaceChildren();
  $("traces-card").hidden = true;
  $("table-card").hidden = true;
  $("result-table").replaceChildren();
  drawOverlay();
}
async function runReading(ticket = S.generation) {
  if (!S.tool || !S.asset) return;
  const request = ++S.request;
  const inputs = currentInputs();
  const entry = S.entry;
  status("Measuring");
  $("run-reading").disabled = true;
  try {
    const document = await api(path("/read/" + S.tool.id), {method:"POST", body:inputs});
    if (ticket !== S.generation || request !== S.request) return;
    S.entry = null;
    displayDocument(document);
    status("Measured");
    renderEntry();
  } catch (error) {
    if (ticket === S.generation && request === S.request) {
      if (!entry) clearResult();
      failed(error);
    }
  } finally {
    if (ticket === S.generation && request === S.request) $("run-reading").disabled = false;
  }
}
function displayDocument(result) {
  S.result = result.result;
  S.inputs = result.input;
  renderResult();
}
function renderResult() {
  const data = S.result;
  if (!data) return clearResult();
  $("measurement-heading").textContent = data.heading;
  $("metrics").replaceChildren();
  for (const item of data.metrics) {
    const card = node("div", undefined, "metric " + (item.tone || ""));
    card.append(node("small", item.label), node("strong", scalar(item.value)), node("em", item.unit || ""));
    $("metrics").append(card);
  }
  $("notices").replaceChildren(...data.notices.map((entry) => node("p", entry.message, "notice " + entry.tone)));
  const tracePicker = $("trace-picker");
  tracePicker.replaceChildren(...data.traces.map((entry, index) => new Option(entry.title, index)));
  $("traces-card").hidden = data.traces.length === 0;
  requestAnimationFrame(drawGraph);
  $("table-card").hidden = data.rows.length === 0;
  $("row-count").textContent = data.rows.length + " rows";
  $("result-table").replaceChildren(makeTable(data.rows, true));
  drawOverlay();
  renderRulerPanel();
}
function makeTable(rows, probeCoordinates = false) {
  if (!rows.length) return node("p", "No readings to show.");
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const table = node("table");
  const head = node("thead");
  const title = node("tr");
  for (const key of keys) title.append(node("th", key));
  head.append(title);
  const body = node("tbody");
  for (const row of rows) {
    const tr = node("tr");
    for (const key of keys) tr.append(node("td", scalar(row[key])));
    const open = (row["Original X"] ?? row["Original x"] ?? row["Primary X"]);
    const across = (row["Original Y"] ?? row["Original y"] ?? row["Primary Y"]);
    if (probeCoordinates && Number.isFinite(open) && Number.isFinite(across)) {
      tr.dataset.coordinate = "1";
      tr.title = "Probe this original position";
      tr.addEventListener("click", () => probe({x:open, y:across}).catch(failed));
    }
    body.append(tr);
  }
  table.append(head, body);
  return table;
}
function projected(x, y) {
  const mode = $("view-rotation").value;
  return [
    mode === "mirror" || mode === "rotate" ? S.asset.width - 1 - x : x,
    mode === "flip" || mode === "rotate" ? S.asset.height - 1 - y : y,
  ];
}
function drawOverlay() {
  if (!S.asset) return;
  const canvas = $("overlay");
  const size = $("stage").getBoundingClientRect();
  if (!size.width || !size.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(size.width * dpr);
  canvas.height = Math.round(size.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(canvas.width / S.asset.width, canvas.height / S.asset.height);
  const ratio = S.asset.width / size.width;
  ctx.font = 10 * ratio + "px monospace";
  ctx.lineWidth = 1.25 * ratio;
  function markLabel(label, a, b, color) {
    if (!label) return;
    const x = Math.max(1, a + 3 * ratio);
    const y = Math.max(12 * ratio, b - 4 * ratio);
    ctx.fillStyle = "#1b2421bf";
    ctx.fillRect(x - 2 * ratio, y - 9 * ratio, ctx.measureText(label).width + 4 * ratio, 13 * ratio);
    ctx.fillStyle = color;
    ctx.fillText(label, x, y);
  }
  function strokeBox(box, c, opaque = false) {
    const one = projected(box.x, box.y), two = projected(box.x + box.width - 1, box.y + box.height - 1);
    const x = Math.min(one[0], two[0]), y = Math.min(one[1], two[1]);
    if (!opaque) ctx.setLineDash([5 * ratio, 4 * ratio]);
    ctx.strokeRect(x, y, Math.abs(two[0] - one[0]), Math.abs(two[1] - one[1]));
    ctx.setLineDash([]);
    return [x, y];
  }
  if ($("show-guides").checked) {
    const current = S.result?.box || S.setup?.box;
    ctx.strokeStyle = "#dfd9b486";
    if (current) strokeBox(current, ctx.strokeStyle);
    const denseLabels = [];
    for (const mark of S.result?.overlays || []) {
      const color = paint[mark.tone] || paint.mint;
      ctx.strokeStyle = color;
      if (mark.kind === "point") {
        const [x,y] = projected(mark.x, mark.y);
        ctx.beginPath();
        ctx.arc(x,y,2.5 * ratio,0,2 * Math.PI);
        ctx.stroke();
        if (!mark.minor_label) markLabel(mark.label, x + ratio, y, color);
      } else if (mark.kind === "rect") {
        const [x,y] = strokeBox(mark.box,color,mark.tone !== "ghost");
        markLabel(mark.label,x,y,color);
      } else if (mark.kind === "line" && mark.points.length > 1) {
        ctx.beginPath();
        let i = 0;
        for (const [x,y] of mark.points) {
          if (i++ === 0) ctx.moveTo(...projected(x,y));
          else ctx.lineTo(...projected(x,y));
        }
        if (Array.isArray(mark.dash) && mark.dash.length) {
          ctx.setLineDash(mark.dash.map((value) => value * ratio));
        }
        ctx.stroke();
        ctx.setLineDash([]);
        if (mark.dense && mark.label) denseLabels.push(mark);
        else markLabel(mark.label,...projected(...mark.points[0]),color);
      }
    }
    // Thin integer tick labels so neighbouring numbers never overprint. Major
    // (zero / every fifth) labels win first; remaining gaps admit minor labels.
    if (denseLabels.length) {
      const gap = 27 * ratio;
      const accepted = [];
      const fits = (x, y, factor) => accepted.every((p) => Math.hypot(p[0] - x, p[1] - y) >= gap * factor);
      const drawDense = (mark, factor) => {
        const [x, y] = mark.points[0];
        if (!fits(x, y, factor)) return;
        accepted.push([x, y]);
        markLabel(mark.label, ...projected(x, y), paint[mark.tone] || paint.mint);
      };
      denseLabels.filter((m) => m.major).forEach((m) => drawDense(m, 0.8));
      denseLabels.filter((m) => !m.major).forEach((m) => drawDense(m, 0.92));
    }
  }
  if (S.cropStart && S.cropEnd) {
    ctx.strokeStyle = paint["amber"];
    strokeBox(cropFromPoints(S.cropStart, S.cropEnd), paint.amber);
  }
  if (S.marker) {
    const [x,y] = projected(S.marker.x,S.marker.y);
    ctx.strokeStyle = "#ffcd82";
    ctx.beginPath();
    ctx.moveTo(x - 8 * ratio,y);
    ctx.lineTo(x + 8 * ratio,y);
    ctx.moveTo(x,y - 8 * ratio);
    ctx.lineTo(x,y + 8 * ratio);
    ctx.stroke();
  }
}
function drawGraph() {
  if ($("traces-card").hidden || !S.result?.traces.length) return;
  const display = $("graph");
  const bounds = display.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  display.width = Math.round(bounds.width * dpr);
  display.height = Math.round(bounds.height * dpr);
  const ctx = display.getContext("2d");
  ctx.scale(dpr,dpr);
  const track = S.result.traces[Number($("trace-picker").value) || 0];
  const pts = track.points.filter(([x,y]) => Number.isFinite(x) && Number.isFinite(y));
  if (!pts.length) return;
  const [xs,ys] = [pts.map((p) => p[0]), pts.map((p) => p[1])];
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const left=49, right=Math.max(left + 20, bounds.width-16), top=13, bottom=bounds.height-22;
  ctx.font = "9px monospace";
  ctx.strokeStyle = "#deddd1";
  ctx.fillStyle = "#60716a";
  for (let i=0;i<5;i++) {
    const t=i/4, y=top+(bottom-top)*t;
    ctx.beginPath(); ctx.moveTo(left,y); ctx.lineTo(right,y); ctx.stroke();
    ctx.fillText((y1-(y1-y0)*t).toPrecision(3),1,y+3);
    const x=left+(right-left)*t;
    ctx.fillText((x0+(x1-x0)*t).toPrecision(3),x-8,bottom+14);
  }
  ctx.strokeStyle = track.tone === "amber" ? "#ad6b31" : track.tone === "violet" ? "#776a98" : "#428478";
  ctx.lineWidth = 1.45;
  ctx.beginPath();
  let open = false, previous = null;
  for (const [x,y] of track.points) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) { open=false; continue; }
    const cx=left+(right-left)*(x-x0)/(x1-x0 || 1);
    const cy=bottom-(bottom-top)*(y-y0)/(y1-y0 || 1);
    if (!open || previous > x) ctx.moveTo(cx,cy); else ctx.lineTo(cx,cy);
    open = true;
    previous = x;
  }
  ctx.stroke();
  display.setAttribute("aria-label",track.title + (track.unit ? " in " + track.unit : ""));
}
function dragCoordinate(event) {
  const rect = $("stage").getBoundingClientRect();
  const x = Math.max(0, Math.min(S.asset.width - 1,(event.clientX - rect.left) * S.asset.width / rect.width));
  const y = Math.max(0, Math.min(S.asset.height - 1,(event.clientY - rect.top) * S.asset.height / rect.height));
  const [e,n] = projected(x,y);
  return {x:Math.round(e), y:Math.round(n)};
}
function cropFromPoints(a,b) {
  return {x:Math.min(a.x,b.x),y:Math.min(a.y,b.y),width:Math.abs(a.x-b.x)+1,height:Math.abs(a.y-b.y)+1};
}
function resetProbe() {
  $("probe-help").textContent = "Click the original to inspect a point.";
  $("probe-values").replaceChildren();
  $("last-point").textContent = "Original pixel coordinates";
}
async function probe(point) {
  const ticket = S.generation;
  const live = currentInputs();
  const tool = S.tool.probe && S.result ? "/probe/" + S.tool.id : "/pixel";
  S.marker = point;
  drawOverlay();
  $("last-point").textContent = "x " + point.x + " · y " + point.y;
  const report = await api(path(tool), {
    method:"POST", body:{...(S.inputs || live), point, radius:1, observation:S.entry?.id || null},
  });
  if (ticket !== S.generation) return;
  const pixel = report.original;
  $("probe-help").textContent = "Original " + pixel.point.x + ", " + pixel.point.y;
  const data = {"RGBA": pixel.pixel ? pixel.pixel.join(" · ") : null, "Luma":pixel.luma, "Opaque pixels":pixel.support,...(report.measure || {})};
  $("probe-values").replaceChildren();
  for (const [key,value] of Object.entries(data)) {
    $("probe-values").append(node("dt",key),node("dd",scalar(value)));
  }
}
function resetProof() {
  $("proof-shell").hidden=true;
  if (S.proofURL) URL.revokeObjectURL(S.proofURL);
  S.proofURL="";
}
function composeOutputs() {
  const commands = [...S.tool.outputs, {id:"box",label:"Crop original"}];
  $("image-outputs").replaceChildren(...commands.map((output) =>
    button(output.label,"quiet",() => openProof(output).catch(failed))));
}
async function openProof(output) {
  const ticket = S.generation;
  const media = await api(path("/outputs/" + output.id), {
    method:"POST", body:{...(S.inputs || currentInputs()),tool:S.tool.id,observation:S.entry?.id || null}, blob:true,
  });
  if (ticket !== S.generation) return;
  resetProof();
  S.proofURL=URL.createObjectURL(media);
  $("proof-image").src=S.proofURL;
  $("proof-title").textContent=output.label;
  $("proof-download").href=S.proofURL;
  $("proof-download").download=output.id+".png";
  $("proof-shell").hidden=false;
  $("proof-shell").scrollIntoView({block:"nearest"});
}
async function loadReadings(ticket = S.generation) {
  const values = await api(path("/observations?tool=" + encodeURIComponent(S.tool.id)));
  if (ticket !== S.generation) return;
  S.reading=values.observations;
  renderRecords();
}
function renderRecords() {
  const root=$("record-list");
  root.replaceChildren();
  for (const entry of S.reading) {
    const item=button(entry.title,"record-item",() => restoreEntry(entry.id).catch(failed));
    item.setAttribute("aria-current",String(entry.id===S.entry?.id));
    item.append(node("span",entry.adopted ? "Adopted" : "Saved"));
    root.append(item);
  }
}
function renderEntry() {
  const item = S.entry;
  $("record-actions").hidden = !item;
  $("reading-downloads").replaceChildren();
  if (!item) return;
  $("adopt-reading").hidden = item.adopted;
  $("clear-adopted").hidden = !item.adopted;
  const actions = [["csv","Measurements CSV",""],["profiles","Profiles CSV",""],["proof","Annotated PNG",""],["zip","Evidence ZIP","?original=1"]];
  for (const [kind,label,query] of actions) {
    const link=node("a",label);
    link.href="/api/observations/"+item.id+"/outputs/"+kind+query;
    link.download="";
    $("reading-downloads").append(link);
  }
}
async function restoreEntry(id) {
  const ticket = S.generation;
  const item = await api("/observations/" + id);
  if (ticket !== S.generation) return;
  S.entry=item;
  S.setup=structuredClone(item.document.input.setup);
  setSetupFields();
  setToolFields(item.document.input.options);
  $("record-title").value=item.title;
  $("record-note").value=item.note;
  displayDocument(item.document);
  status(item.adopted ? "Adopted" : "Saved");
  resetProof();
  renderEntry();
  renderRecords();
}
async function saveReading() {
  const ticket = S.generation;
  const item = await api(path("/observations"), {method:"POST",body:{
    ...currentInputs(), tool:S.tool.id, title:$("record-title").value.trim(), note:$("record-note").value,
  }});
  if (ticket !== S.generation) return;
  await Promise.all([restoreEntry(item.id),loadReadings(ticket)]);
}
async function adoptReading(remove = false) {
  if (!S.entry) return;
  if (remove) await api(path("/adopted/" + S.tool.id),{method:"DELETE"});
  else await api("/observations/" + S.entry.id + "/adopt",{method:"PUT"});
  await Promise.all([restoreEntry(S.entry.id),loadReadings()]);
}
function openDossier() {
  const assets=$("dossier-assets");
  assets.replaceChildren();
  for (const asset of S.assets) {
    const input=node("input");
    input.type="checkbox";
    input.value=asset.id;
    input.checked = asset.id === S.asset.id;
    const label=node("label",undefined,"toggle");
    label.append(input,asset.title);
    assets.append(label);
  }
  $("dossier-result").textContent="";
  $("verify-result").replaceChildren();
  $("dossier-dialog").showModal();
}
function dossierSelection() {
  return {
    originals:[...$("dossier-assets").querySelectorAll("input:checked")].map((item) => item.value),
    title:$("dossier-title").value, adopted_only:$("dossier-adopted").checked, include_originals:$("dossier-include").checked,
  };
}
async function describeDossier() {
  const result=await api("/dossier/preview",{method:"POST",body:dossierSelection()});
  $("dossier-result").textContent=result.reading_count+" readings across "+result.original_count+" originals";
}
async function createDossier() {
  const blob=await api("/dossier/export",{method:"POST",body:dossierSelection(),blob:true});
  fileLink("dossierURL","dossier-file",blob,"geardesk-dossier.zip");
}
async function verifyDossier(file) {
  const form=new FormData();
  form.append("archive",file);
  const result=await api("/dossier/verify",{method:"POST",body:form});
  const summary=result.kind+" · "+(result.verified ? "Verified" : "Differences found");
  $("verify-result").replaceChildren(node("p",summary),makeTable(result.items.map((item) => ({
    File:item.name,Result:item.status,Bytes:item.bytes,
  }))));
}
function fileLink(key,id,content,name) {
  if (S[key]) URL.revokeObjectURL(S[key]);
  S[key]=URL.createObjectURL(content);
  const link=$(id);
  link.href=S[key];
  link.download=name;
  link.hidden=false;
}
async function openHistory() {
  const data=await api(path("/history/" + S.tool.id));
  const options=data.readings.map((item) => new Option(item.label+(item.adopted ? " (adopted)" : ""),item.id));
  $("history-a").replaceChildren(...options.map((item) => item.cloneNode(true)));
  $("history-b").replaceChildren(...options);
  $("history-a").selectedIndex=options.length > 1 ? 1 : 0;
  $("history-b").selectedIndex=0;
  $("history-note").textContent=options.length >= 2 ? "" : "Save two readings from this tool to compare them.";
  $("history-grid").replaceChildren();
  $("history-dialog").showModal();
}
async function compareHistory() {
  const result=await api("/history/compare",{method:"POST",body:{previous:$("history-a").value,current:$("history-b").value}});
  $("history-note").textContent=result.notice || "";
  $("history-grid").replaceChildren(makeTable(result.items.map((row)=>({
    Measurement:row.label,Unit:row.unit,Previous:row.before,Current:row.after,Delta:row.delta,Status:row.comparison,
  }))));
}
function saveParameter(action) {
  const current=currentInputs().setup;
  action(current);
  S.setup=current;
  setSetupFields();
  drawOverlay();
}
async function saveSetup() {
  const document=await api(path("/setup"),{method:"PUT",body:currentInputs().setup});
  S.setup=document;
  setSetupFields();
  status("Setup saved");
}
async function acceptImport(file) {
  const form=new FormData();
  form.append("original",file);
  const saved = await api("/assets",{method:"POST",body:form});
  const response=await api("/assets");
  S.assets=sortedAssets(response.assets);
  await switchAsset(saved);
}
function sortedAssets(list) {
  const order=["pair","repeat","contact","housing","chain","belt","fixture","fixtureload","rulerbench"];
  const rank=(item)=>item.metadata?.sample && order.includes(item.metadata.sample) ? order.indexOf(item.metadata.sample) : -1;
  return list.toSorted((a,b)=>rank(a)-rank(b));
}
async function initialize() {
  const [list,catalog]=await Promise.all([api("/assets"),api("/tools")]);
  S.assets=sortedAssets(list.assets);
  S.groups=catalog.groups;
  S.tools=catalog.tools;
  if (!S.assets.length) throw new Error("No originals are available. Import an image to begin.");
  await switchAsset(S.assets[0]);
}
$("settings-form").addEventListener("submit",(event)=>{event.preventDefault(); void runReading();});
$("view-tone").addEventListener("change",refreshImage);
$("view-rotation").addEventListener("change",()=>{refreshImage();drawOverlay();});
$("show-guides").addEventListener("change",drawOverlay);
$("trace-picker").addEventListener("change",drawGraph);
$("asset-image").addEventListener("load",drawOverlay);
$("stage").addEventListener("pointerdown",(event)=>{
  if (!S.asset || event.button !== 0) return;
  const point=dragCoordinate(event);
  const mode=$("mark-mode").value;
  if (mode === "probe") { void probe(point).catch(failed); return; }
  if (mode === "box") {
    S.cropStart=point;
    S.cropEnd=point;
    $("stage").setPointerCapture(event.pointerId);
    return;
  }
  const markPaths = {
    "ruler-zero": "ruler.zero",
    "ruler-direction": "ruler.direction",
    "ruler-work": "ruler.work",
  };
  const dest = markPaths[mode] || (mode.startsWith("scale-") ? "scale." + mode.slice(6) : mode);
  saveParameter((item) => setAt(item, dest, point));
  S.marker = point;
  $("last-point").textContent = "x " + point.x + " · y " + point.y;
  drawOverlay();
  if (mode === "ruler-zero" || mode === "ruler-direction" || mode === "ruler-work") {
    renderRulerPanel();
    void runReading().then(renderRulerPanel).catch(failed);
  } else if (mode === "start" && S.tool?.id === "section") {
    $("mark-mode").value = "end";
    $("last-point").textContent = "Section A set — now click Section B.";
  } else if (mode === "end" && S.tool?.id === "section") {
    void runReading().catch(failed);
  }
});
$("stage").addEventListener("pointermove",(event)=>{
  if (!S.cropStart) return;
  S.cropEnd=dragCoordinate(event);
  drawOverlay();
});
$("stage").addEventListener("pointerup",(event)=>{
  if (!S.cropStart) return;
  const box=cropFromPoints(S.cropStart,dragCoordinate(event));
  S.cropStart=null; S.cropEnd=null;
  saveParameter((item)=>item.box=box);
  $("last-point").textContent="Crop · "+box.width+" × "+box.height+" px";
});
$("stage").addEventListener("pointercancel",()=>{S.cropStart=null;S.cropEnd=null;drawOverlay();});
$("full-crop").onclick=()=>saveParameter((item)=>{item.box={x:0,y:0,width:S.asset.width,height:S.asset.height};});
$("remember-setup").onclick=()=>saveSetup().catch(failed);
$("close-proof").onclick=resetProof;
$("save-reading").onclick=()=>saveReading().catch(failed);
$("adopt-reading").onclick=()=>adoptReading().catch(failed);
$("clear-adopted").onclick=()=>adoptReading(true).catch(failed);
$("docket-download").onclick=()=>api(path("/docket"),{method:"POST",body:{observations:[S.entry.id]},blob:true})
  .then((blob)=>fileLink("pdfURL","docket-file",blob,"original-docket.pdf")).catch(failed);
$("import-original").addEventListener("change",(event)=>{
  const file=event.target.files[0];
  if (file) void acceptImport(file).catch(failed).finally(()=>event.target.value="");
});
$("dossier-open").onclick=openDossier;
$("dossier-preview").onclick=()=>describeDossier().catch((error)=>$("dossier-result").textContent=error.message);
$("dossier-build").onclick=()=>createDossier().catch((error)=>$("dossier-result").textContent=error.message);
$("verify-file").addEventListener("change",(event)=>{
  const file=event.target.files[0];
  if (file) void verifyDossier(file).catch((error)=>$("verify-result").textContent=error.message).finally(()=>event.target.value="");
});
$("history-open").onclick=()=>openHistory().catch(failed);
$("compare-records").onclick=()=>compareHistory().catch((error)=>$("history-note").textContent=error.message);
window.addEventListener("resize",()=>{drawOverlay();drawGraph();});
void initialize().catch(failed);
