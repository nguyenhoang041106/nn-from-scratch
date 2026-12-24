/* The page: reads the exported models in NN.data and draws what they do. */
"use strict";
(function () {
  const NN = window.NN || {};
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => Array.from(document.querySelectorAll(selector));
  const data = NN.data || {};

  const missing = ["spirals", "attention", "mnist", "fashion", "results"].filter((k) => !data[k]);
  if (!NN.runImage || missing.length) {
    const note = $("#load-error");
    note.hidden = false;
    note.textContent = "Model files are missing (" + missing.join(", ")
      + "). Build them with: python tools/export_web.py";
    return;
  }

  function element(tag, props, ...children) {
    const node = document.createElement(tag);
    Object.assign(node, props || {});
    node.append(...children);
    return node;
  }

  /* ---------------------------------------------------------------- colour maps */
  const theme = () => {
    const style = getComputedStyle(document.documentElement);
    const rgb = (name) => {
      const hex = style.getPropertyValue(name).trim();
      return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    };
    return {
      surface: rgb("--surface"), blue: rgb("--series-1"), orange: rgb("--series-2"),
      aqua: rgb("--series-3"), red: rgb("--negative"), mid: rgb("--mid"), ink: rgb("--ink"),
    };
  };
  let colours = theme();

  const blend = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const grey = (v) => [v, v, v];
  const sequential = (t) => blend(colours.mid, colours.blue, Math.max(0, Math.min(1, t)));
  const diverging = (t) => blend(colours.mid, t < 0 ? colours.red : colours.blue,
    Math.min(1, Math.abs(t)));

  /* Paint a w x h array of values, one canvas pixel each. */
  function paint(canvas, values, w, h, colour) {
    canvas.width = w;
    canvas.height = h;
    const context = canvas.getContext("2d");
    const image = context.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const [r, g, b] = colour(values[i]);
      image.data.set([r, g, b, 255], i * 4);
    }
    context.putImageData(image, 0, 0);
  }

  function canvasOf(values, w, h, colour, className) {
    const canvas = element("canvas", { className: className || "" });
    paint(canvas, values, w, h, colour);
    return canvas;
  }

  const percent = (p) => (p >= 0.9995 ? "100%" : (100 * p).toFixed(p < 0.1 ? 1 : 0) + "%");
  const accuracy = (p) => (100 * p).toFixed(1) + "%";

  /* ---------------------------------------------------------------- tabs */
  const tabs = ["pictures", "filters", "attention", "boundaries", "numbers"];
  const built = {};
  function show(name) {
    if (!tabs.includes(name)) name = "pictures";
    for (const tab of tabs) {
      $("#" + tab).hidden = tab !== name;
      $(`nav [data-tab="${tab}"]`).setAttribute("aria-selected", String(tab === name));
    }
    if (!built[name]) { built[name] = true; builders[name](); }
  }
  $$("nav button").forEach((button) => button.addEventListener("click", () => {
    history.replaceState(null, "", "#" + button.dataset.tab);
    show(button.dataset.tab);
  }));
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));

  /* ---------------------------------------------------------------- image models */
  const sets = {};
  function imageSet(name) {
    if (sets[name]) return sets[name];
    const source = data[name];
    const pixels = NN.bytes(source.images);
    const count = source.labels.length;
    const images = Array.from({ length: count }, (_, i) => pixels.subarray(i * 784, (i + 1) * 784));
    sets[name] = {
      ...source, images, weights: source.snapshots.map(() => null),
      standardise: (bytes01) => Float32Array.from(bytes01, (v) => (v - source.mean) / source.std),
    };
    return sets[name];
  }
  const weightsAt = (set, i) => set.weights[i]
    || (set.weights[i] = NN.decodeWeights(set.snapshots[i].weights));

  let dataset = "mnist";
  let current = null;          // picture as 784 values in 0..1
  let chosen = -1;             // index of the chosen test image, -1 for a drawing
  const pad = $("#pad");
  const ink = pad.getContext("2d");

  function setDataset(name) {
    dataset = name;
    $$("[data-set]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.set === name)));
    if (built.pictures) setupPictures();
    if (built.filters) setupFilters();
  }
  $$("[data-set]").forEach((b) => b.addEventListener("click", () => setDataset(b.dataset.set)));

  function showOnPad(values) {
    const small = canvasOf(values, 28, 28, (v) => grey(Math.round(v * 255)));
    ink.imageSmoothingEnabled = false;
    ink.drawImage(small, 0, 0, pad.width, pad.height);
  }

  function choose(index) {
    const set = imageSet(dataset);
    chosen = index;
    current = Float32Array.from(set.images[index], (v) => v / 255);
    showOnPad(current);
    padDirty = true;
    $$("#samples button, #mistakes button").forEach((b) =>
      b.setAttribute("aria-pressed", String(Number(b.dataset.index) === index)));
    update();
  }

  let drawing = false;
  let padDirty = false;        // the pad shows a test image, so the next stroke starts afresh
  const point = (event) => {
    const box = pad.getBoundingClientRect();
    return [(event.clientX - box.left) * pad.width / box.width,
      (event.clientY - box.top) * pad.height / box.height];
  };
  function stroke(from, to) {
    ink.strokeStyle = "#fff";
    ink.lineWidth = 20;
    ink.lineCap = "round";
    ink.beginPath();
    ink.moveTo(from[0], from[1]);
    ink.lineTo(to[0] + 0.01, to[1]);
    ink.stroke();
  }
  function readPad() {
    const pixels = ink.getImageData(0, 0, pad.width, pad.height).data;
    const values = new Float32Array(pad.width * pad.height);
    for (let i = 0; i < values.length; i++) values[i] = pixels[i * 4] / 255;
    current = NN.prepareDrawing(values, pad.width, pad.height);
    chosen = -1;
    $$("#samples button, #mistakes button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }
  let last = null;
  let finger = null;           // only the pointer that started a stroke may continue it
  pad.addEventListener("pointerdown", (event) => {
    if (dataset !== "mnist" || drawing) return;
    finger = event.pointerId;
    if (padDirty) { ink.clearRect(0, 0, pad.width, pad.height); padDirty = false; }
    drawing = true;
    pad.setPointerCapture(event.pointerId);
    last = point(event);
    stroke(last, last);
  });
  pad.addEventListener("pointermove", (event) => {
    if (!drawing || event.pointerId !== finger) return;
    const next = point(event);
    stroke(last, next);
    last = next;
    readPad();
    update(true);
  });
  const finish = (event) => {
    if (!drawing || event.pointerId !== finger) return;
    drawing = false;
    readPad();
    update();
  };
  pad.addEventListener("pointerup", finish);
  pad.addEventListener("pointercancel", finish);
  $("#clear").addEventListener("click", () => {
    ink.clearRect(0, 0, pad.width, pad.height);
    padDirty = false;
    chosen = -1;
    current = new Float32Array(784);
    $$("#samples button, #mistakes button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    update();
  });

  let queued = false;
  let quick = false;
  function update(whileDrawing) {
    quick = Boolean(whileDrawing);
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; render(quick); });
  }

  let occlusionTimer = 0;
  function render(skipSlow) {
    const set = imageSet(dataset);
    const step = Number($("#image-step").value);
    const snapshot = set.snapshots[step];
    $("#image-step-label").textContent =
      `After ${snapshot.step.toLocaleString("en")} training steps: ${accuracy(snapshot.accuracy)} of test images right`;
    const weights = weightsAt(set, step);
    const x = set.standardise(current);
    const out = NN.runImage(weights, x);
    paint($("#seen"), current, 28, 28, (v) => grey(Math.round(v * 255)));

    const empty = !current.some((v) => v > 0);
    const best = out.probabilities.indexOf(Math.max(...out.probabilities));
    $("#bars").replaceChildren(...set.names.map((name, i) => {
      const p = out.probabilities[i];
      const bar = element("i");
      bar.style.width = (empty ? 0 : 100 * p).toFixed(1) + "%";
      return element("div", { className: "bar" + (i === best && !empty ? " best" : "") },
        element("span", { textContent: name }), element("span", null, bar),
        element("b", { textContent: empty ? "" : percent(p) }));
    }));

    const filters = weights["layers.0.weight"];
    const top = Math.max(...filters.data.map(Math.abs));
    const peak1 = Math.max(1e-6, ...out.first.data);
    $("#layer1").replaceChildren(...Array.from({ length: 8 }, (_, i) => element("div", null,
      canvasOf(filters.data.subarray(i * 25, (i + 1) * 25), 5, 5, (v) => diverging(v / top), "filter"),
      canvasOf(out.first.data.subarray(i * 784, (i + 1) * 784), 28, 28,
        (v) => sequential(v / peak1), "map"))));
    const peak2 = Math.max(1e-6, ...out.second.data);
    $("#layer2").replaceChildren(...Array.from({ length: 16 }, (_, i) =>
      canvasOf(out.second.data.subarray(i * 196, (i + 1) * 196), 14, 14, (v) => sequential(v / peak2))));

    clearTimeout(occlusionTimer);
    $("#matters-caption").textContent = empty ? "where it looks"
      : `where it looks for "${set.names[best]}"`;
    if (empty) paint($("#matters"), current, 28, 28, () => grey(0));
    if (empty || skipSlow) return;
    occlusionTimer = setTimeout(() => {
      const drop = NN.occlusion(weights, x, best, 7, (0 - set.mean) / set.std);
      const most = Math.max(0.02, ...drop.map(Math.abs));
      const canvas = $("#matters");
      paint(canvas, Array.from({ length: 784 }, (_, i) => i), 28, 28, (i) => {
        const under = grey(Math.round(current[i] * 255));
        const strength = Math.min(1, Math.abs(drop[i]) / most);
        return blend(under, drop[i] >= 0 ? colours.blue : colours.red, 0.85 * strength);
      });
    }, 30);
  }

  function thumbnail(set, index, caption) {
    const button = element("button", { type: "button" },
      canvasOf(set.images[index], 28, 28, grey));
    button.dataset.index = index;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", `test image, ${set.names[set.labels[index]]}`);
    button.addEventListener("click", () => {
      choose(index);
      pad.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
    if (!caption) return button;
    return element("figure", null, button, element("figcaption", { textContent: caption }));
  }

  function setupPictures() {
    const set = imageSet(dataset);
    const slider = $("#image-step");
    slider.max = set.snapshots.length - 1;
    slider.value = slider.max;
    const drawable = dataset === "mnist";
    pad.classList.toggle("locked", !drawable);
    $("#clear").hidden = !drawable;
    $("#pad-hint").textContent = drawable ? "Draw a digit, or pick one below."
      : "Pick a test image below.";
    // one sample of each class first, then more of each
    const order = [];
    for (let k = 0; k < 3; k++) for (let c = 0; c < 10; c++) order.push(c * 5 + k);
    $("#samples").replaceChildren(...order.map((i) => thumbnail(set, i)));
    $("#mistake-count").textContent =
      `${set.mistakes} of ${set.testSize.toLocaleString("en")} test images are wrong. The first 24:`;
    $("#mistakes").replaceChildren(...Array.from({ length: set.labels.length - set.sampleCount }, (_, k) => {
      const i = set.sampleCount + k;
      return thumbnail(set, i, `${set.names[set.labels[i]]}, said ${set.names[set.guesses[i]]}`);
    }));
    choose(dataset === "mnist" ? 15 : 9);
  }
  $("#image-step").addEventListener("input", () => update(true));
  $("#image-step").addEventListener("change", () => update(false));

  function setupFilters() {
    const set = imageSet(dataset);
    const patches = NN.bytes(set.patches);
    $("#patches").replaceChildren(...Array.from({ length: 16 }, (_, f) => {
      const row = element("div", { className: "patch-row" },
        element("span", { textContent: `filter ${f + 1}` }));
      for (let k = 0; k < 8; k++) {
        const at = (f * 8 + k) * 196;
        row.append(canvasOf(patches.subarray(at, at + 196), 14, 14, grey));
      }
      return row;
    }));
    const dreams = NN.bytes(set.dreams);
    $("#dreams").replaceChildren(...set.names.map((name, c) => element("figure", null,
      canvasOf(dreams.subarray(c * 784, (c + 1) * 784), 28, 28, grey),
      element("figcaption", { textContent: `${name}: ${percent(set.dreamConfidence[c])} sure` }))));
  }

  /* ---------------------------------------------------------------- attention */
  const attention = data.attention;
  const symbols = attention.symbols;
  const notes = {
    addition: "The model writes the answer backwards, units first, so that it can carry as on paper. "
      + "One pair in ten was held out: the model never saw those in training, in either order.",
    reverse: "Eight digits in, the same eight out in the opposite order.",
    sort: "Eight digits in, the same eight out from smallest to largest.",
  };
  let task = "addition";
  let problem = { addition: ["478", "256"], reverse: "31415926", sort: "31415926" };
  const decoded = {};
  const attentionWeights = (name, i) => decoded[name + i]
    || (decoded[name + i] = NN.decodeWeights(attention.tasks[name].snapshots[i].weights));

  function setTask(name) {
    task = name;
    $$("[data-task]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.task === name)));
    $("#add-inputs").hidden = name !== "addition";
    $("#list-inputs").hidden = name === "addition";
    if (name === "addition") {
      $("#left").value = problem.addition[0];
      $("#right").value = problem.addition[1];
    } else $("#digits").value = problem[name];
    const slider = $("#attention-step");
    slider.max = attention.tasks[name].snapshots.length - 1;
    slider.value = slider.max;
    $("#task-note").textContent = notes[name];
    runProblem();
  }

  function promptAndTruth() {
    if (task === "addition") {
      const [a, b] = problem.addition.map((s) => s.padStart(3, "0"));
      const sum = String(Number(a) + Number(b)).padStart(4, "0");
      return { prompt: `${a}+${b}=`, truth: sum.split("").reverse().join("") };
    }
    const digits = problem[task];
    const list = digits.split("");
    const truth = task === "reverse" ? list.reverse() : list.sort();
    return { prompt: digits + "=", truth: truth.join("") };
  }

  function runProblem() {
    const info = attention.tasks[task];
    const step = Number($("#attention-step").value);
    const snapshot = info.snapshots[step];
    $("#attention-step-label").textContent =
      `After ${snapshot.step.toLocaleString("en")} training steps: ${accuracy(snapshot.exact)} of test problems exactly right`;
    const weights = attentionWeights(task, step);
    $("#cell-info").textContent = "\u00a0";  // it described the previous maps
    const { prompt, truth } = promptAndTruth();
    const ids = prompt.split("").map((c) => symbols.indexOf(c));
    let written = "";
    let out = null;
    for (let i = 0; i < truth.length; i++) {   // the model writes its answer one symbol at a time
      out = NN.runTransformer(weights, info.config, ids);
      const scores = out.logits[ids.length - 1];
      const next = scores.indexOf(Math.max(...scores));
      written += symbols[next];
      if (i < truth.length - 1) ids.push(next);
    }
    const right = written === truth;
    const shown = task === "addition"
      ? `written ${written} → read backwards ${Number(written.split("").reverse().join("")) || written}`
      : `${written}`;
    $("#answer").replaceChildren(
      element("span", { textContent: `${prompt} ${shown} ` }),
      element("span", { className: right ? "good" : "bad",
        textContent: right ? "✓ right" : "✗ wrong" }));
    drawHeads(out.attention, ids.map((i) => symbols[i]), written);
    drawCurve(info.history, snapshot.step);
  }

  function drawHeads(maps, tokens, written) {
    const length = tokens.length;
    const cell = 16;
    const margin = 14;
    const size = margin + length * cell;
    const promptLength = length - written.length + 1;
    const nodes = [];
    maps.forEach((heads, l) => heads.forEach((map, h) => {
      const canvas = element("canvas", { width: size * 2, height: size * 2 });
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `attention of layer ${l + 1}, head ${h + 1}`);
      const context = canvas.getContext("2d");
      context.scale(2, 2);
      context.font = "11px system-ui, sans-serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillStyle = `rgb(${colours.ink})`;
      tokens.forEach((t, i) => {
        context.fillText(t, margin + i * cell + cell / 2, margin / 2);
        context.fillText(t, margin / 2, margin + i * cell + cell / 2);
      });
      map.forEach((row, t) => {
        for (let s = 0; s < length; s++) {
          context.fillStyle = `rgb(${s <= t ? sequential(row[s]) : colours.surface})`;
          context.fillRect(margin + s * cell, margin + t * cell, cell - 1, cell - 1);
        }
      });
      const report = (event) => {
        const box = canvas.getBoundingClientRect();
        const s = Math.floor(((event.clientX - box.left) / box.width * size - margin) / cell);
        const t = Math.floor(((event.clientY - box.top) / box.height * size - margin) / cell);
        if (s < 0 || t < 0 || t >= length || s > t) return;
        const doing = t >= promptLength - 1
          ? `writing answer symbol ${t - promptLength + 2}` : `at position ${t + 1} ("${tokens[t]}")`;
        $("#cell-info").textContent =
          `Layer ${l + 1}, head ${h + 1}: ${doing}, puts ${percent(map[t][s])} on position ${s + 1} ("${tokens[s]}").`;
      };
      canvas.addEventListener("pointermove", report);
      canvas.addEventListener("pointerdown", report);
      nodes.push(element("figure", null, canvas,
        element("figcaption", { textContent: `layer ${l + 1}, head ${h + 1}` })));
    }));
    $("#heads").replaceChildren(...nodes);
  }

  function drawCurve(history, step) {
    const svg = $("#curve");
    const [left, right, top, bottom] = [50, 394, 12, 150];
    const last = history.step[history.step.length - 1];
    const x = (s) => left + (right - left) * s / last;
    const y = (v) => bottom - (bottom - top) * v;
    const node = (tag, attributes, text) => {
      const made = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
      if (text !== undefined) made.textContent = text;
      return made;
    };
    const parts = [];
    for (const v of [0, 0.5, 1]) {
      parts.push(node("line", { class: "grid", x1: left, x2: right, y1: y(v), y2: y(v) }),
        node("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, `${v * 100}%`));
    }
    for (const s of [0, last / 2, last]) {
      parts.push(node("text", { x: x(s), y: bottom + 16, "text-anchor": "middle" },
        s.toLocaleString("en")));
    }
    parts.push(node("text", { x: (left + right) / 2, y: 178, "text-anchor": "middle" },
      "training step"));
    // the accuracy was measured every 100 steps and also at each saved snapshot
    const measured = new Map(history.step.map((at, i) => [at, history.test_exact[i]]));
    attention.tasks[task].snapshots.forEach((saved) => measured.set(saved.step, saved.exact));
    const points = [...measured].sort((a, b) => a[0] - b[0]);
    parts.push(node("polyline", { class: "line",
      points: points.map(([at, exact]) => `${x(at)},${y(exact)}`).join(" ") }));
    const snapshot = attention.tasks[task].snapshots[Number($("#attention-step").value)];
    const marker = node("circle", { class: "now", cx: x(step), cy: y(snapshot.exact), r: 6 });
    marker.append(node("title", {}, `step ${step}: ${accuracy(snapshot.exact)}`));
    parts.push(marker);
    svg.replaceChildren(...parts);
  }

  $$("[data-task]").forEach((b) => b.addEventListener("click", () => setTask(b.dataset.task)));
  $("#attention-step").addEventListener("input", runProblem);
  const typed = (selector) => $(selector).value.replace(/\s/g, "");
  const explain = (message) => $("#answer").replaceChildren(element("span", { textContent: message }));
  $("#problem").addEventListener("submit", (event) => {
    event.preventDefault();
    if (task === "addition") {
      const numbers = [typed("#left"), typed("#right")];
      if (!numbers.every((n) => /^\d{1,3}$/.test(n))) {
        explain("Type a whole number from 0 to 999 in each box.");
        return;
      }
      problem.addition = numbers.map((n) => n.padStart(3, "0"));
      [$("#left").value, $("#right").value] = problem.addition;
    } else {
      // the model only knows lists of exactly eight digits
      if (!/^\d{8}$/.test(typed("#digits"))) {
        explain("Type exactly eight digits.");
        return;
      }
      problem[task] = typed("#digits");
      $("#digits").value = problem[task];
    }
    runProblem();
  });
  $("#random").addEventListener("click", () => {
    const digits = (n) => Array.from({ length: n }, () => Math.floor(Math.random() * 10)).join("");
    if (task === "addition") {
      problem.addition = [digits(3), digits(3)];
      [$("#left").value, $("#right").value] = problem.addition;
    } else $("#digits").value = problem[task] = digits(8);
    runProblem();  // stays at the training step the slider shows
  });

  /* ---------------------------------------------------------------- spirals */
  const spirals = data.spirals;
  const spiralWeights = spirals.snapshots.map((s) => NN.decodeWeights(s.weights));
  let playing = 0;

  function drawSpirals() {
    const step = Number($("#spiral-step").value);
    const snapshot = spirals.snapshots[step];
    $("#spiral-step-label").textContent =
      `After ${snapshot.step.toLocaleString("en")} training steps: ${accuracy(snapshot.accuracy)} of fresh points right`;
    const weights = spiralWeights[step];
    const grid = 88;
    const classColours = [colours.blue, colours.orange, colours.aqua];
    const probabilities = [];
    const hidden = [[], []];
    for (let j = 0; j < grid; j++) {
      for (let i = 0; i < grid; i++) {
        const px = -1.15 + 2.3 * (i + 0.5) / grid;
        const py = 1.15 - 2.3 * (j + 0.5) / grid;
        const out = NN.runSpiral(weights, px, py);
        probabilities.push(out.probabilities);
        hidden[0].push(out.hidden1);
        hidden[1].push(out.hidden2);
      }
    }
    const field = canvasOf(probabilities, grid, grid, (p) => {
      const winner = p.indexOf(Math.max(...p));
      return blend(colours.surface, classColours[winner], 0.12 + 0.43 * (p[winner] - 1 / 3) * 1.5);
    });
    const plane = $("#plane");
    const context = plane.getContext("2d");
    context.imageSmoothingEnabled = true;
    context.drawImage(field, 0, 0, plane.width, plane.height);
    const to = (v) => (v + 1.15) / 2.3 * plane.width;
    spirals.points.forEach(([px, py], i) => {
      const label = spirals.labels[i];
      const x = to(px), y = plane.height - to(py);
      context.beginPath();
      if (label === 0) context.arc(x, y, 3.6, 0, 2 * Math.PI);
      else if (label === 1) context.rect(x - 3.2, y - 3.2, 6.4, 6.4);
      else { context.moveTo(x, y - 4.2); context.lineTo(x + 4, y + 3); context.lineTo(x - 4, y + 3); context.closePath(); }
      context.fillStyle = `rgb(${classColours[label]})`;
      context.strokeStyle = `rgb(${colours.surface})`;
      context.lineWidth = 1.5;
      context.fill();
      context.stroke();
    });
    [["#neurons1", 0], ["#neurons2", 1]].forEach(([selector, layer]) => {
      $(selector).replaceChildren(...Array.from({ length: 16 }, (_, n) =>
        canvasOf(hidden[layer], grid, grid, (values) => diverging(values[n]))));
    });
  }
  function stopPlaying() {
    clearInterval(playing);
    playing = 0;
    $("#play").textContent = "Play";
  }
  $("#spiral-step").addEventListener("input", () => { stopPlaying(); drawSpirals(); });
  $("#play").addEventListener("click", () => {
    if (playing) { stopPlaying(); return; }
    const slider = $("#spiral-step");
    slider.value = 0;
    drawSpirals();
    $("#play").textContent = "Stop";
    playing = setInterval(() => {
      if (Number(slider.value) >= Number(slider.max)) { stopPlaying(); return; }
      slider.value = Number(slider.value) + 1;
      drawSpirals();
    }, 700);
  });

  /* ---------------------------------------------------------------- numbers */
  function table(head, rows) {
    return element("div", { className: "scroll" }, element("table", null,
      element("thead", null, element("tr", null, ...head.map((h) => element("th", { textContent: h })))),
      element("tbody", null, ...rows.map((row) =>
        element("tr", null, ...row.map((cell, i) => {
          const td = element("td", { textContent: cell });
          td.dataset.label = head[i];  // shown beside the value on narrow screens
          return td;
        }))))));
  }
  const card = (title, note, ...children) => element("div", { className: "card" },
    element("h2", { textContent: title }), element("p", { className: "muted", textContent: note }),
    ...children);

  function buildNumbers() {
    const r = data.results;
    const label = { mlp: "Fully connected", cnn: "Convolutional", transformer: "Transformer" };
    const dataLabel = { mnist: "digits", fashion: "clothing", sort: "sorting" };
    const spread = (values) => {
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      const sd = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / Math.max(1, values.length - 1));
      return `${(100 * mean).toFixed(2)}% ± ${(100 * sd).toFixed(2)}`;
    };
    const cards = [];
    if (r.independent) {
      cards.push(card("Accuracy, each library on its own",
        `Same architecture and settings, different random start and order; mean and spread of ${r.independent.seeds} runs.`,
        table(["Model", "This library", "PyTorch"], r.independent.rows.map((row) =>
          [`${label[row.model]}, ${dataLabel[row.data]}`, spread(row.scratchnn), spread(row.pytorch)]))));
    }
    if (r.lockstep) {
      cards.push(card("Same start, same batches",
        "Both libraries begin with identical weights and see identical batches. The loss gap is rounding noise growing over many steps. The last two columns are test accuracy.",
        table(["Model", "Steps", "Loss gap, first 10 steps", "This library", "PyTorch"],
          r.lockstep.rows.map((row) => [label[row.model], String(row.steps),
            row.max_loss_gap_first_10_steps.toExponential(1),
            accuracy(row.accuracy_scratchnn), accuracy(row.accuracy_pytorch)]))));
    }
    if (r.speed) {
      cards.push(card("Speed",
        `Milliseconds per training step on ${r.speed.threads} CPU threads of the machine that built this page.`,
        table(["Model", "Weights", "This library", "PyTorch", "Times slower"], r.speed.rows.map((row) =>
          [label[row.model], row.parameters.toLocaleString("en"), row.train_ms_scratchnn.toFixed(1),
            row.train_ms_pytorch.toFixed(1), row.ratio.toFixed(1)]))));
    }
    cards.push(card("Longer training runs", "Test accuracy of the larger models, trained once.",
      table(["Model", "Weights", "Epochs", "Test accuracy"], r.runs.map((run) =>
        [run.name, run.parameters.toLocaleString("en"), String(run.epochs), accuracy(run.accuracy)]))));
    $("#numbers-body").replaceChildren(element("div", { className: "controls" }), ...cards);
  }

  const builders = {
    pictures: setupPictures,
    filters: setupFilters,
    attention: () => setTask(task),
    boundaries: () => {
      const slider = $("#spiral-step");
      slider.max = spirals.snapshots.length - 1;
      slider.value = slider.max;
      drawSpirals();
    },
    numbers: buildNumbers,
  };

  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    colours = theme();
    // redraw what has colours in it, without resetting sliders or the drawing
    const redraw = {
      pictures: () => update(), filters: setupFilters, attention: runProblem,
      boundaries: drawSpirals, numbers: buildNumbers,
    };
    Object.keys(built).forEach((name) => redraw[name]());
  });

  $$("[data-set]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.set === dataset)));
  show(location.hash.slice(1));
})();
