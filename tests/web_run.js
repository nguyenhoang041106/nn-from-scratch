// Run web/engine.js on the request in the JSON file given as the first argument.
"use strict";
const fs = require("fs");
const NN = require("../web/engine.js");
const request = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const weights = request.weights ? NN.decodeWeights(request.weights) : null;
const list = (a) => Array.from(a);
let reply;
if (request.kind === "image") {
  const out = NN.runImage(weights, Float32Array.from(request.pixels));
  reply = { first: list(out.first.data), second: list(out.second.data), logits: list(out.logits),
            probabilities: list(out.probabilities) };
} else if (request.kind === "spiral") {
  reply = { rows: request.points.map(([x, y]) => list(NN.runSpiral(weights, x, y).probabilities)) };
} else if (request.kind === "transformer") {
  const out = NN.runTransformer(weights, request.config, request.ids);
  reply = { logits: out.logits.map(list), attention: out.attention.map((h) => h.map((m) => m.map(list))) };
} else if (request.kind === "drawing") {
  reply = { pixels: list(NN.prepareDrawing(Float32Array.from(request.ink), request.width, request.height)) };
}
process.stdout.write(JSON.stringify(reply));
