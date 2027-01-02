// The tests of logic.mjs (D2 of tasks/05b-studio.md), for node --test:
//
//	node --test internal/studio/static/logic.test.mjs
//
// They read ../testdata/page.json, which TestPageData keeps equal to what the
// server sends and decides: the fields of a recipe with their kinds, the
// presets, a status in each state with its runs, the states that each action
// needs, the most runs that the compare chart draws, four scores of a text, and
// the turns of a conversation, the streams of two replies and the ways that one
// ends. They also read index.html, whose elements app.js fills from what
// logic.mjs returns.

import {test} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {
  allows, atEnd, bits, by, chartURL, chatBody, chatModel, compareURL, duration, enabled, eventReader, failure, fields, float,
  formValues, grouped, lastReply, maxCompare, models, nats, nextSeed, options, perByte, reads, readWith, recipe, replyText,
  runRow, runText, sampleBody, scorePieces, sends, switched, tabOf, turnRows, waitingText, whole, windowText,
} from "./logic.mjs";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const page = JSON.parse(read("../testdata/page.json"));
const {phase4, phase5, phase7} = page.presets;

// The settings that only some optimizers or schedules read (D4), those that only
// a GPT reads and those that only an MLP reads (D10 of tasks/07-gpt.md), and
// the selects that both read, each with options of its own (D3 of
// tasks/11-modern.md), with their options' values, the default first.
const settings = ["momentum", "beta2", "l2", "wd", "drop", "warmup"];
const gptOnly = ["vocab", "heads", "untied", "dropout", "pos", "kv-heads"];
const mlpOnly = {hidden: 0, residual: false, gain: 0};
const byModel = {
  norm: {mlp: ["none", "layer", "batch"], gpt: ["", "rms"]},
  act: {mlp: ["tanh", "gelu"], gpt: ["", "swiglu"]},
};
const gptDefaults = {norm: "", act: ""}, mlpDefaults = {norm: "none", act: "tanh"};

// modern is phase 7's sweep model with every choice of phase 11 that the form
// has (step 13 of tasks/11-modern.md).
const modern = {...phase7, norm: "rms", act: "swiglu", pos: "rope", "kv-heads": 2};

test("the form's fields are those of recipe.Recipe, in its order, each of its kind", () => {
  assert.deepEqual(Object.entries(fields), page.fields);
});

test("a recipe goes through the form and back unchanged", () => {
  const edges = {
    ...phase4, cut: 1000, "train-frac": 0.123456789012345678, gain: 1e-7, lr: 0.1 + 0.2, clip: 1e21,
    residual: true, seed: Number.MAX_SAFE_INTEGER,
  };
  const tokens = {...phase7, vocab: 1024, dropout: 0.1, untied: true, pos: "rope"};
  const batch = {...phase5, norm: "batch"};
  for (const r of [phase4, phase5, phase7, edges, tokens, modern, batch]) {
    assert.deepEqual(Object.keys(r), Object.keys(fields));
    assert.deepEqual(recipe(formValues(r)), r);
  }
});

test("the form shows cmd/mlp's default in a field that its recipe does not read", () => {
  const show = (r) => Object.fromEntries(settings.map((key) => [key, formValues(r)[key]]));
  assert.deepEqual(show(phase4), {momentum: "0", beta2: "0.999", l2: "0", wd: "0", drop: "0.8", warmup: "0"});
  assert.deepEqual(show(phase5), {momentum: "0", beta2: "0.999", l2: "0", wd: "0.01", drop: "0.8", warmup: "500"});
  assert.equal(formValues(phase4).residual, false);
  assert.equal(formValues(phase5).residual, true);
  assert.equal(formValues(phase5).lr, "0.003");
});

test("a GPT's fields are hidden from an MLP, and sent as 0", () => {
  const values = {...formValues(phase4), vocab: "1024", heads: "4", untied: true, dropout: "0.2", pos: "rope", "kv-heads": "2"};
  for (const key of gptOnly) {
    assert.equal(reads(key, values), false, key);
    assert.equal(reads(key, {...values, model: "gpt"}), true, key);
  }
  assert.deepEqual(recipe(values), phase4);
  assert.equal(formValues(phase4).untied, false);
  assert.deepEqual(recipe(switched({...values, model: "gpt"})),
    {...phase4, ...mlpOnly, ...gptDefaults, model: "gpt", vocab: 1024, heads: 4, untied: true, dropout: 0.2, pos: "rope", "kv-heads": 2});
});

test("an MLP's fields are hidden from a GPT, and sent as what a recipe holds there, whatever the form has", () => {
  assert.deepEqual(Object.fromEntries(Object.keys(mlpOnly).map((key) => [key, phase7[key]])), mlpOnly);
  const typed = {hidden: "x", residual: true, gain: "x"};
  const values = {...formValues(phase7), ...typed};
  for (const key of Object.keys(mlpOnly)) {
    assert.equal(reads(key, values), false, key);
    assert.equal(reads(key, {...values, model: "mlp"}), true, key);
  }
  assert.deepEqual(recipe(values), phase7);
});

test("choosing the other model starts from its defaults, which its inputs can hold", () => {
  const shown = (r, keys) => Object.fromEntries(keys.map((key) => [key, formValues(r)[key]]));
  assert.deepEqual(shown(phase7, Object.keys(mlpOnly)), {hidden: "256", residual: false, gain: "0"});
  assert.deepEqual(shown(phase4, gptOnly), {vocab: "0", heads: "4", untied: false, dropout: "0", pos: "", "kv-heads": "0"});
  for (const r of [phase7, modern]) {
    assert.deepEqual(recipe(switched({...formValues(r), model: "mlp"})),
      {...r, ...mlpDefaults, model: "mlp", vocab: 0, heads: 0, hidden: 256, pos: "", "kv-heads": 0});
  }
  for (const r of [phase4, phase5, {...phase5, norm: "batch"}]) {
    assert.deepEqual(recipe(switched({...formValues(r), model: "gpt"})), {...r, ...mlpOnly, ...gptDefaults, model: "gpt", heads: 4});
  }
  const html = read("./index.html");
  for (const option of ["gpt", "rope"]) {
    assert.ok(html.includes(`<option>${option}</option>`), option);
  }
  assert.ok(html.includes(`<option value="">table</option>`));
});

test("a select that the model decides has each model's options, the first its default, and keeps a value among them", () => {
  for (const [key, values] of Object.entries(byModel)) {
    for (const [model, want] of Object.entries(values)) {
      assert.deepEqual(options(key, model).map(([value]) => value), want, `${key} with model = ${model}`);
    }
    // A GPT's LayerNorm and GELU, "", show as an MLP's, whose value is their text.
    const [, text] = options(key, "gpt")[0];
    assert.ok(options(key, "mlp").some((option) => option[0] === text && option[1] === text), key);
    // index.html leaves the select empty, for app.js to fill with the model's options.
    assert.ok(read("./index.html").includes(`<select name="${key}"></select>`), key);
  }
  for (const key of Object.keys(fields).filter((key) => !(key in byModel))) {
    assert.equal(options(key, "mlp"), undefined, key);
    assert.equal(options(key, "gpt"), undefined, key);
  }
  // A recipe that the server sends holds one of its model's options, which
  // the form shows as it is; and switched changes nothing else.
  for (const r of [phase4, phase5, phase7, modern, page.statuses.loaded.recipe]) {
    for (const key of Object.keys(byModel)) {
      assert.ok(options(key, r.model).some(([value]) => value === r[key]), `${key} = ${r[key]} with model = ${r.model}`);
    }
    assert.deepEqual(switched(formValues(r)), formValues(r));
    const other = {...formValues(r), model: r.model === "gpt" ? "mlp" : "gpt"};
    assert.deepEqual(switched(other), {...other, ...(r.model === "gpt" ? mlpDefaults : gptDefaults)});
  }
});

test("each optimizer and schedule shows the fields it reads, and sends the others as 0", () => {
  const typed = {momentum: "0.9", beta2: "0.95", l2: "1e-4", wd: " 0.01 ", drop: "0.5", warmup: "100"};
  for (const [opt, sched, want] of [
    ["sgd", "drop", {momentum: 0.9, beta2: 0, l2: 1e-4, wd: 0, drop: 0.5, warmup: 0}],
    ["sgd", "cosine", {momentum: 0.9, beta2: 0, l2: 1e-4, wd: 0, drop: 0, warmup: 100}],
    ["adam", "drop", {momentum: 0, beta2: 0.95, l2: 1e-4, wd: 0, drop: 0.5, warmup: 0}],
    ["adam", "cosine", {momentum: 0, beta2: 0.95, l2: 1e-4, wd: 0, drop: 0, warmup: 100}],
    ["adamw", "drop", {momentum: 0, beta2: 0.95, l2: 0, wd: 0.01, drop: 0.5, warmup: 0}],
    ["adamw", "cosine", {momentum: 0, beta2: 0.95, l2: 0, wd: 0.01, drop: 0, warmup: 100}],
  ]) {
    const values = {...formValues(phase5), ...typed, opt, sched};
    const name = `${opt}, ${sched}`;
    assert.deepEqual(recipe(values), {...phase5, ...want, opt, sched}, name);
    for (const key of Object.keys(fields).filter((key) => !gptOnly.includes(key) && !(key in mlpOnly))) {
      assert.equal(reads(key, values), !settings.includes(key) || want[key] !== 0, `${name}: ${key}`);
    }
    // What the form holds in a field that is not read is not even parsed.
    const hidden = Object.fromEntries(settings.filter((key) => want[key] === 0).map((key) => [key, "x"]));
    assert.deepEqual(recipe({...values, ...hidden}), recipe(values), name);
  }
});

test("the help's line of the choices that read a field, and none for a field that every recipe reads", () => {
  const lines = {
    vocab: "Read only with model = gpt.", heads: "Read only with model = gpt.", untied: "Read only with model = gpt.",
    dropout: "Read only with model = gpt.", pos: "Read only with model = gpt.", "kv-heads": "Read only with model = gpt.",
    hidden: "Read only with model = mlp.", residual: "Read only with model = mlp.", gain: "Read only with model = mlp.",
    norm: "Takes none, layer or batch with model = mlp, and layer or rms with model = gpt.",
    act: "Takes tanh or gelu with model = mlp, and gelu or swiglu with model = gpt.",
    momentum: "Read only with opt = sgd.", beta2: "Read only with opt = adam or adamw.", l2: "Read only with opt = sgd or adam.",
    wd: "Read only with opt = adamw.", drop: "Read only with sched = drop.", warmup: "Read only with sched = cosine.",
  };
  // Every choice of a model, an optimizer and a schedule.
  const choices = ["mlp", "gpt"].flatMap((model) => ["sgd", "adam", "adamw"].flatMap((opt) =>
    ["drop", "cosine"].map((sched) => ({model, opt, sched}))));
  for (const key of Object.keys(fields)) {
    assert.equal(readWith(key), lines[key] ?? "", key);
    // The line says what the form does: it shows the field for the values named, and only for them.
    const [, by, named] = readWith(key).match(/^Read only with (\w+) = (.+)\.$/) ?? [];
    for (const values of choices) {
      const want = by === undefined || named.split(" or ").includes(values[by]);
      assert.equal(reads(key, values), want, `${key} with ${JSON.stringify(values)}`);
    }
    // A select that the model decides names each model's options as the form shows them.
    const [, mlp, gpt] = readWith(key).match(/^Takes (.+) with model = mlp, and (.+) with model = gpt\.$/) ?? [];
    assert.equal(mlp !== undefined, key in byModel, key);
    for (const [model, named] of mlp === undefined ? [] : [["mlp", mlp], ["gpt", gpt]]) {
      assert.deepEqual(named.split(/, | or /), options(key, model).map(([, text]) => text), `${key} with model = ${model}`);
    }
  }
});

test("whole and float take numbers as people type them", () => {
  for (const [text, want] of [["0", 0], ["42", 42], [" 7 ", 7], ["+3", 3], ["007", 7], ["9007199254740991", 2 ** 53 - 1]]) {
    assert.equal(whole("seed", text), want, text);
  }
  for (const text of ["", " ", "-1", "1.5", "1e3", "0x10", "1_000", "1 000", "9007199254740992", "abc"]) {
    assert.throws(() => whole("seed", text), {message: `seed: want a whole number from 0 to 9007199254740991, not ${JSON.stringify(text)}`});
  }
  for (const [text, want] of [
    ["0.3", 0.3], ["3e-3", 0.003], ["1E+3", 1000], [".5", 0.5], ["5.", 5], ["-2", -2], ["+0.25", 0.25], [" 1 ", 1],
    ["0.30000000000000004", 0.1 + 0.2], ["1.7976931348623157e308", Number.MAX_VALUE],
  ]) {
    assert.equal(float("lr", text), want, text);
  }
  for (const text of ["", "1,5", "0x10", "1e", "e3", ".", "1.2.3", "Infinity", "NaN", "1e309", "3 e-3", "abc"]) {
    assert.throws(() => float("lr", text), {message: `lr: want a number, not ${JSON.stringify(text)}`});
  }
});

test("recipe parses each field as its kind, and names the field whose text is not one", () => {
  for (const [key, kind] of Object.entries(fields)) {
    const r = reads(key, phase5) ? phase5 : reads(key, phase4) ? phase4 : phase7; // a recipe that reads key
    const values = formValues(r);
    if (kind === "int") {
      assert.equal(recipe({...values, [key]: "12"})[key], 12, key);
      assert.throws(() => recipe({...values, [key]: "1.5"}), {message: new RegExp(`^${key}: want a whole number`)});
    } else if (kind === "float") {
      assert.equal(recipe({...values, [key]: "1.5"})[key], 1.5, key);
      assert.throws(() => recipe({...values, [key]: "fast"}), {message: `${key}: want a number, not "fast"`});
    } else {
      assert.equal(recipe({...values, [key]: values[key]})[key], r[key], key);
    }
  }
});

test("a sample's body", () => {
  const plain = {temp: "1", topk: "0", topp: "1"};
  assert.deepEqual(sampleBody({prompt: "<b>\n", n: "500", seed: "1", ...plain}, ""),
    {model: "", prompt: "<b>\n", n: 500, seed: 1, temp: 1, topk: 0, topp: 1});
  assert.deepEqual(sampleBody({prompt: "", n: "0", seed: "0", temp: " 0.7", topk: "40 ", topp: ".95"}, "gpt2"),
    {model: "gpt2", prompt: "", n: 0, seed: 0, temp: 0.7, topk: 40, topp: 0.95});
  // Out of the sampler's ranges, but numbers: Check is the server's, and so
  // are the bounds of n, which differ for GPT-2.
  assert.deepEqual(sampleBody({prompt: "", n: "1001", seed: "1", temp: "-1", topk: "0", topp: "2e0"}, "gpt2"),
    {model: "gpt2", prompt: "", n: 1001, seed: 1, temp: -1, topk: 0, topp: 2});
  for (const [key, text, message] of [
    ["n", "-1", /^n: want a whole number/],
    ["seed", "1.5", /^seed: want a whole number/],
    ["temp", "", /^temp: want a number, not ""/],
    ["temp", "0,7", /^temp: want a number/],
    ["topk", "1.5", /^topk: want a whole number/],
    ["topk", "-1", /^topk: want a whole number/],
    ["topp", "Infinity", /^topp: want a number/],
  ]) {
    assert.throws(() => sampleBody({prompt: "", n: "1", seed: "1", ...plain, [key]: text}, ""), {message}, `${key} ${text}`);
  }
});

// The buttons of the page, which the elements' test below finds in index.html:
// the Sample and Score cards have each a button of GPT-2 (step 10 of
// tasks/10-gpt2.md). The last four are the Chat tab's: Send, Stop, Again and New
// (D8 of tasks/13-conversation.md).
const buttons = [
  "build", "train", "resume", "stop", "save", "load", "sample", "gpt2", "score", "gpt2", "say", "halt", "again", "new",
];

test("the buttons that each state allows are those of the server's needs, and the Stops while there is something to stop", () => {
  const states = new Set(Object.values(page.needs).flat());
  assert.deepEqual([...states].sort(), ["done", "empty", "ready", "replying", "stopping", "training"]);
  for (const state of states) {
    for (const action of buttons.filter((b) => b !== "stop" && b !== "halt")) {
      assert.equal(allows(state, action), page.needs[action].includes(state), `${action} while ${state}`);
    }
    assert.equal(allows(state, "stop"), state === "training", `stop while ${state}`);
    assert.equal(allows(state, "halt"), state === "replying", `the Chat tab's Stop while ${state}`);
  }
  assert.equal(allows("unknown", "build"), false);
});

test("a status enables what its state allows, and Resume only when the server says it can go on", () => {
  const {training, stopped, loaded, diverged, ready} = page.statuses;
  for (const st of Object.values(page.statuses)) {
    for (const action of buttons.filter((b) => !["resume", "say", "again", "new"].includes(b))) {
      assert.equal(enabled(st, action), allows(st.state, action), `${action} while ${st.state}: as its state allows`);
    }
  }
  assert.equal(enabled(stopped, "resume"), true, "a run stopped");
  assert.equal(enabled(loaded, "resume"), true, "a checkpoint loaded at step 1,000 of 3,300");
  assert.equal(enabled({...stopped, resumable: false}, "resume"), false, "a run done, or one that diverged");
  assert.equal(enabled(diverged, "resume"), false, "a run that diverged");
  assert.equal(enabled({...training, resumable: true}, "resume"), false, "while training, whatever resumable says");
  assert.equal(enabled(diverged, "save"), true, "Save follows the state, and the server says why it refuses");
  assert.equal(enabled(ready, "save"), false);
  assert.equal(enabled(ready, "load"), true);
  for (const st of Object.values(page.statuses)) {
    assert.equal(enabled(st, "gpt2"), st.state !== "replying", `GPT-2 while ${st.state}: it needs no model of the session's, but the owner's time`);
  }
});

test("a question is for a chat model, and Again and New for a conversation that has begun", () => {
  const chats = {...page.statuses.replying, state: "done"}, {stopped, replying} = page.statuses;
  assert.equal(chats.chat, true);
  assert.equal(stopped.chat, false, "a model that is no chat model, or a chat model that diverged");
  for (const [st, said, want] of [
    [chats, 0, ["say"]], [chats, 1, ["say", "again", "new"]], [chats, 4, ["say", "again", "new"]],
    [stopped, 0, []], [stopped, 4, []],
    [replying, 1, ["halt"]], [replying, 4, ["halt"]],
  ]) {
    assert.deepEqual(["say", "halt", "again", "new"].filter((action) => enabled(st, action, said)), want, `${st.state}, chat ${st.chat}, ${said} turns`);
  }
});

test("what drew a sample or scored a text", () => {
  assert.equal(by("", 0), "at step 0");
  assert.equal(by("", page.scores.trained.step), "at step 1,234");
  assert.equal(by("gpt2", page.scores.gpt2.step), "by GPT-2");
  assert.equal(by("gpt2", 1234), "by GPT-2", "GPT-2 does no step here, whatever the answer says");
  assert.equal(bits(page.scores.trained.bits), "3.096 bits");
  assert.equal(bits(page.scores.gpt2.bits), "0.986 bits");
  assert.equal(bits(page.scores.diverged.bits), "–");
});

test("numbers as text", () => {
  for (const [n, want] of [[0, "0"], [999, "999"], [1000, "1,000"], [50000, "50,000"], [150913, "150,913"], [1234567, "1,234,567"]]) {
    assert.equal(grouped(n), want, String(n));
  }
  for (const [s, want] of [
    [null, "–"], [0, "0.0 s"], [12.34, "12.3 s"], [59.94, "59.9 s"], [59.96, "1 min 00 s"], [245, "4 min 05 s"],
    [414.95, "6 min 55 s"], [3599.4, "59 min 59 s"], [3599.6, "1 h 00 min"], [7620, "2 h 07 min"], [90000, "25 h 00 min"],
  ]) {
    assert.equal(duration(s), want, String(s));
  }
  assert.equal(nats(null), "–");
  assert.equal(nats(1.49), "1.4900 nats = 2.150 bits");
  assert.equal(nats(Math.LN2), "0.6931 nats = 1.000 bits");
  assert.equal(perByte(null, 1.5), "–");
  assert.equal(perByte(1.5, 1.5), "1.5000 nats = 2.250 bits per byte");
  assert.equal(perByte(Math.LN2, 1 / Math.LN2), "0.6931 nats = 1.000 bits per byte");
});

test("the run panel of a status in each state", () => {
  const dashes = {perSec: "–", elapsed: "–", left: "–", evaluating: "–", at: "–", train: "–", val: "–", note: "–"};
  const {statuses} = page;
  for (const [name, want] of [
    ["empty", {...dashes, state: "no model yet: build one", steps: "–", params: "–", baseline: "–", command: "–"}],
    ["ready", {
      ...dashes, state: "built, not trained", steps: "0 of 50,000", params: "50,769",
      baseline: "2.4547 nats = 3.682 bits per byte", command: "go run ./cmd/mlp",
    }],
    ["training", {
      state: "training", steps: "1,234 of 50,000", perSec: "117.5 steps/s", elapsed: "10.5 s", left: "6 min 55 s",
      evaluating: "8.9%", at: "step 1,000", train: "1.6000 nats = 2.000 bits per byte", val: "1.6500 nats = 2.475 bits per byte",
      params: "150,913", baseline: "2.4547 nats = 3.682 bits per byte", command: statuses.training.command, note: "–",
    }],
    ["stopped", {
      state: "done", steps: "1,234 of 50,000", perSec: "84.5 steps/s", elapsed: "14.6 s", left: "–",
      evaluating: "25.3%", at: "step 1,234", train: "1.5500 nats = 1.938 bits per byte", val: "1.6125 nats = 2.419 bits per byte",
      params: "150,913", baseline: "2.4547 nats = 3.682 bits per byte", command: statuses.stopped.command,
      note: statuses.stopped.note,
    }],
    ["diverged", {
      ...dashes, state: "done", steps: "7 of 50,000", perSec: "140.0 steps/s", elapsed: "0.1 s", evaluating: "0.0%",
      at: "step 7", params: "50,769", baseline: "2.4547 nats = 3.682 bits per byte", command: "go run ./cmd/mlp -lr 30",
      note: "diverged at step 7: the minibatch loss is not finite",
    }],
    // A checkpoint loaded has a last point, but no time until it is resumed.
    ["loaded", {
      ...dashes, state: "done", steps: "1,000 of 3,300", at: "step 1,000", train: "2.1250 nats = 2.656 bits per byte",
      val: "2.0625 nats = 3.094 bits per byte", params: "1,350,400", baseline: "3.5151 nats = 5.273 bits per byte",
      command: statuses.loaded.command, note: statuses.loaded.note,
    }],
  ]) {
    assert.deepEqual(runText(statuses[name]), want, name);
  }
  // A chat model that replies is done with its run, and has no counted bigram.
  assert.equal(runText(statuses.replying).state, "replying in the conversation");
  assert.equal(runText(statuses.replying).baseline, "–");
  // A GPT training on the GPU (Device of studio.go).
  assert.equal(runText(statuses.gpt).command, "go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -gpu");
  assert.equal(runText({...statuses.training, state: "stopping"}).state, "stopping: evaluating the last point");
  assert.equal(runText({...statuses.empty, state: "paused"}).state, "paused"); // a state the page does not know
});

test("the row of each run that has ended, and the most runs that can be ticked", () => {
  const {stopped, diverged} = page.statuses;
  assert.deepEqual(stopped.runs.map(runRow), [
    {
      n: "1", corpus: "shakespeare", shape: "n = 8, d = 16, H = 256, tanh", opt: "sgd", lr: "0.3",
      steps: "50,000 of 50,000", val: "2.6533", note: "done: 50000 steps", command: "go run ./cmd/mlp",
    },
    {
      n: "2", corpus: "shakespeare", shape: "n = 8, d = 16, H = 128, L = 8, residual, LayerNorm, gelu", opt: "adamw",
      lr: "0.003", steps: "1,234 of 50,000", val: "2.4188", note: stopped.note, command: stopped.command,
    },
  ]);
  assert.deepEqual(runRow(diverged.runs[0]), {
    n: "1", corpus: "shakespeare", shape: "n = 8, d = 16, H = 256, tanh", opt: "sgd", lr: "30", steps: "7 of 50,000",
    val: "–", note: "diverged at step 7: the minibatch loss is not finite", command: "go run ./cmd/mlp -lr 30",
  });
  assert.equal(maxCompare, page.maxCompare);
});

test("the pieces of a score: a line break shown, the heat up to ln V, and null as a dash", () => {
  assert.deepEqual(scorePieces(page.scores.trained), [
    {text: "T", heat: 60, title: '"T": 2.50 nats, p = 0.082'},
    {text: "o", heat: 18, title: '"o": 0.75 nats, p = 0.47'},
    {text: " ", heat: 3, title: '" ": 0.13 nats, p = 0.88'},
    {text: "b", heat: 72, title: '"b": 3.00 nats, p = 0.050'},
    {text: "e", heat: 12, title: '"e": 0.50 nats, p = 0.61'},
    {text: "↵\n", heat: 100, title: '"\\n": 6.00 nats, p = 0.0025'},
  ]);
  assert.deepEqual(scorePieces(page.scores.diverged), [
    {text: "T", heat: null, title: '"T": –'},
    {text: "o", heat: null, title: '"o": –'},
  ]);
  const {uniform} = page.scores.trained;
  const heat = (loss) => scorePieces({pieces: ["a"], tokens: [1], loss: [loss], uniform})[0].heat;
  assert.deepEqual([0, uniform / 2, uniform, 2 * uniform, 1e-3].map(heat), [0, 50, 100, 100, 0]);
});

test("the pieces of a score on tokens: several tokens over a piece, its heat a share of as many guesses", () => {
  const {tokens} = page.scores;
  assert.equal(tokens.unit, "token");
  assert.deepEqual(scorePieces(tokens), [
    {text: "the", heat: 7, title: '"the": 0.50 nats, p = 0.61'},
    {text: "ł", heat: 36, title: '"ł": 5.00 nats, p = 0.0067, 2 tokens'},
    {text: "↵\n", heat: 14, title: '"\\n": 1.00 nats, p = 0.37'},
    {text: "↵\n↵\n", heat: 7, title: '"\\n\\n": 0.50 nats, p = 0.61'},
    {text: "🙂", heat: 100, title: '"🙂": 40.00 nats, p = 4.2e-18, 4 tokens'},
  ]);
  const nulled = {...tokens, loss: tokens.loss.map(() => null)};
  assert.deepEqual(scorePieces(nulled)[1], {text: "ł", heat: null, title: '"ł": –, 2 tokens'});
});

test("the message of an answer that failed", () => {
  for (const [code, text, want] of [
    [400, '{"error":"batch = 0, want ≥ 1"}\n', "batch = 0, want ≥ 1"],
    [409, '{"error":"studio: not allowed in this state: train while empty (train needs ready)"}\n',
      "studio: not allowed in this state: train while empty (train needs ready)"],
    [415, "studio: a POST carries application/json\n", "studio: a POST carries application/json"],
    [403, '{"error":1}', '{"error":1}'],
    [500, "null", "null"],
    [502, "", "HTTP 502"],
  ]) {
    assert.equal(failure(code, text), want, text);
  }
});

test("the page has an element for each thing that logic.mjs gives app.js", () => {
  const html = read("./index.html"), app = read("./app.js"), all = (re, text) => [...text.matchAll(re)].map((m) => m[1]);
  // The recipe form's inside: from its tag to its own end.
  const open = '<form name="recipe">', start = html.indexOf(open) + open.length;
  const form = html.slice(start, html.indexOf("</form>", start));
  // The recipe's fields, and the switch of the device that Train and Resume run on, which is not the recipe's.
  assert.deepEqual(all(/name="([^"]+)"/g, form).sort(), [...Object.keys(fields), "gpu"].sort(), "the recipe form's inputs");
  // The session's bar repeats some of the run panel's fields (D3 of tasks/07b-studio-ux.md).
  assert.deepEqual(new Set(all(/data-run="([^"]+)"/g, html)), new Set(Object.keys(runText(page.statuses.training))),
    "the run panel's elements");
  assert.deepEqual(all(/data-action="([^"]+)"/g, html), buttons, "the buttons");
  // A panel for each tab, and a link to each in the nav, in the same order.
  const tabs = all(/data-tab="([^"]+)"/g, html), nav = html.slice(html.indexOf("<nav"), html.indexOf("</nav>"));
  assert.deepEqual(tabs, ["train", "sample", "chat"], "the tabs");
  assert.deepEqual(all(/href="#([^"]+)"/g, nav), tabs, "the links to the tabs");
  assert.deepEqual(tabs.map((tab) => tabOf(`#${tab}`)), tabs, "the tab that each link shows");
  // The page as served, before the glue runs, shows the tab of no fragment.
  assert.deepEqual(all(/data-tab="([^"]+)"(?![^>]*hidden)/g, html), [tabOf("")], "the tab shown as served");
  assert.deepEqual(all(/href="#([^"]+)"[^>]*aria-current="page"/g, nav), [tabOf("")], "the link current as served");
  // Every element that app.js finds by its id, and every form by its name.
  for (const id of new Set(all(/\$\("([^"]+)"\)/g, app))) {
    assert.ok(html.includes(`id="${id}"`), `app.js finds #${id}, which index.html does not have`);
  }
  for (const name of all(/document\.forms\.(\w+)/g, app)) {
    assert.ok(html.includes(`<form name="${name}">`), `app.js finds the form ${name}, which index.html does not have`);
  }
  assert.deepEqual(all(/data-field="([^"]+)"/g, html).sort(), Object.keys(runRow(page.statuses.stopped.runs[0])).sort(),
    "the row of a run");
  // The template of the block of the last sample and of the last score, which
  // app.js copies for each model, the session's and then GPT-2's, with the
  // parts that it fills (step 10 of tasks/10-gpt2.md).
  assert.deepEqual(Object.keys(models), ["", "gpt2"], "the models, in the order of their blocks");
  for (const [kind, parts] of [["drawn", ["by", "prompt", "text"]], ["scored", ["by", "mean", "unit", "bits", "uniform", "score"]]]) {
    const blocks = [...html.matchAll(new RegExp(`<template id="${kind}"><div class="${kind}" hidden>(.*?)</div></template>`, "gs"))];
    assert.equal(blocks.length, 1, `the template ${kind}`);
    assert.deepEqual(all(/class="([^"]+)"/g, blocks[0][1]).filter((c) => c !== "muted").sort(),
      (kind === "drawn" ? ["sample", ...parts] : parts).sort(), `the parts of ${kind}`);
  }
  // Each column's heading over its field: the first column is the tick box.
  const head = html.slice(html.indexOf('<table id="runs">'), html.indexOf("</thead>"));
  const row = all(/data-field="([^"]+)"/g, html.slice(html.indexOf('<template id="run">'), html.indexOf('class="detail"')));
  assert.deepEqual(all(/<th[^>]*>([^<]*)<\/th>/g, head).map((heading, i) => [heading, row[i - 1]]), [
    ["", undefined], ["run", "n"], ["corpus", "corpus"], ["model", "shape"], ["optimizer", "opt"], ["η", "lr"],
    ["steps", "steps"], ["val loss", "val"],
  ], "the columns of the list of runs");
});

test("a chart's URL", () => {
  assert.equal(chartURL("loss", 1), "/chart/loss.svg?v=1");
  assert.equal(chartURL("rate", 12), "/chart/rate.svg?v=12");
  assert.equal(compareURL([3], 7), "/chart/compare.svg?runs=3&v=7");
  assert.equal(compareURL(["1", "4", "12"], 8), "/chart/compare.svg?runs=1,4,12&v=8");
});

test("the tab that a URL's fragment names, and Train for any other", () => {
  for (const [hash, want] of [
    ["#train", "train"], ["#sample", "sample"], ["#chat", "chat"], ["", "train"], ["#", "train"], ["#score", "train"], ["#Sample", "train"],
    ["#sample/", "train"], ["#recipe", "train"],
  ]) {
    assert.equal(tabOf(hash), want, hash);
  }
});

test("the body of a question, and of Again, which has none", () => {
  const values = {text: " What is a prime?\n", temp: " 1", topp: "0.95", seed: "7"};
  assert.deepEqual(chatBody("say", values), {text: " What is a prime?\n", seed: 7, temp: 1, topp: 0.95});
  assert.deepEqual(chatBody("again", values), {seed: 7, temp: 1, topp: 0.95});
  assert.deepEqual(chatBody("say", {text: "", temp: "-1", topp: "2", seed: "0"}), {text: "", seed: 0, temp: -1, topp: 2},
    "what the server refuses, a blank question among it, is the server's to refuse");
  for (const [key, text, message] of [
    ["seed", "-1", /^seed: want a whole number/], ["temp", "", /^temp: want a number, not ""/], ["topp", "0,95", /^topp: want a number/],
  ]) {
    assert.throws(() => chatBody("again", {...values, [key]: text}), {message}, `${key} ${text}`);
  }
});

test("the page starts from the sampler that phase 12 picked, and from the seed of a conversation without replies", () => {
  const html = read("./index.html"), form = html.slice(html.indexOf('<form name="chat">'));
  const values = Object.fromEntries(["temp", "topp", "seed"].map((key) =>
    [key, form.match(new RegExp(`<input name="${key}" value="([^"]*)"`))[1]]));
  assert.deepEqual(chatBody("again", values), {seed: nextSeed([]), temp: 1, topp: 0.95});
});

test("Enter sends, Shift+Enter breaks the line, and an Enter that composes a character does neither", () => {
  const key = {key: "Enter", shiftKey: false, isComposing: false};
  assert.equal(sends(key), true);
  assert.equal(sends({...key, shiftKey: true}), false);
  assert.equal(sends({...key, isComposing: true}), false);
  assert.equal(sends({...key, key: "a"}), false);
});

// The events of page.streams as the page should read them.
const read12 = {new: 12, held: 1, dropped: 2};
const streamed = {
  reply: [
    {name: "start", data: read12}, {name: "text", data: {text: "No"}}, {name: "text", data: {text: "\n\nevent: end\n"}},
    {name: "text", data: {text: "zażółć 🙂 \u2028"}}, {name: "end", data: page.turns[3]},
  ],
  error: [{name: "start", data: read12}, {name: "error", data: {error: "a reply: the logits are not finite"}}],
};

test("a stream of events is read the same wherever its bytes are cut", () => {
  for (const [name, want] of Object.entries(streamed)) {
    const bytes = new TextEncoder().encode(page.streams[name]);
    const readAll = (chunks) => {
      const reader = eventReader();
      return chunks.flatMap((chunk) => reader(chunk));
    };
    assert.deepEqual(readAll([bytes]), want, `${name}, whole`);
    for (let i = 0; i <= bytes.length; i++) {
      assert.deepEqual(readAll([bytes.slice(0, i), bytes.slice(i)]), want, `${name}, cut at byte ${i}`);
    }
    for (const size of [1, 2, 3, 7, 64]) {
      const chunks = Array.from({length: Math.ceil(bytes.length / size)}, (_, i) => bytes.slice(i * size, (i + 1) * size));
      assert.deepEqual(readAll(chunks), want, `${name}, in chunks of ${size}`);
    }
  }
});

test("an event comes with its last byte, and not before; two readers share nothing", () => {
  const bytes = new TextEncoder().encode(page.streams.error), end = page.streams.error.indexOf("\n\n") + 2;
  const one = eventReader(), other = eventReader();
  assert.deepEqual(one(bytes.slice(0, end - 1)), []);
  assert.deepEqual(other(bytes.slice(0, end)), [streamed.error[0]]);
  assert.deepEqual(one(bytes.slice(end - 1, end)), [streamed.error[0]]);
  assert.deepEqual(one(new Uint8Array()), []);
});

test("the line under a reply: its tokens, its speed if it is known, and an end that is not the model's own", () => {
  const [, long, , short] = page.turns;
  assert.equal(replyText(long), "999 tokens, 51 a second, ran out of room");
  assert.equal(replyText(short), "1 token");
  const ended = (end) => replyText({tokens: 148, reply: {...long.reply, end}});
  const want = {
    open: ", ran out of room", "end of turn": "", "end of text": ", ended by <|endoftext|>", "role token": ", ended by a role's token",
    halted: ", stopped by you",
  };
  assert.deepEqual(page.ends.toSorted(), Object.keys(want).sort(), "every way that the server's replies end");
  for (const end of page.ends) {
    assert.equal(ended(end), `148 tokens, 51 a second${want[end]}`, end);
  }
  assert.equal(ended("Stop(9)"), "148 tokens, 51 a second, Stop(9)", "an end that the page does not know");
  assert.equal(replyText({tokens: 0, reply: {...short.reply, end: "halted"}}), "0 tokens, stopped by you");
  assert.equal(replyText({tokens: 1234, reply: short.reply}), "1,234 tokens");
});

test("the model that replies is the one loaded: GPT-2 is named for its fine-tunes alone", () => {
  const {replying, loaded, empty} = page.statuses, {base, ...own} = replying.recipe;
  assert.equal(base, "gpt2");
  const people = "on English conversations that people wrote for Open Assistant.";
  const tuned = {
    author: "GPT-2, fine-tuned",
    about: `This is a conversation with GPT-2, OpenAI's model of 2019, trained further ${people} It has 124,442,112 parameters.`,
  };
  assert.deepEqual(chatModel(replying), tuned);
  assert.deepEqual(chatModel({...replying, recipe: {...replying.recipe, lora: 8}}), tuned, "a LoRA's is GPT-2 too");
  assert.deepEqual(chatModel({...replying, recipe: own, params: 1625184}), {
    author: "GPT, trained here",
    about: `This is a conversation with a GPT trained from random weights ${people} It has 1,625,184 parameters.`,
  });
  for (const st of [loaded, empty]) { // a model of stories, and none
    assert.deepEqual(chatModel(st), {author: "", about: ""}, st.state);
  }
  // What the page says of every chat model names none as the one that replies.
  const html = read("./index.html"), intro = html.slice(html.indexOf('<div id="chat-intro">'), html.indexOf('<div id="turns"'));
  assert.match(intro, /<p id="chat-model"><\/p>/);
  assert.doesNotMatch(intro, /GPT/);
  assert.match(intro, /phase 12's final\s+model/, "the numbers are said to be of one model");
});

test("the rows of a conversation: who wrote each turn, its text as it is, and the turns no longer read", () => {
  const [q1, a1, q2, a2] = page.turns, you = {role: "user", who: "You", line: ""};
  const model = {role: "assistant", who: "a model"};
  assert.deepEqual(turnRows(page.turns, 2, "x", "a model"), [
    {...you, text: q1.text, unread: true}, {...model, text: a1.text, line: replyText(a1), unread: true},
    {...you, text: q2.text, unread: false}, {...model, text: a2.text, line: replyText(a2), unread: false},
  ]);
  assert.ok(turnRows(page.turns, 0, "x", "a model").every((row) => !row.unread));
  // A question that waits has the row of its reply, empty, with the line given.
  assert.deepEqual(turnRows([q1, a1, q2], 2, "replying", "a model").slice(2),
    [{...you, text: q2.text, unread: false}, {...model, text: "", line: "replying", unread: false}]);
  assert.deepEqual(turnRows([q1], 0, "", "a model").map((row) => row.role), ["user", "assistant"]);
  assert.deepEqual(turnRows([], 0, "x", "a model"), []);
});

test("the line in the place of a reply that has not come", () => {
  assert.equal(waitingText("replying", true), "replying");
  assert.equal(waitingText("done", true), "replying", "the status comes after the reply's first event");
  assert.equal(waitingText("replying", false), "replying on another page: the text shows here once it ends");
  assert.equal(waitingText("done", false), "no reply: Again draws one");
});

test("the last reply of a conversation, and the seed after it", () => {
  const [q1, a1, q2, a2] = page.turns;
  for (const [turns, last, seed] of [
    [[], undefined, 1], [[q1], undefined, 1], [[q1, a1], a1.reply, 8], [[q1, a1, q2], a1.reply, 8], [[q1, a1, q2, a2], a2.reply, 9],
  ]) {
    assert.deepEqual(lastReply(turns), last, `${turns.length} turns`);
    assert.equal(nextSeed(turns), seed, `${turns.length} turns`);
  }
});

test("the line on the window", () => {
  assert.equal(windowText(1024, undefined),
    "The model reads a window of 1,024 tokens, which what was said, the question and the reply share.");
  assert.equal(windowText(1024, {new: 33, held: 390, dropped: 2}),
    "Before its last reply the model read 423 tokens, 33 of them new, which left the reply 601 of its window of 1,024.");
  assert.equal(windowText(4096, {new: 1100, held: 0, dropped: 0}),
    "Before its last reply the model read 1,100 tokens, 1,100 of them new, which left the reply 2,996 of its window of 4,096.");
});

test("the page follows a reply from the end of the box, and not once the user has scrolled up", () => {
  const box = (scrollTop) => ({scrollTop, clientHeight: 400, scrollHeight: 1000});
  for (const [last, top, want] of [
    [600, 600, true], [600, 599.5, true], [600, 599, true], [600, 598, false], [600, 560, false], [600, 0, false], // up
    [500, 535, false], [500, 536, true], [500, 590, true], [598, 600, true], [0, 300, false], // down
    [590, 590, false],
  ]) {
    assert.equal(atEnd(box(top), last), want, `from ${last} to ${top} of 600`);
  }
  assert.equal(atEnd({scrollTop: 0, clientHeight: 400, scrollHeight: 400}, 200), true, "a box that no longer scrolls");
});
