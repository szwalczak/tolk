// The pure logic of the studio's page (D2 of tasks/05b-studio.md): the recipe
// form's values and the recipe they make, the fields that a choice shows, the
// options of a select that the model decides, the buttons that a status
// enables, a status as the text of the run panel, a run that has ended as a row
// of the list of runs, the pieces of a text scored and the model that drew or
// scored it, an answer's error, the charts' URLs, the tab that a URL's fragment
// names, and the help's line of which choices read a field; and of the Chat tab
// (step 6 of tasks/13-conversation.md), the body of a question, the events of its
// reply, the model that replies, the turns as the page shows them, and the line on
// the window.
// It has no DOM and no network, so that node --test runs it
// (logic.test.mjs); app.js is the glue that calls it.

// fields maps each field of a recipe (D4), in the order of recipe.Recipe, to
// the kind of value it holds. The key is the flag's name, the recipe's JSON key
// and the name of the form's input. A "choice" is a select's text, a "bool" a
// checkbox, an "int" a whole number from 0 to 2⁵³ − 1 (whole), and a "float" any
// finite number (float).
export const fields = {
  corpus: "choice", cut: "int", "train-frac": "float", vocab: "int",
  model: "choice", context: "int", emb: "int", layers: "int", heads: "int", untied: "bool", dropout: "float", hidden: "int",
  norm: "choice", residual: "bool", gain: "float", act: "choice", pos: "choice", "kv-heads": "int",
  opt: "choice", lr: "float", momentum: "float", beta2: "float", l2: "float", wd: "float",
  sched: "choice", drop: "float", warmup: "int",
  clip: "float", batch: "int", accum: "int", steps: "int", every: "int", eval: "int", seed: "int",
};

// readBy maps each setting that only some models, optimizers or schedules
// read to the choice that decides it and the values of that choice that read
// it. recipe.Check wants the others to leave it 0 (D4). Both models read norm
// and act, each with options of its own (optionsBy).
const readBy = {
  vocab: ["model", "gpt"],
  heads: ["model", "gpt"],
  untied: ["model", "gpt"],
  dropout: ["model", "gpt"],
  hidden: ["model", "mlp"],
  residual: ["model", "mlp"],
  gain: ["model", "mlp"],
  pos: ["model", "gpt"],
  "kv-heads": ["model", "gpt"],
  momentum: ["opt", "sgd"],
  beta2: ["opt", "adam", "adamw"],
  l2: ["opt", "sgd", "adam"],
  wd: ["opt", "adamw"],
  drop: ["sched", "drop"],
  warmup: ["sched", "cosine"],
};

// optionsBy maps each select whose options the model decides to the options
// of each model, as [value, text] pairs in order, the first its default (D3
// and D16 of tasks/11-modern.md): an MLP's norm and activation, phase 4's
// first, and a GPT's, GPT-2's first, whose value is "" (recipe.Recipe). A GPT's
// LayerNorm and GELU show as an MLP's do, "layer" and "gelu". Every other
// select has its options in index.html, or the corpora from the server.
const optionsBy = {
  norm: {mlp: [["none", "none"], ["layer", "layer"], ["batch", "batch"]], gpt: [["", "layer"], ["rms", "rms"]]},
  act: {mlp: [["tanh", "tanh"], ["gelu", "gelu"]], gpt: [["", "gelu"], ["swiglu", "swiglu"]]},
};

// options returns the options of the select key for a recipe of model, as
// [value, text] pairs, the first the model's default; undefined for a select
// whose options the model does not decide.
export function options(key, model) {
  return optionsBy[key]?.[model];
}

// switched returns the form's values after its model has changed to
// values.model: each select whose options the model decides keeps its value if
// that is one of the model's options, and takes the model's default
// otherwise. An MLP's and a GPT's options share no value, so choosing the other
// model starts from its defaults, as its other fields do (unread).
export function switched(values) {
  const v = {...values};
  for (const key of Object.keys(optionsBy)) {
    const list = options(key, v.model);
    if (!list.some(([value]) => value === v[key])) {
      v[key] = list[0][0];
    }
  }
  return v;
}

// reads reports whether a recipe with the choices of values (a recipe, or
// the form's values) reads the field key: every field but the settings of
// the models, optimizers and schedules that values does not choose. The form
// shows only the fields that it reads (D12).
export function reads(key, values) {
  const by = readBy[key];
  return by === undefined || by.slice(1).includes(values[by[0]]);
}

// readWith returns the line that ends the help's entry of the field key, the
// choices that read it in words: "Read only with model = gpt." or "Read only
// with opt = adam or adamw."; for a select whose options the model decides,
// those of each model: "Takes none, layer or batch with model = mlp, and layer
// or rms with model = gpt."; and "" for any other field, which every recipe
// reads with the same options. It is made from readBy and optionsBy, as the
// form's fields are hidden and its options put in, so that the help and the
// form never disagree (D4 of tasks/07b-studio-ux.md).
export function readWith(key) {
  const by = readBy[key], byModel = optionsBy[key];
  if (by !== undefined) {
    return `Read only with ${by[0]} = ${or(by.slice(1))}.`;
  }
  if (byModel !== undefined) {
    const each = Object.entries(byModel).map(([model, list]) => `${or(list.map(([, text]) => text))} with model = ${model}`);
    return `Takes ${each.join(", and ")}.`;
  }
  return "";
}

// or joins words as a sentence lists choices: "a", "a or b", "a, b or c".
function or(words) {
  return words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} or ${words.at(-1)}`;
}

// zero is what a recipe holds in a field of each kind that it does not read,
// and recipe.Check refuses anything else (D4). A "choice" is "", since JSON's 0
// does not decode as a string.
const zero = {choice: "", bool: false, int: 0, float: 0};

// unread is what the form shows in a field that its recipe does not read,
// so that choosing the model, optimizer or schedule that reads it starts from
// that choice's default, for the fields whose default is not zero's (D4):
// 0.999 for β₂ (optim.AdamBeta2), 0.8 for drop, 4 heads (recipe.Phase7), and
// phase 4's H. The norm and the activation, which both models read, start
// from their model's default by switched.
const unread = {beta2: 0.999, drop: 0.8, heads: 4, hidden: 256};

// formValues returns the form's values for the recipe r, as its inputs hold
// them: true or false for a "bool", and text for the others, which recipe
// reads back as r. A field that r does not read, and so holds zero's value,
// shows unread's value instead, or zero's if it has none.
export function formValues(r) {
  const values = {};
  for (const [key, kind] of Object.entries(fields)) {
    const v = reads(key, r) ? r[key] : unread[key] ?? zero[kind];
    values[key] = kind === "bool" ? v : String(v);
  }
  return values;
}

// recipe returns the recipe of the form's values (formValues): each field
// that the choices read as a value of its kind, and zero's value of that kind
// for each that they do not, whatever the form holds there (D4). It throws an
// Error that names the field for text that is not a number of its kind, and
// checks nothing else: the ranges are recipe.Check's, which the server answers
// with a 400.
export function recipe(values) {
  const r = {};
  for (const [key, kind] of Object.entries(fields)) {
    if (!reads(key, values)) {
      r[key] = zero[kind];
    } else if (kind === "int") {
      r[key] = whole(key, values[key]);
    } else if (kind === "float") {
      r[key] = float(key, values[key]);
    } else {
      r[key] = values[key];
    }
  }
  return r;
}

// whole returns text as a whole number from 0 to 2⁵³ − 1, the largest that a
// JavaScript number holds exactly, so that a seed reaches the server's
// uint64 as it was typed. It allows spaces around the digits and a "+", and
// throws an Error that names the field otherwise.
export function whole(name, text) {
  const t = text.trim(), x = Number(t);
  if (!/^\+?\d+$/.test(t) || !Number.isSafeInteger(x)) {
    throw new Error(`${name}: want a whole number from 0 to ${Number.MAX_SAFE_INTEGER}, not ${JSON.stringify(text)}`);
  }
  return x;
}

// float returns text as a finite number, written in decimal with an optional
// exponent ("3e-3"), with spaces around it allowed. It throws an Error that
// names the field otherwise: for "", "1,5", "0x10", "Infinity", or a number
// beyond float64, which JSON would send as null.
export function float(name, text) {
  const t = text.trim(), x = Number(t);
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) || !Number.isFinite(x)) {
    throw new Error(`${name}: want a number, not ${JSON.stringify(text)}`);
  }
  return x;
}

// sampleBody returns the body of /api/sample of the model, a Source of
// studio.go ("" for the session's, "gpt2" for GPT-2), for the sample form's
// values {prompt, n, seed, temp, topk, topp}: the prompt as it is, n, the seed
// and top-k as whole numbers (whole), and the temperature and top-p as numbers
// (float), which it throws for. The bounds of n and of the prompt, and the
// sampler's, are the server's (D10, and D14 of tasks/09-inference.md).
export function sampleBody(values, model) {
  return {
    model, prompt: values.prompt, n: whole("n", values.n), seed: whole("seed", values.seed),
    temp: float("temp", values.temp), topk: whole("topk", values.topk), topp: float("topp", values.topp),
  };
}

// models names each Source of studio.go, as a sample or a score says what
// drew or scored it (by), in the order in which the page shows their blocks.
export const models = {"": "the session's model", gpt2: "GPT-2"};

// by returns what drew a sample or scored a text, in the words of "Drawn …"
// and "Scored …": the session's model at the steps it had done, "at step
// 1,234", or "by GPT-2" (step 10 of tasks/10-gpt2.md).
export function by(model, step) {
  return model === "" ? `at step ${grouped(step)}` : `by ${models[model] ?? model}`;
}

// allowed maps each state of a session to the actions that it allows (D3,
// D7), as needs does in studio.go, with Stop while training and the Chat tab's
// Stop, "halt", while replying. The page enables only their buttons; the server
// refuses the others with a 409. A sample or a score of GPT-2, "gpt2", is
// allowed in every state (step 10 of tasks/10-gpt2.md) but replying, which
// allows no action that needs a model (D7 of tasks/13-conversation.md).
const allowed = {
  empty: ["build", "load", "gpt2"],
  ready: ["build", "train", "sample", "score", "load", "gpt2"],
  training: ["stop", "sample", "score", "gpt2"],
  stopping: ["sample", "score", "gpt2"],
  done: ["build", "resume", "sample", "score", "save", "load", "gpt2", "say", "again", "new"],
  replying: ["halt"],
};

// allows reports whether a session in state allows action: "build",
// "train", "resume", "stop", "sample", "score", "save", "load" or "gpt2", or of
// the Chat tab "say", "halt", "again" or "new".
export function allows(state, action) {
  return allowed[state]?.includes(action) ?? false;
}

// enabled reports whether the page enables the button of action for the
// status st and a conversation of said turns: an action that its state allows,
// with three limits of the server's. Resume is for a model that can go on, as
// Status.Resumable says: one that has steps left and has not diverged (step 12
// of tasks/08-tinystories.md). Say, Again and New are for a model that can hold a
// conversation, as Status.Chat says (D1 of tasks/13-conversation.md). And Again
// needs a question, and New a turn to forget.
export function enabled(st, action, said) {
  const begun = st.chat && said > 0, also = {resume: st.resumable, say: st.chat, again: begun, new: begun};
  return allows(st.state, action) && (also[action] ?? true);
}

const dash = "–"; // a number that is not known, or null in JSON (D10)

// grouped returns the whole number n with its digits in groups of three:
// "50,000".
export function grouped(n) {
  return String(n).replace(/\B(?=(\d{3})+$)/g, ",");
}

// progress returns step steps done of steps: "1,234 of 50,000".
function progress(step, steps) {
  return `${grouped(step)} of ${grouped(steps)}`;
}

// duration returns s seconds as text, rounded to its last unit: "12.3 s"
// below a minute, "4 min 05 s" below an hour, and "2 h 07 min" from then on;
// a dash for null.
export function duration(s) {
  if (s === null) {
    return dash;
  }
  if (Math.round(s * 10) < 600) {
    return `${s.toFixed(1)} s`;
  }
  const pad = (n) => String(n).padStart(2, "0");
  const sec = Math.round(s);
  if (sec < 3600) {
    return `${Math.floor(sec / 60)} min ${pad(sec % 60)} s`;
  }
  const min = Math.round(s / 60);
  return `${Math.floor(min / 60)} h ${pad(min % 60)} min`;
}

// nats returns a loss of x nats per character with its bits per character:
// "1.4900 nats = 2.150 bits"; a dash for null.
export function nats(x) {
  return x === null ? dash : `${x.toFixed(4)} nats = ${(x / Math.LN2).toFixed(3)} bits`;
}

// bits returns a loss of x bits, as Score.Bits gives a text's for each byte:
// "0.831 bits"; a dash for null.
export function bits(x) {
  return x === null ? dash : `${x.toFixed(3)} bits`;
}

// perByte returns a loss of x nats per character with its bits per byte, as
// cmd/mlp's report writes them, the one loss that compares across tokenizers
// (D16 of tasks/06-bpe.md): "1.7931 nats = 2.400 bits per byte"; a dash for
// null. bits is what Go says 1 nat is at the positions of x (Status.ValBits).
export function perByte(x, bits) {
  return x === null ? dash : `${x.toFixed(4)} nats = ${(x * bits).toFixed(3)} bits per byte`;
}

// states says what each state of a session means (D3), for the run panel.
const states = {
  empty: "no model yet: build one",
  ready: "built, not trained",
  training: "training",
  stopping: "stopping: evaluating the last point",
  done: "done",
  replying: "replying in the conversation",
};

// runText returns what the run panel shows of the status st, as /api/status
// and the events send it (D10, D12): a text for each of the panel's fields,
// under the keys of its elements' data-run. The numbers of a session without
// a model are dashes. The times and the rate are known once the run has
// started (Elapsed above 0), the time left while it trains, and the losses
// at the log's last point once it has one.
export function runText(st) {
  const model = st.recipe !== null, started = st.elapsed > 0, last = st.last ?? {};
  const known = (ok, f) => (ok ? f() : dash);
  return {
    state: states[st.state] ?? st.state,
    steps: known(model, () => progress(st.step, st.steps)),
    perSec: known(started, () => `${st.perSec.toFixed(1)} steps/s`),
    elapsed: known(started, () => duration(st.elapsed)),
    left: duration(st.left),
    evaluating: known(started, () => `${(100 * st.evaluating).toFixed(1)}%`),
    at: known(st.last !== null, () => `step ${grouped(last.step)}`),
    train: perByte(last.train ?? null, st.trainBits),
    val: perByte(last.val ?? null, st.valBits),
    params: known(model, () => grouped(st.params)),
    baseline: known(model, () => perByte(st.baseline, st.valBits)),
    command: st.command || dash,
    note: st.note || dash,
  };
}

// maxCompare is the most runs that the compare chart draws (D15), as
// maxCompare in charts.go: the page lets no more be ticked.
export const maxCompare = 8;

// runRow returns what the list of runs shows of a run that has ended, as
// Status.Runs sends it (D15): a text for each of the row's fields, under the
// keys of its elements' data-field. They are the run's number, its corpus,
// its model's shape, its optimizer and rate, its steps done of its recipe's,
// its last val loss in bits per byte, as the compare chart draws it (a dash for
// null: a run that diverged), its note and its command line.
export function runRow(run) {
  return {
    n: String(run.n),
    corpus: run.recipe.corpus,
    shape: run.shape,
    opt: run.recipe.opt,
    lr: String(run.recipe.lr),
    steps: progress(run.steps, run.recipe.steps),
    val: run.val === null ? dash : (run.val * run.valBits).toFixed(4),
    note: run.note,
    command: run.command,
  };
}

// scorePieces returns what the page shows of each piece of a score, as
// /api/score sends it (D18, step 11 of tasks/07-gpt.md):
//   - text: the piece, each line break as "↵" before the break itself, so that
//     its color shows;
//   - heat: how red it shows, its loss as a share of a uniform guess's, which is
//     ln V for each of its tokens, in whole percent from 0 to 100, at which it
//     stays past that; null for a loss of null (a model that diverged);
//   - title: the piece in quotes, its loss in nats and the probability that the
//     model gave it, p = e^−loss, and its tokens if it has several: "\"e\": 0.42
//     nats, p = 0.66" or "\"ł\": 5.00 nats, p = 0.0067, 2 tokens".
export function scorePieces(score) {
  return score.pieces.map((piece, i) => {
    const loss = score.loss[i], tokens = score.tokens[i], quoted = JSON.stringify(piece);
    const several = tokens > 1 ? `, ${tokens} tokens` : "";
    return {
      text: piece.replaceAll("\n", "↵\n"),
      heat: loss === null ? null : Math.round(100 * Math.min(1, loss / (tokens * score.uniform))),
      title: `${quoted}: ${loss === null ? dash : `${loss.toFixed(2)} nats, p = ${Math.exp(-loss).toPrecision(2)}`}${several}`,
    };
  });
}

// failure returns the message of an answer that is not 2xx, with the status
// code code and the body text: the "error" of the API's JSON (D10); or else
// the text itself, as guard and the mux send it (403, 404, 405, 415); or else
// the code.
export function failure(code, text) {
  try {
    const e = JSON.parse(text).error;
    if (typeof e === "string") {
      return e;
    }
  } catch {
    // not JSON: the text itself
  }
  return text.trim() || `HTTP ${code}`;
}

// chartURL returns the URL of the chart name (D9): "loss", "norm" or "rate".
// The version only makes the URL new, so that the browser fetches the chart
// again instead of showing the image it has (D2).
export function chartURL(name, version) {
  return `/chart/${name}.svg?v=${version}`;
}

// compareURL returns the URL of the compare chart of the runs numbered runs
// (D15), in their order. The version makes it new as chartURL's does: a
// studio started again numbers its runs from 1 again.
export function compareURL(runs, version) {
  return `/chart/compare.svg?runs=${runs.join(",")}&v=${version}`;
}

// tabs are the page's tabs (D3 of tasks/07b-studio-ux.md), each shown by the
// fragment of its name: Train makes and watches a model, Sample uses it, and Chat
// holds a conversation with it (D8 of tasks/13-conversation.md).
const tabs = ["train", "sample", "chat"];

// tabOf returns the tab that the URL's fragment hash names, as location.hash
// has it ("#sample"), and the first, "train", for any other: none (""), an
// empty one ("#"), or one that the page does not know.
export function tabOf(hash) {
  const name = hash.slice(1);
  return tabs.includes(name) ? name : tabs[0];
}

// The Chat tab (D6 to D8 of tasks/13-conversation.md). The server holds the
// conversation; the page shows its turns, as GET /api/chat sends them
// (studio.Turn), and the reply that is being drawn, as the events of its stream.

// chatBody returns the body of /api/chat/say or /api/chat/again, the action
// "say" or "again", for the chat form's values {text, temp, topp, seed}: the seed
// as a whole number (whole), the temperature and top-p as numbers (float), which
// it throws for, and for say the question as it is. Top-k is left out, and so 0,
// which keeps every id. The bounds are the server's, as sampleBody's are.
export function chatBody(action, values) {
  const body = {seed: whole("seed", values.seed), temp: float("temp", values.temp), topp: float("topp", values.topp)};
  return action === "say" ? {text: values.text, ...body} : body;
}

// sends reports whether the key pressed in the question's box, a keydown event,
// sends the question (D8): Enter, but not Shift+Enter, which breaks the line,
// nor the Enter that ends the composing of a character by an input method.
export function sends({key, shiftKey, isComposing}) {
  return key === "Enter" && !shiftKey && !isComposing;
}

// eventReader returns a reader of the stream of a reply (D7): a function that
// takes the stream's next bytes, a Uint8Array cut anywhere, in the middle of a
// character too, and returns the events that they complete, in order, each as
// {name, data}. They are the server-sent events that send of http.go writes,
//
//	event: text
//	data: {"text":"Hi"}
//
// a line for the name, a line of JSON and a blank line; no other form is read.
export function eventReader() {
  const decoder = new TextDecoder();
  let rest = ""; // the text of the event that no blank line has ended yet
  return (bytes) => {
    const blocks = (rest + decoder.decode(bytes, {stream: true})).split("\n\n");
    rest = blocks.pop();
    return blocks.map((block) => {
      const [name, data] = block.split("\n").map((line) => line.slice(line.indexOf(": ") + 2));
      return {name, data: JSON.parse(data)};
    });
  };
}

// chatModel returns what the Chat tab says of the model that replies, the one of
// the status st: the name of its turns' author, and the sentence that introduces
// it (D8); both "" unless st.chat. A chat model is any that cmd/train has trained
// on conversations, its corpus oasst: a fine-tune of GPT-2, whole or by LoRA, or a
// GPT from random weights. OpenAI asks that a text of GPT-2's be marked as one,
// and a text of another model is not to be.
export function chatModel(st) {
  if (!st.chat) {
    return {author: "", about: ""};
  }
  const [author, model] = st.recipe.base === "gpt2"
    ? ["GPT-2, fine-tuned", "GPT-2, OpenAI's model of 2019, trained further"]
    : ["GPT, trained here", "a GPT trained from random weights"];
  return {author, about: `This is a conversation with ${model} on English conversations that people wrote for Open Assistant. ` +
    `It has ${grouped(st.params)} parameters.`};
}

// ends says how a reply ended that the model did not end by <|end|>, by the names
// of chat.Stop.
const ends = {
  "end of turn": "",
  "end of text": ", ended by <|endoftext|>",
  "role token": ", ended by a role's token",
  open: ", ran out of room",
  halted: ", stopped by you",
};

// replyText returns the line under a reply, a turn of the model's (D8): its
// tokens, its speed if it has one, and how it ended if the model did not end it:
// "148 tokens, 51 a second, stopped by you".
export function replyText({tokens, reply}) {
  const speed = reply.perSec > 0 ? `, ${Math.round(reply.perSec)} a second` : "";
  return `${grouped(tokens)} ${tokens === 1 ? "token" : "tokens"}${speed}${ends[reply.end] ?? `, ${reply.end}`}`;
}

// waitingText returns the line in the place of a reply that a question does not
// have yet: one that this page asked (asking) and follows; one that the session,
// in state, draws for another page, whose text comes here when it is whole; or
// none, after an error.
export function waitingText(state, asking) {
  if (asking) {
    return "replying";
  }
  return state === "replying" ? "replying on another page: the text shows here once it ends" : "no reply: Again draws one";
}

// turnRows returns what the page shows of the turns, of which the model, author
// by its name (chatModel), no longer reads the first dropped: for each its role,
// its author, its text, its line, "" for a question, and whether it is unread, and
// so greyed. A question
// that waits, always the last turn, is followed by the row of its reply, of no
// text yet, whose line is waiting.
export function turnRows(turns, dropped, waiting, author) {
  const row = (role, text, line, unread) => ({role, who: role === "user" ? "You" : author, text, line, unread});
  const rows = turns.map((t, i) => row(t.role, t.text, t.reply ? replyText(t) : "", i < dropped));
  return turns.at(-1)?.role === "user" ? [...rows, row("assistant", "", waiting, false)] : rows;
}

// lastReply returns what the session knows of the last reply of the turns
// (studio.Reply), or undefined if they have none.
export function lastReply(turns) {
  return turns.findLast((t) => t.reply)?.reply;
}

// nextSeed returns the seed that a page opened on the turns starts from: 1, or
// the one after the last reply's (D6).
export function nextSeed(turns) {
  const last = lastReply(turns);
  return last === undefined ? 1 : last.seed + 1;
}

// windowText returns the line on the window (D8), of window tokens: what the
// model read of it before the reply read, {new, held, dropped}, and the room
// that this left the reply; or, before the first, undefined, what shares it.
export function windowText(window, read) {
  if (read === undefined) {
    return `The model reads a window of ${grouped(window)} tokens, which what was said, the question and the reply share.`;
  }
  const prompt = read.new + read.held;
  return `Before its last reply the model read ${grouped(prompt)} tokens, ${grouped(read.new)} of them new, which left the reply ` +
    `${grouped(window - prompt)} of its window of ${grouped(window)}.`;
}

// near is how close to its end, in pixels, a box scrolled down counts as there:
// three lines of text.
const near = 64;

// atEnd reports whether a box that has just scrolled, and stood at last before,
// shows the end of what it holds: the page then follows a reply as it grows, and
// otherwise the user reads further up, and it leaves the box alone. Scrolled up,
// the box is at its end only to the pixel that the browser's rounding takes, so
// that the least move frees it. Scrolled down, it is from near on: the browser
// scrolls in steps, and the reply grows meanwhile.
export function atEnd({scrollTop, clientHeight, scrollHeight}, last) {
  return scrollHeight - clientHeight - scrollTop <= (scrollTop > last ? near : 1);
}
