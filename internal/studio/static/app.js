// The glue of the studio's page (D2 and D12 of tasks/05b-studio.md): it fills
// and reads the forms, calls the API with fetch, follows the session's
// events and the stream of a reply, and writes into the page what logic.mjs
// makes of them. It computes nothing itself. No committed test runs it (D2): the
// checklists of tasks/05b-studio.md, tasks/07b-studio-ux.md and
// tasks/13-conversation.md do, in headless Chrome.
// Everything that comes from the server is written as text (textContent),
// never parsed as HTML: a sample, a reply or a text scored may well contain "<".

import {
  atEnd, bits, by, chartURL, chatBody, chatModel, compareURL, enabled, eventReader, failure, fields, formValues, lastReply,
  maxCompare, models, nats, nextSeed, options, reads, readWith, recipe, runRow, runText, sampleBody, scorePieces, sends,
  switched, tabOf, turnRows, waitingText, windowText,
} from "./logic.mjs";

const $ = (id) => document.getElementById(id);
// The forms go by their names: an id that a tab's fragment named would be
// scrolled to (D3 of tasks/07b-studio-ux.md).
const recipeForm = document.forms.recipe, sampleForm = document.forms.sample, scoreForm = document.forms.score;
const checkpointForm = document.forms.checkpoint, chatForm = document.forms.chat;

// request sends a request to the API's path, with body as JSON unless it is
// undefined, and returns its answer, once its head has come. It throws an Error
// with the answer's message (failure) for an answer that is not 2xx, fetch's
// TypeError when the studio does not answer, and the reason of signal, if there
// is one, when it aborts the request.
async function request(method, path, body, signal) {
  const res = await fetch(path, {
    method,
    headers: method === "POST" ? {"Content-Type": "application/json"} : {},
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    throw new Error(failure(res.status, await res.text()));
  }
  return res;
}

// call sends a request (request) and returns its answer's JSON.
async function call(method, path, body) {
  return (await request(method, path, body)).json();
}

// act runs f, the action of a button, and writes the message of what it
// throws into the error line shown, which it empties first. The page shows
// the action's outcome when its event comes (show).
async function act(shown, f) {
  shown.textContent = "";
  try {
    await f();
  } catch (e) {
    shown.textContent = e.message;
  }
}

// values returns the recipe form's values, as formValues gives them.
function values() {
  const v = {};
  for (const key of Object.keys(fields)) {
    const input = recipeForm.elements[key];
    v[key] = input.type === "checkbox" ? input.checked : input.value;
  }
  return v;
}

// fill sets the recipe form's inputs to v, as formValues gives them, once
// each select whose options the model decides holds those of v's model.
function fill(v) {
  for (const key of Object.keys(fields)) {
    const list = options(key, v.model);
    if (list !== undefined) {
      recipeForm.elements[key].replaceChildren(...list.map(([value, text]) => new Option(text, value)));
    }
  }
  for (const [key, value] of Object.entries(v)) {
    const input = recipeForm.elements[key];
    if (input.type === "checkbox") {
      input.checked = value;
    } else {
      input.value = value;
    }
  }
  showFields();
}

// showFields shows the fields of the recipe form that its choices read, and
// hides the others (reads, D12).
function showFields() {
  const v = values();
  for (const key of Object.keys(fields)) {
    recipeForm.elements[key].closest("label").hidden = !reads(key, v);
  }
}

// show writes the status st into the page: the run panel, and the session's
// bar, which repeats three of its fields and whose dot takes its color from
// the state; the buttons that the status enables, the charts, and the list of
// runs. While the session has no model, the parts that show one are hidden,
// and the Sample tab's line that says so is shown, as the Chat tab's is without a
// chat model. What the page shows of a model that has gone is forgotten, and a
// conversation that has changed is read again.
function show(st) {
  latest = st;
  if (st.built !== built) {
    built = st.built;
    talked = "";
    forget();
  }
  const talk = `${st.said} ${st.state}`;
  if (talk !== talked && asking === null) {
    talked = talk;
    readTurns();
  }
  for (const [key, text] of Object.entries(runText(st))) {
    for (const field of document.querySelectorAll(`[data-run="${key}"]`)) {
      field.textContent = text;
    }
  }
  $("bar").dataset.state = st.state;
  showButtons();
  const empty = st.state === "empty";
  for (const part of document.querySelectorAll(".model")) {
    part.hidden = empty;
  }
  $("no-model").hidden = !empty;
  $("no-chat").hidden = st.chat;
  charts();
  showRuns(st.runs);
}

// latest is the last status shown.
let latest = null;

// showButtons enables the buttons that the latest status and the turns shown
// allow. From the moment this page asks a question the session is as good as
// replying, whose status comes a little later.
function showButtons() {
  const st = asking === null ? latest : {...latest, state: "replying"};
  for (const button of document.querySelectorAll("button[data-action]")) {
    button.disabled = !enabled(st, button.dataset.action, turns.length);
  }
}

// built is the number of the session's model whose sample and score the page
// shows (Status.Built). Both, and the errors of their sections, are of that
// model: a sentence outside its vocabulary may be inside the next one's.
let built = 0;

// forget hides the sample drawn and the text scored by the session's model,
// and empties the error lines of their sections and of the Chat tab, once that
// model is another. GPT-2's stay, since GPT-2 does not change. The prompt, the
// text and the question stay in their forms.
function forget() {
  result("drawn", "").hidden = result("scored", "").hidden = true;
  $("scores").hidden = result("scored", "gpt2").hidden;
  $("sample-error").textContent = $("score-error").textContent = $("chat-error").textContent = "";
}

// The blocks of the last sample ("drawn") and the last score ("scored") of
// each model, a Source of studio.go (step 10 of tasks/10-gpt2.md): copies of
// the template of their kind, put after it in the order of models, the
// session's model's over GPT-2's.
for (const kind of ["drawn", "scored"]) {
  const template = $(kind);
  template.after(...Object.keys(models).map((model) => {
    const block = template.content.firstElementChild.cloneNode(true);
    block.dataset.model = model;
    return block;
  }));
}

// result returns the block of kind of the model: "" for the session's, "gpt2"
// for GPT-2.
function result(kind, model) {
  return document.querySelector(`.${kind}[data-model="${model}"]`);
}

// modelOf returns the model of the button that submitted a form, with the
// event e: GPT-2 for its button, "gpt2", and the session's, "", for the
// other, or for Enter in a field, which submits by the form's first button.
function modelOf(e) {
  return e.submitter?.dataset.action === "gpt2" ? "gpt2" : "";
}

// The charts are fetched again at most once a second (D2): timer is the swap
// that waits for its second, swapped the time of the last swap, and version
// makes each swap's URLs new.
let timer = 0, swapped = 0, version = 0;

// charts swaps the charts for those of the latest status: at once if the last
// swap was a second ago or more, and otherwise once that second has passed,
// with the latest status by then.
function charts() {
  if (timer === 0) {
    timer = setTimeout(swap, Math.max(0, swapped + 1000 - Date.now()));
  }
}

// swap fetches the charts of the latest status, at new URLs, unless the
// session has no model, and so no chart.
function swap() {
  timer = 0;
  swapped = Date.now();
  if (latest.state === "empty") {
    return;
  }
  version++;
  for (const img of document.querySelectorAll("img[data-chart]")) {
    img.src = chartURL(img.dataset.chart, version);
  }
}

// showRuns writes the session's runs into the list (D15). They only grow
// during a session, so it adds the rows of the runs that it does not show
// yet, and the others keep their ticks; a list shorter than the one shown is
// that of a studio started again, and the list starts over from none.
function showRuns(runs) {
  const table = $("runs");
  if (runs.length < table.tBodies.length) {
    for (const body of [...table.tBodies]) {
      body.remove();
    }
    compare();
  }
  for (const run of runs.slice(table.tBodies.length)) {
    const body = $("run").content.firstElementChild.cloneNode(true);
    for (const [key, text] of Object.entries(runRow(run))) {
      body.querySelector(`[data-field="${key}"]`).textContent = text;
    }
    body.querySelector("input").value = run.n;
    table.append(body);
  }
  limit();
  $("runs-part").hidden = runs.length === 0;
}

// ticked returns the numbers of the runs ticked in the list, in its order.
function ticked() {
  return [...$("runs").querySelectorAll("input:checked")].map((box) => box.value);
}

// limit lets no more runs be ticked once maxCompare are, the most that the
// compare chart draws.
function limit() {
  const full = ticked().length >= maxCompare;
  for (const box of $("runs").querySelectorAll("input")) {
    box.disabled = full && !box.checked;
  }
}

// compare shows the compare chart of the runs ticked, at a new URL, and no
// chart while none is.
function compare() {
  const runs = ticked();
  limit();
  $("compare").hidden = runs.length === 0;
  if (runs.length > 0) {
    $("compare").src = compareURL(runs, ++version);
  }
}

// showSample writes the sample of the model, its answer {prompt, text, step},
// into the model's block: the prompt, as the server shows it, and the text,
// each by its pieces (pieceNodes).
function showSample(model, {prompt, text, step}) {
  const block = result("drawn", model);
  block.querySelector(".by").textContent = by(model, step);
  block.querySelector(".prompt").replaceChildren(...pieceNodes(prompt));
  block.querySelector(".text").replaceChildren(...pieceNodes(text));
  block.hidden = false;
}

// pieceNodes returns the pieces of a sample's text as nodes (studio.Piece,
// step 11 of tasks/12-finetune.md): a run of text as a text node, and a special
// token as a span of the class "special" that holds its name, framed apart
// from the text, so that a text that holds the name does not look like the
// token.
function pieceNodes(pieces) {
  return pieces.map(({text, special}) => {
    if (!special) {
      return document.createTextNode(text);
    }
    const span = document.createElement("span");
    span.className = "special";
    span.textContent = text;
    return span;
  });
}

// showScore writes the score sc of the model into the model's block (D18):
// what scored it, its mean per id, its bits per byte and a uniform guess's
// loss, and each piece in a span of its own, as scorePieces has it, red by its
// heat, with the edges of the pieces marked on tokens, where they are not those
// of the characters.
function showScore(model, sc) {
  const block = result("scored", model), field = (name) => block.querySelector(`.${name}`);
  field("by").textContent = by(model, sc.step);
  field("mean").textContent = nats(sc.mean);
  field("unit").textContent = sc.unit;
  field("bits").textContent = bits(sc.bits);
  field("uniform").textContent = nats(sc.uniform);
  field("score").classList.toggle("tokens", sc.unit === "token");
  const spans = scorePieces(sc).map(({text, heat, title}) => {
    const span = document.createElement("span");
    span.textContent = text;
    span.title = title;
    if (heat === null) {
      span.className = "unknown";
    } else {
      span.style.setProperty("--heat", `${heat}%`);
    }
    return span;
  });
  field("score").replaceChildren(...spans);
  block.hidden = $("scores").hidden = false;
}

// The Chat tab (D8 of tasks/13-conversation.md). The server holds the
// conversation (D2 there), and the page shows it as the server has it: it reads
// the turns again whenever the status says that they have changed, and never
// makes one up. While this page asks, it reads them once the question stands
// among them and once the reply does, and writes the reply's text as it comes.

// turns are the turns shown, and talked what the status said of them when they
// were last read for it, the number of their changes and the state, in which a
// question may wait: "" for not yet, of the model built. asking is the
// AbortController of the question that this page has asked, with begun once its
// reply has, until the reply has ended, and null for none. follows is whether the
// box of the turns shows the end of them, and so stays there as they grow (atEnd);
// and readings counts the reads of the turns.
let turns = [], talked = "", asking = null, follows = true, readings = 0;

// readTurns reads the turns and shows them (showTurns), unless another read has
// begun since. The seed goes on from the last reply's, by its default: a seed
// that was typed, or that this page's own question moved on (ask), stays. A
// studio that does not answer is not told here: the header says so, and the first
// status after it reads the turns again.
async function readTurns(read) {
  const reading = ++readings;
  const answer = await call("GET", "/api/chat").catch(() => null);
  if (answer !== null && reading === readings) {
    turns = answer.turns;
    chatForm.elements.seed.defaultValue = nextSeed(turns);
    showTurns(read);
    showButtons();
  }
}

// showTurns writes the turns into their box, or the introduction of the model
// (chatModel) if there are none, and the line on the window: by read, what the
// model read for the reply that is being drawn, or else for the last one. The line
// that says what is no longer read stands after the turns that it dropped. A reply
// that grows is busy, so that a screen reader waits until it is whole.
function showTurns(read = lastReply(turns)) {
  const dropped = read?.dropped ?? 0, {author, about} = chatModel(latest);
  const rows = turnRows(turns, dropped, waitingText(latest.state, asking !== null), author);
  const blocks = rows.map(({role, who, text, line, unread}) => {
    const block = $("turn").content.firstElementChild.cloneNode(true);
    block.dataset.role = role;
    block.classList.toggle("unread", unread);
    block.querySelector("h3").textContent = who;
    block.querySelector(".said").textContent = text;
    block.querySelector(".line").textContent = line;
    return block;
  });
  if (dropped > 0) {
    blocks.splice(dropped, 0, $("unread").content.firstElementChild.cloneNode(true));
  }
  $("turns").replaceChildren(...blocks);
  $("turns").ariaBusy = asking !== null;
  $("turns").hidden = turns.length === 0;
  $("chat-intro").hidden = turns.length > 0;
  $("chat-model").textContent = about;
  $("chat-window").textContent = latest.chat ? windowText(latest.recipe.context, read) : "";
  follow();
}

// follow shows the end of the turns, if the box showed it before they grew.
function follow() {
  if (follows) {
    $("turns").scrollTop = $("turns").scrollHeight;
  }
}

// ask asks the question of the chat form, or draws another reply to the last
// one, for the action "say" or "again", and follows the reply to its end. The
// question leaves its box, and the seed moves on, once the session has taken
// them. It throws what the server refuses, and the error of a reply that failed.
async function ask(action) {
  const body = chatBody(action, Object.fromEntries(new FormData(chatForm)));
  asking = new AbortController();
  follows = true;
  showButtons();
  try {
    const answer = await request("POST", `/api/chat/${action}`, body, asking.signal);
    const events = eventReader();
    for (const stream = answer.body.getReader(); ;) {
      const {done, value} = await stream.read();
      if (done) {
        return;
      }
      for (const {name, data} of events(value)) {
        if (name === "start") {
          asking.begun = true;
          if (chatForm.elements.text.value === body.text) { // not Again's, nor one typed while the question waited
            chatForm.elements.text.value = "";
          }
          chatForm.elements.seed.value = body.seed + 1;
          await readTurns(data);
        } else if (name === "text") {
          $("turns").lastElementChild.querySelector(".said").append(data.text);
          follow();
        } else if (name === "error") {
          throw new Error(data.error);
        }
      }
    }
  } finally {
    asking = null;
    await readTurns(); // and the buttons with them
  }
}

// halt ends the reply that is being drawn, this page's or another's. A question
// of this page that still waits, behind a sample, is taken back.
async function halt() {
  if (asking !== null && !asking.begun) {
    asking.abort(new Error("stopped before it was asked"));
  } else {
    await call("POST", "/api/chat/stop");
  }
}

// listCheckpoints fills the list of checkpoints with the names that the
// studio has (Session.Checkpoints), and chooses chosen if it is one of them,
// or else the one chosen before, if it is still there.
async function listCheckpoints(chosen = checkpointForm.elements.file.value) {
  const {checkpoints} = await call("GET", "/api/checkpoints");
  const list = checkpointForm.elements.file;
  list.replaceChildren(...checkpoints.map((name) => new Option(name)));
  if (checkpoints.includes(chosen)) {
    list.value = chosen;
  }
}

// showTab shows the tab that the URL's fragment names (tabOf), hides the
// others, and marks the link of the tab shown as the page's current one. The
// fragment is the only place the tab is kept: a reload keeps it, and Back and
// Forward move between the tabs (D3 of tasks/07b-studio-ux.md). A box that is not
// shown does not scroll, so the turns that came meanwhile are followed here.
function showTab() {
  const tab = tabOf(location.hash);
  for (const panel of document.querySelectorAll("[data-tab]")) {
    panel.hidden = panel.dataset.tab !== tab;
  }
  for (const link of document.querySelectorAll("nav a")) {
    link.ariaCurrent = link.hash === `#${tab}` ? "page" : null;
  }
  follow();
}

showTab();
window.addEventListener("hashchange", showTab);

// The help (D4 of tasks/07b-studio-ux.md). Each "?" opens the dialog that
// its data-help names. A dialog closes by itself on Esc and on its Close, and
// here on a click on its backdrop: the dialog's padding is on the elements
// inside it, so a click whose target is the dialog itself landed outside
// them. The press must have landed there too, since a selection dragged out
// of the text ends in a click on the dialog as well. Closing gives the focus
// back to the "?". The entry of a field that only some choices read ends
// with the line that says which (readWith).
for (const button of document.querySelectorAll("button[data-help]")) {
  button.addEventListener("click", () => $(button.dataset.help).showModal());
}
for (const dialog of document.querySelectorAll("dialog")) {
  let pressed = null;
  dialog.addEventListener("pointerdown", (e) => {
    pressed = e.target;
  });
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog && pressed === dialog) {
      dialog.close();
    }
  });
}
for (const entry of document.querySelectorAll('[data-explains^="recipe."]')) {
  const line = readWith(entry.dataset.explains.slice("recipe.".length));
  if (line !== "") {
    const p = document.createElement("p");
    p.className = "reads";
    p.textContent = line;
    entry.append(p);
  }
}

// The session's events (D8): each is the whole status. EventSource
// reconnects by itself; until it has, the page says that the studio does not
// answer.
const events = new EventSource("/api/events");
events.addEventListener("status", (e) => {
  $("offline").hidden = true;
  show(JSON.parse(e.data));
});
events.addEventListener("error", () => {
  $("offline").hidden = false;
  // A studio started again is a new session, whose models are numbered from 1
  // again: no status has -1, so the first one after reconnecting forgets.
  built = -1;
});

$("max-compare").textContent = maxCompare;
$("runs").addEventListener("change", compare);

const presets = await call("GET", "/api/presets");
for (const name of presets.corpora) {
  recipeForm.elements.corpus.add(new Option(name));
}
// The form starts from the session's recipe, so that a page opened during a
// run shows it, and from phase 4's before the first Build.
fill(formValues((await call("GET", "/api/status")).recipe ?? presets.phase4));

$("phase4").addEventListener("click", () => fill(formValues(presets.phase4)));
$("phase5").addEventListener("click", () => fill(formValues(presets.phase5)));
$("phase7").addEventListener("click", () => fill(formValues(presets.phase7)));
// Choosing the other model puts its options into the selects that it
// decides, which start from its defaults (switched, step 13 of
// tasks/11-modern.md).
recipeForm.elements.model.addEventListener("change", () => fill(switched(values())));
recipeForm.addEventListener("change", showFields);
recipeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  act($("recipe-error"), () => call("POST", "/api/build", recipe(values())));
});
// Train and Resume run on the device that the switch gpu chooses (Device of
// studio.go, the review of step 13 of tasks/11-modern.md); Stop has no body.
for (const action of ["train", "resume", "stop"]) {
  const button = recipeForm.querySelector(`[data-action="${action}"]`);
  const body = () => action === "stop" ? undefined : {device: recipeForm.elements.gpu.checked ? "gpu" : ""};
  button.addEventListener("click", () => act($("recipe-error"), () => call("POST", `/api/${action}`, body())));
}
// The checkpoints (step 12 of tasks/08-tinystories.md): the list is read once
// here and again after each Save. A model loaded fills the form with its
// recipe, as a page opened on it does.
act($("checkpoint-error"), listCheckpoints);
checkpointForm.addEventListener("submit", (e) => {
  e.preventDefault();
  act($("checkpoint-error"), async () => {
    const name = checkpointForm.elements.name.value;
    await call("POST", "/api/save", {name});
    await listCheckpoints(name);
  });
});
checkpointForm.querySelector('[data-action="load"]').addEventListener("click", () => {
  act($("checkpoint-error"), async () => {
    fill(formValues((await call("POST", "/api/load", {name: checkpointForm.elements.file.value})).recipe));
  });
});
// Sample and Score use the session's model, and their GPT-2 buttons GPT-2
// (step 10 of tasks/10-gpt2.md), each into its own block.
sampleForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const model = modelOf(e);
  act($("sample-error"), async () => {
    const body = sampleBody(Object.fromEntries(new FormData(sampleForm)), model);
    showSample(model, await call("POST", "/api/sample", body));
  });
});
scoreForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const model = modelOf(e);
  act($("score-error"), async () => {
    showScore(model, await call("POST", "/api/score", {model, text: scoreForm.elements.text.value}));
  });
});

// The conversation (D8 of tasks/13-conversation.md). Each of its buttons leaves
// the focus in the question's box, since the one pressed is disabled by what it
// did.
const chatActions = {say: () => ask("say"), halt, again: () => ask("again"), new: () => call("POST", "/api/chat/new")};
for (const [action, f] of Object.entries(chatActions)) {
  chatForm.querySelector(`[data-action="${action}"]`).addEventListener("click", (e) => {
    e.preventDefault();
    chatForm.elements.text.focus();
    act($("chat-error"), f);
  });
}
chatForm.elements.text.addEventListener("keydown", (e) => {
  if (sends(e)) {
    e.preventDefault();
    chatForm.querySelector('[data-action="say"]').click();
  }
});
let scrolled = 0; // where the box of the turns stood at its last scroll
$("turns").addEventListener("scroll", () => {
  follows = atEnd($("turns"), scrolled);
  scrolled = $("turns").scrollTop;
});
