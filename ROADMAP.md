# Roadmap: a language model from scratch in Go

## Goal

Understand how a language model works by building every piece of it ourselves:
from matrix multiplication, through autograd and a tokenizer, to a GPT-style
transformer trained on a CPU, and since phase 10b on its GPU. Success is measured
by **understanding**: we can derive, implement and verify every component. Model
quality comes second.

## Principles

- **Go + standard library only.** No cgo, no third-party modules, no Python. The studio's
  page (phase 5b) is plain HTML, CSS and JavaScript embedded in the program: no npm, no
  JavaScript or CSS library. The GPU (phase 10b) is reached the same way: our own calls
  into Metal without cgo, and our own kernels, with no Metal Performance Shaders.
- **Math first, code second.** Every gradient is derived on paper before it is implemented.
- **Every backward pass has a numerical gradient test** (finite differences).
- **Small steps.** Each step ends with something runnable and measurable (a test, a benchmark, a loss value).
- **Correct first, fast later.** Optimize only after measuring (benchmarks, pprof).

## Compute budget (back of the envelope)

Hardware: Apple M3 (4 P-cores + 4 E-cores), 16 GB RAM. Its GPU of 10 cores, which shares that
memory, trains and evaluates our GPT since phase 10b; the CPU stays the default.

Training cost ≈ **6 · N · D** FLOPs (N = parameters, D = training tokens).
Measured in phase 1 (plain Go, no SIMD): matmul runs at 105 GFLOPS on all 8 cores
(N = 1024; 113 for a typical MLP layer) and 27–29 GFLOPS on one core. A training step
will be slower than its matmuls. The backward pass needs A·Bᵀ and Aᵀ·B (phase 4),
small products such as attention run on one core, and elementwise ops are slow today:
a bias add costs over half an MLP layer's matmul. So we budget with 50 GFLOPS, half
the measured matmul speed, until phase 8 measures whole training steps. (Before
phase 1 we guessed 20 GFLOPS: 1.7 h and 21 h for the two models below. Phase 4 timed a
first whole step: 30 GFLOPS by 6·N·B for an MLP of 51,000 parameters at B = 64, with a
quarter of the step in tanh. Phase 5 timed a deep one, 8 layers of 128 units with
LayerNorm and AdamW: about 20 GFLOPS for 143,569 parameters, half of the step in its
matrix products and a fifth in tanh.)

| Model        | Tokens | FLOPs (6ND) | Time at 50 GFLOPS |
|--------------|--------|-------------|-------------------|
| 1M params    | 20M    | 1.2e14      | ~40 min           |
| 5M params    | 50M    | 1.5e15      | ~8.3 h            |
| GPT-2 124M   | –      | –           | inference only    |

Measured in phase 8 on whole training steps: ZeroGrad, the pass, the clipped norm and
AdamW, on all 8 cores, at each model's micro-batch of 8 windows (32 for phase 7's
model), with the NEON kernel of its step 13. The kernel itself runs 110–118 GFLOPS on one
core and 420–509 on eight at 512³ and 1024³, four times phase 1's. GFLOPS here are 6·N
a token, which leaves out attention's products in T, so the longer windows read lower.
The time of 20N tokens is the steps alone; a run's log points add to it, about 16% for
twelve points on M (D13 of `tasks/08-tinystories.md`).

| Model | Parameters | T | Tokens/s | GFLOPS (6N) | 20N tokens | Their steps |
|-------|------------|---|----------|-------------|------------|-------------|
| phase 7's main | 932,608 | 64 | 30,400 | 170 | 18.7M | 10 min |
| S of phase 8 | 1,350,400 | 256 | 17,100 | 139 | 27.0M | 26 min |
| M, deeper | 3,505,152 | 256 | 9,030 | 190 | 70.1M | 2.2 h |
| M, wider | 4,273,664 | 256 | 8,450 | 217 | 85.5M | 2.8 h |
| S on Polish | 1,383,168 | 512 | 14,700 | 122 | 27.7M | 31 min |
| M on Polish | 4,339,200 | 512 | 6,980 | 182 | 86.8M | 3.5 h |

A whole step runs at 120–220 GFLOPS by this count, three to four times the 50 that
the table above assumed: phase 8's parallel ops and allocation-free loop took a step of
M from 41 to 80 GFLOPS (steps 2 and 3), and NEON took it to 190. Phase 8's main model,
4.3M parameters on 85M tokens, ran its steps in 7.1 hours before NEON and would take
2.8 now.

Measured in phase 10b on the GPU: the same step at the same micro-batch, its passes on the
GPU and the norm and AdamW on the CPU (`BenchmarkStep` of `gpu`, step 8 of
`tasks/10b-gpu.md`). A run's step of four micro-batches spreads AdamW over four passes, so
phase 8's two runs went faster than the table: S at 97,486 tokens a second, the wider M at
44,325 (step 9).

| Model | Tokens/s, CPU | Tokens/s, GPU | GFLOPS (6N), GPU | 20N tokens | Their steps, GPU |
|-------|---------------|---------------|------------------|------------|------------------|
| phase 7's main | 29,290–29,700 | 126,000–130,800 | 705–732 | 18.7M | 2.4 min |
| S of phase 8 | 16,700–16,880 | 90,380–90,690 | 732–735 | 27.0M | 4.6 min, the run |
| M, deeper | 8,700–8,760 | 41,330–41,520 | 869–873 | 70.1M | 28 min |
| M, wider | 8,165–8,228 | 39,300–39,510 | 1,008–1,013 | 85.5M | 32 min, the run |

A step on the GPU is 4.4 to 5.4 times the CPU's, about 1 TFLOPS at M, 30% of the GPU's
measured peak of 3.4. Its large products run at 2.2–2.5 TFLOPS; attention's small ones are
bound by memory, and the norm and AdamW take 4% of a run's step. The Polish models (T = 512)
have not run on the GPU.

Measured in phase 11 on the GPU: a run's step of the family d = 32k, L = k (V = 4096, T = 256)
runs from 0.63 TFLOPS at k = 2 to 1.26 at k = 8, by the FLOPs of its passes (step 1 of
`tasks/11-modern.md`). A small model's step is more waiting for its FLOPs, so at one budget it
takes longer than a large one. Its isoFLOP curves say how to spend a budget: the best model of
the family has 0.70M parameters at 10¹⁴ FLOPs, 1.44M at 3·10¹⁴ and 3.0M at 10¹⁵, a run of about
15 minutes of steps, on 29, 21 and 16 tokens a parameter (step 3 there).

Takeaway: we aim for models of **1–5M parameters**; the larger one trains in about three
hours of steps, where the estimate above said a night, and in half an hour on the GPU. At
M's 1.1 TFLOPS there, a model of 10M parameters on 200M tokens would take about three hours.
The *TinyStories* paper shows that
models this size can generate coherent simple stories in English; phase 8's 4.3M writes
stories with a plot, and not yet with names and grammar that hold (`tasks/08-tinystories.md`).

Little Tolk's budget (phases 16 to 20, decided 2026-11-23). A run of days on the GPU at
today's 1 TFLOPS, with the best model by Chinchilla's 20 tokens a parameter, N = √(C/120):

| GPU time at 1 TFLOPS | FLOPs | Best N | Tokens |
|----------------------|-------|--------|--------|
| a night (10 h) | 3.6·10¹⁶ | ~17M | ~350M |
| a day | 8.6·10¹⁶ | ~27M | ~540M |
| a week | 6.0·10¹⁷ | ~70M | ~1.4B |
| GPT-2's 124M on 2.5B tokens | 1.9·10¹⁸ | 124M | 2.5B, about three weeks |

Phase 17 aims at 1.5–2 TFLOPS, which would cut every time by a third to a half. Phase 11's law
puts the best size higher at large budgets (N ∝ C^0.63), but it was fitted on TinyStories, at
budgets the largest of which is 600 times below a week's, and its exponents are weakly
determined; phase 18 fits it again on Little Tolk's data. So a week buys a model of about
50–100M parameters, which in general English comes near GPT-2, not far past it. Where Little
Tolk can beat GPT-2 by far is Polish (GPT-2 reads PolishStories' test at 3.09 bits per
byte, phase 8's M at 0.79) and conversation, which GPT-2 has none of.

## Phase overview

| #  | Topic                                  | Outcome                                            | Status |
|----|----------------------------------------|----------------------------------------------------|--------|
| 0  | Project foundation                     | Go module, layout, data downloaded                 | ✅      |
| 1  | Tensors and linear algebra             | Own tensor type, fast matmul, measured GFLOPS      | ✅      |
| 2  | Scalar autograd (micrograd)            | Working backprop, small MLP learns a toy task      | ✅      |
| 3  | Bigram model                           | First language model, generates "almost text"      | ✅      |
| 4  | Tensor layers and MLP (Bengio 2003)    | Context MLP beats the bigram                       | ✅      |
| 5  | Stable training of deeper networks     | Init, LayerNorm, AdamW, LR schedule, diagnostics   | ✅      |
| 5b | Training studio *(side phase)*         | Local web page: build, train, watch, stop, sample  | ✅      |
| 6  | BPE tokenizer                          | Byte-level BPE, corpus stored as tokens            | ✅      |
| 7  | Transformer (GPT)                      | GPT with hand-written backward, beats the MLP      | ✅      |
| 7b | The studio's page *(side phase)*       | Two tabs, every setting explained, the logo        | ✅      |
| 8  | Performance and training on TinyStories | 1–5M model generates coherent stories             | ✅      |
| 9  | Inference and evaluation               | Sampling, KV cache, perplexity                     | ✅      |
| 10 | Verification with GPT-2 (124M) weights | Our code + official weights = sensible text        | ✅      |
| 10b | The GPU, through Metal *(side phase)*  | Training and evaluation on the M3's GPU, no cgo   | ✅      |
| 11 | Modern improvements *(optional)*       | RoPE, RMSNorm, SwiGLU, mini scaling laws           | ✅      |
| 12 | Fine-tuning                            | SFT, chat format                                   | ✅      |
| 12b | CUDA on Windows *(side phase)*        | Phase 10b's GPU work on an NVIDIA card, no cgo     | ✅      |
| 12c | The optimizer along the symmetries *(research side phase)* | What AdamW does where the loss cannot see; a horizontal AdamW | ✅ |
| 13 | Conversation                           | Turns with the fine-tuned model, in the studio     | ⬜      |
| 14 | A conversation on the desktop          | A panel in macOS's menu bar: WebKit, no cgo        | ⬜      |
| 15 | Releasing a model with its app         | An `.app` with a model and its model card          | ⬜      |
| 15b | Llama's layout, from SmolLM2 *(optional side phase)* | Phase 11's options checked by trained weights | ⬜ |
| 16 | Little Tolk's data                     | PL + EN web text, code and LaTeX, deduplicated; a 32k BPE; a suite | ⬜ |
| 17 | A long run's efficiency                | Fused attention, AdamW on the GPU, a run of days   | ⬜      |
| 18 | The recipe and its ladder              | Small runs fix the recipe; a law predicts the big run | ⬜   |
| 19 | The big run: Little Tolk-base          | ~50–100M parameters on ~1–1.5B tokens, a week of GPU | ⬜    |
| 20 | Little Tolk-chat                       | SFT (and DPO) in PL and EN, translation, in the app | ⬜     |
| 20b | Music *(side phase)*                  | A small model of scores, from MuseScore or MIDI    | ⬜      |
| 20c | Past Llama's layout *(optional side phase)* | MoE, MLA, multi-token prediction, a longer context, GRPO, speculative decoding | ⬜ |
| 21 | The LaTeX editor                       | LaTeX papers, their PDF and a browser; Tolk completes and translates | ⬜ |

Status: ⬜ todo · 🟨 in progress · ✅ done

---

## Phase 0: Project foundation

**Goal:** a working environment and agreed conventions.

- `go mod init`, `git init`, `.gitignore` (`data/`, `checkpoints/`).
- Layout: `cmd/` for programs, `internal/` for everything else (see `CLAUDE.md`).
- A `cmd/fetch` tool (`net/http`) to download data, starting with Tiny Shakespeare (~1 MB)
  and a comparable Polish text from Wolne Lektury (e.g. *Pan Tadeusz*).

**Done when:** `go vet ./...` and `go test ./...` pass and the data is in `data/`.

Details: `tasks/00-foundation.md`

## Phase 1: Tensors and linear algebra

**Concepts:** a multi-dimensional array in flat memory (shape, strides, row-major),
compute cost vs. memory access cost, CPU caches.

- A `Tensor` type: `[]float32` + shape; creation, indexing, reshape, transpose.
- Elementwise ops and reductions (sum, max, mean along an axis). Broadcasting only as far as we need it.
- MatMul in successive versions: naive → reordered loops (i-k-j) → tiled → parallel (goroutines).
- RNG: normal distribution (Box–Muller on top of `math/rand/v2`), deterministic seed.
- Benchmarks (`testing.B`) and GFLOPS measurement.

**Done when:** every matmul variant matches the naive one (within tolerance), we know
the machine's GFLOPS and the compute budget table is updated.

Plan: `tasks/01-tensors.md`

## Phase 2: Scalar autograd (micrograd)

**Concepts:** computation graph, chain rule, local derivatives, topological sort,
gradient accumulation, gradient descent.

- A `Value` type (value, gradient, inputs, local derivatives).
- Ops: `+`, `×`, power, `exp`, `log`, `tanh`, `relu`, n-ary sum.
- Backward via topological sort.
- Gradient checking with finite differences.
- Neuron → layer → MLP, trained on a toy dataset (XOR, 2D point classification).

**Done when:** gradients match the numerical ones and the MLP learns the task.

Plan: `tasks/02-micrograd.md`

> Scalar autograd is far too slow for a real model. It is a tool for understanding
> the mechanism, not the foundation for later code. Measured in phase 2: a training
> step of a 337-parameter MLP runs at 47 MFLOPS-equivalent, 2,200 times slower than
> the phase 1 matmul, and spends 9% of its own time on arithmetic.

## Phase 3: Bigram model (the first language model)

**Concepts:** a language model as P(next token | context), character-level tokenization,
negative log-likelihood, softmax, cross-entropy, sampling, smoothing.

- Character tokenizer (char ↔ id).
- Counting model: count matrix → probabilities → NLL over the dataset.
- Neural model: one-hot × W → logits → softmax → cross-entropy. Derive the
  softmax + CE gradient by hand (result: `p − y`).
- Text sampling. Loss logging to CSV.
- Run on both the EN and PL corpora and compare vocabulary size and loss.

**Done when:** the neural model's loss converges to the counting model's loss (it is the same
model, just learned differently), and generated text has Shakespeare-like letter-pair statistics.

Plan: `tasks/03-bigram.md`

> Measured in phase 3: from zero, gradient descent reaches the counting model's train loss
> within 0.0083 nats (Shakespeare) and 0.0118 (Pan Tadeusz) in 3,000 steps, and early
> stopping smooths as well as the best additive constant. The data enter a bigram model only through its counts, so 1,380
> weighted pairs stand in for 10⁶ examples: 0.63 ms a step instead of 420 ms. Gradient
> descent stays stable up to 2/λ_max of the Hessian at the minimum (lr ≈ 100), four times
> the global bound. Per character Polish costs 0.07 nats more than English, per byte 0.17
> bits less; which part of the text is trained on moves the val loss as much.

## Phase 4: Tensor layers and MLP (Bengio 2003)

**Concepts:** embeddings, linear layer, nonlinearity, minibatches, train/val/test split,
overfitting, hyperparameters, choosing a learning rate.

- Layers with explicit `Forward`/`Backward`: `Linear`, `Embedding`, `Tanh`/`GELU`,
  `SoftmaxCrossEntropy`. Each with a hand-derived backward and a gradcheck test.
- Training loop: minibatches, SGD, evaluation on the val split.
- MLP model with an N-character context.
- A simple CSV → SVG chart generator (train/val loss), no external tools.

**Done when:** the MLP beats the bigram on val, and we can deliberately cause overfitting
and then reduce it.

Plan: `tasks/04-mlp.md`

> From phase 3: softmax + cross-entropy exists as `bigram.softmaxCE`, with its float32
> gradient check (the realized step, h = 10⁻³, tolerance 10⁻⁵); it moves here as
> `SoftmaxCrossEntropy`. A contiguous 90/10 split of Tiny Shakespeare puts plays whose
> speaker names train never saw into val, and which part of the train text is kept moves
> the val loss more than 2.5 times the data does: compare corpora of equal size, and choose
> splits so that train and val are the same kind of text.

> Measured in phase 4: on a split by chunks of 1,000 characters, the MLP (n = 8, d = 16,
> H = 256, tanh) ends 0.82 (Shakespeare) and 0.58 nats (Pan Tadeusz) below the bigram on
> val. Counting with a longer context climbs past k = 4 and 3; the MLP flattens out instead
> (n = 16 costs it 0.08 and 0.15). The best model, GELU with H = 512, beats the best
> counting model: 1.548 against 1.600 and 1.905 against 1.992, with test losses of 1.535
> and 1.926, read once. On 3% of Shakespeare a model of 5 parameters per character
> memorizes the text and ends worse than uniform on val (4.83 against ln V = 4.17); more
> data (1.83), L2 (2.31), a smaller hidden layer (2.52) and early stopping (2.61) cure it,
> in that order. A float32 forward pass needs a gradient check of its own: h = 1 for the
> layers linear in what moves, and h = 5·10⁻³ with a tolerance of 10⁻³ for the rest.

## Phase 5: Stable training of deeper networks

**Concepts:** initialization (Xavier/Kaiming), vanishing and exploding gradients, normalization,
residual connections, momentum, Adam, weight decay, LR schedules, gradient clipping.

- Per-layer diagnostics: statistics of activations, gradients and the update/value ratio (SVG charts).
- Initialization. LayerNorm (forward, backward, gradcheck). Residual connections.
  BatchNorm optionally, to understand why transformers choose LayerNorm.
- Optimizers: SGD + momentum, Adam, AdamW.
- Warmup + cosine decay. Clipping by global gradient norm.

**Done when:** a deep MLP (6+ layers) trains stably, and from the diagnostic charts we can
tell what is wrong with a deliberately broken initialization.

Plan: `tasks/05-deep.md`

> From phase 4: after training, 38% of the tanh units are saturated (|h| > 0.99, against
> 1.2% at initialization), and doubling the hidden layer barely helps tanh (0.005 nats)
> while GELU uses it (0.05): a first thing for the diagnostics to look at. Phase 4 brought
> one drop of the rate forward, η/10 for the last fifth of the steps, which took 0.15–0.23
> nats off val; its fall goes as 1/B only from B = 64 up. L2 there is coupled to SGD, with a
> time constant of 1/(ηλ) steps, the starting point for AdamW's decoupled decay. A chain
> through two float32 products already has a gradient-check floor of 8·10⁻⁵, so a deeper
> network's check may need its step and tolerance measured again (derivation 11 of
> `tasks/04-mlp.md`). Compare models on the same val split: by chunks, the standard error
> of one val loss is 2–3 times s/√N. `cmd/bigram` and `cmd/mlp` each have a small
> `printer` and a file writer; the next program that needs them moves them into a shared
> package.

> Measured in phase 5: eight hidden layers of 128 units, pre-norm residual with LayerNorm,
> trained with AdamW (3·10⁻³, λ = 0.01), a warmup of 500 steps, a cosine to η/10 and
> clipping at 2, end at val 1.490 (Shakespeare) and 1.793 (Pan Tadeusz) with GELU. That is
> 0.058 and 0.112 below phase 4's best model, and 0.029 and 0.110 below one GELU layer with
> as many parameters, which fits train better. From 8 to 16 layers this network loses
> 0.018, while the plain networks die: after early spikes of the gradient norm, their
> gradient vanishes 10⁷ times from the top layer to the first, below Adam's ε. The
> diagnostics tell six broken initializations apart before training; LayerNorm hides four
> of them, and moves the wrong scale into the step (η/‖W‖²). BatchNorm couples the
> examples of a batch (one example's logits move by 1.33 with its batch) and trails
> LayerNorm at small batches. Adam rescues gradients of the wrong size, not saturated
> units; L2 inside Adam erases the deep weights, and AdamW's decoupled decay does not. The
> val loss of one configuration moves by a standard deviation of 0.002–0.003 between
> seeds, so a difference below 0.01 is noise. A deep float32 network is gradient-checked
> at 3 and 4 layers, at h = 10⁻³ with a tolerance of 3·10⁻³ (h = 5·10⁻⁴ with BatchNorm).

## Phase 5b: Training studio *(side phase)*

**Concepts:** an HTTP server from the standard library, server-sent events, one goroutine
that owns a model and serves requests between steps, cancellation, what observing a run
costs, downsampling a long series, stopping a run against shortening it, a local server's
security.

- `internal/recipe`: what fixes a run (corpus, model, optimizer, schedule), moved out of
  `cmd/mlp` so that two programs share it; `mlp.Config.Check`.
- `Train` gains a per-step `Tick` and a `Done` channel; `plot.Series` gains its own x.
- `internal/studio`: a session that builds, trains, stops and samples one model, and its
  HTTP handlers; `cmd/studio` serves them on 127.0.0.1 and opens the browser.
- The page: plain HTML, CSS and JavaScript, embedded; the charts are SVG from `internal/plot`.
  Its pure logic is tested with Node's built-in runner (`node --test`), with no npm.
- The session keeps the logs of its runs, so that their val curves can be compared on one chart.
- The loss of each character of a text typed into the page, colored (chosen over a chart of
  the update ratios).

**Done when:** from the page one builds any model `cmd/mlp` accepts, trains it while its
charts grow, stops it, rebuilds it and samples from it during and after training; a run of
the studio is the run of `cmd/mlp` with the command line the page shows, byte for byte in
CSV; watching changes no number and costs under 2% of the steps per second; and the
program cross-compiles without cgo for Windows, Linux and macOS.

Plan: `tasks/05b-studio.md`

> Measured in phase 5b: one goroutine owns the model and serves the page between two
> steps, so a run of the studio logs what `cmd/mlp` logs with the command line the page
> shows, byte for byte, while the page watches it, draws samples from it and scores texts
> with it. Watching costs 0.5–0.6% of the steps per second, at the edge of the noise: a
> tick is 4.3 ns of a 3.8 ms step, and what costs is evaluation, a point of the log as
> long as about 1,000 steps of phase 5's recipe on Tiny Shakespeare. A run stopped at
> 25,000 of 50,000 steps ends 0.039 (Shakespeare) and 0.033 (Pan Tadeusz) above one
> planned for 25,000, since its cosine still has 0.56·η there. The program is 10–11 MB
> on Windows, Linux and macOS, built without cgo. Its page has 338 lines of JavaScript:
> the pure half is tested by `node --test` at 100%, and the glue by checklists in a
> browser. An untrained model scores every character at exactly ln V, since its output
> layer starts at 0.

## Phase 6: BPE tokenizer

**Concepts:** Unicode and UTF-8, byte-level tokenization, Byte Pair Encoding, the trade-off
between vocabulary size and sequence length, pre-tokenization, special tokens, bits per
byte across tokenizers, fuzzing.

- UTF-8 by its layout, checked against `unicode/utf8` over every code point.
- BPE training on bytes (pair counting, merging), naive first, then efficient (distinct
  pieces, an index, a heap with stale entries); encoding by the merges' ranks. Each
  efficient version gives exactly what the naive one gives.
- GPT-2-style pre-tokenization written by hand, because Go's `regexp`
  (RE2) does not support the lookahead used in the GPT-2 pattern.
- Special tokens (`<|endoftext|>`), never produced from text.
- Saving and loading the vocabulary (our own simple text format).
- Storing the corpus as a binary token file (`uint16`), encoded by phase 4's chunks so that
  its split carries over to tokens exactly.
- Tokenizers trained on EN only, PL only, EN + PL and EN + PL balanced, at V = 256 … 8192:
  compare how well each compresses each language.
- Phase 3's counting bigram on BPE tokens, in bits per byte on phase 4's val bytes: a first
  look at what a tokenizer does to a model.
- `cmd/tokenize`; the programs' shared helpers move into `internal/cli`.

**Done when:** `decode(encode(x)) == x` for the whole corpus, including Polish characters
and emoji, and for any bytes under fuzzing; the efficient trainer and encoder agree with
the naive ones; and we know the compression ratio (bytes per token) for both languages
under each tokenizer, and the bigram's bits per byte on tokens.

Plan: `tasks/06-bpe.md`

> From phase 5: it added no program (D14 of `tasks/05-deep.md`), so the `printer` and the
> file writer of `cmd/bigram` and `cmd/mlp` wait for this phase's `cmd/tokenize`, the
> next program that needs them (phase 5b's `cmd/studio` needs neither). A loss per token and a loss per character do not compare; `cmd/mlp` also prints
> bits per byte, the unit in which phase 7's GPT on BPE tokens meets the MLPs on
> characters. A model's size grows with V: at V = 65 the output layer holds 8,385 of the
> deep MLP's 143,569 parameters, and at a vocabulary of a few thousand tokens it would
> hold most of them.

> Measured in phase 6: byte-level BPE holds 2.40 bytes per token of Tiny Shakespeare's val
> at V = 1024 and 3.45 at 8192, and 2.43 and 3.58 of Pan Tadeusz's, 92% and 71% of what their
> pieces allow, and each doubling of V buys less. A tokenizer overfits as a model does: at
> V = 8192 Polish holds 6.7% more on train than on val, while under the other language's
> tokenizer there is no gap. Another language's tokenizer costs 1.70 (English) and 1.82
> (Polish) times the tokens at V = 1024, a joint one 1.05 and 1.20, a balanced one 1.10 and
> 1.12. Pre-tokenization costs 4.3% and 1.5% of the tokens and buys 0.10–0.12 bits per byte.
> The counting bigram falls from 3.55 bits per byte on characters to 2.28 at V = 4096 on
> Shakespeare and from 3.42 to 2.63 at V = 2048 on the poem, where its minima lie: 0.043 and
> 0.084 above phase 4's best MLP, which reads eight characters, so one token of context comes
> close to eight characters. Past the minimum a filled cell holds about 2 pairs, and 37% of
> the poem's val pairs at V = 4096 land on a cell that train never filled. Bits per byte are
> computed from the bytes of the positions scored, which moves `cmd/mlp`'s poem from 2.546 to
> 2.550. Encoding by phase 4's chunks costs 0.15–0.32% more tokens, and makes that comparison
> exact. The efficient trainer takes 40 ms for 7,936 merges where recounting takes 6.4 s, and
> lowest-rank encoding 49 ms where replay takes 0.72 s, though replay wins on pieces of about
> 1,000 bytes and up. A planning simulation held to its last digit on 170 numbers, and its
> few errors were counts it had defined or copied differently.

## Phase 7: Transformer (GPT)

**Concepts:** self-attention (Q, K, V), scaled dot-product, causal mask, multi-head,
positional embeddings, transformer block (pre-norm), block MLP, residual stream, weight tying,
dropout, training windows, an evaluation stride.

- Single-head attention: forward and a hand-derived backward (the hardest backward in the
  project), gradcheck.
- Multi-head attention → block → full GPT (token and position embeddings → N blocks →
  LayerNorm → `lm_head`).
- "Overfit one batch" test (loss → ~0) as a sanity check of the whole thing.
- Training on Tiny Shakespeare and Pan Tadeusz: character-level first, then on BPE tokens,
  where dropout decides the result.

**Done when:** gradcheck passes for the whole model, and the GPT beats the phase 4 MLP on the same val split.

Plan: `tasks/07-gpt.md`

> From phase 5: the GPT's block is phase 5's pre-norm residual block with attention added:
> LayerNorm (ε = 10⁻⁵) before each sublayer, the skip an add in place, and the branches
> unscaled (GPT-2's division by √(L − 1) cost 0.025 at L = 8 under SGD, and 0.017 in the
> planning simulation under AdamW). The recipe to start from is AdamW at 3·10⁻³ with
> λ = 0.01 on every matrix and the embeddings, a warmup of 500 steps, a cosine to η/10,
> and clipping at 2, which is insurance (it clipped 0–0.1% of the residual network's
> steps); with attention the rate needs a sweep again. Check the gradients on a model of
> 1 or 2 blocks: at 8 layers even the MLP has no step whose error stays ten times below
> the tolerance (derivation 14 of `tasks/05-deep.md`). The deep MLP's val losses on phase
> 4's split are numbers to beat as well (D15 there): 1.4900 (Shakespeare) and 1.7931 (Pan
> Tadeusz), with GELU; a difference below 0.01 is training noise. Pan Tadeusz overfits
> more (val − train 0.216 against 0.085), so its weight decay is a question this phase
> inherits. `internal/diag` takes any model's tensors and `diag.Updates` any optimizer. A
> type for the block, which the MLP did not need, pays with two sublayers that each have a
> skip, and with it a `Params` method on the norms in place of `mlp`'s type switch. (The
> one check of a configuration that both the constructor and the programs call is phase
> 5b's `mlp.Config.Check`; the GPT's config gets its own, and `internal/recipe` a second
> kind of model.) A step of the deep MLP takes 2.7 ms at B = 64, a fifth of it in `math.Tanh`, which GELU's
> tanh form calls too.

> From phase 5b: with the GPT as a second kind of model in `internal/recipe`, the studio
> builds, trains and watches it on the same page. Its `Train` needs the same two hooks, a
> `Tick` after every step and a `Done` checked before each, both doing nothing when nil,
> and the model a `Losses` of each position, in evaluation, for the page's score. A run of
> the studio and one of the command line share the recipe, so the page's command line
> gives the same log to the byte (done-when 2 of `tasks/05b-studio.md`), a test worth
> keeping for the GPT. On BPE tokens the score colors tokens, each over its characters.

> From phase 6: the GPT reads `cmd/tokenize`'s files with `tokenizer.ReadBPE` and
> `dataset.ReadTokens`, compares `tokenizer.Hash` with the hash in the token file, and splits
> with `dataset.SegmentSplit` over its starts. Phase 6's review walked that path to the bigram's
> bits per byte, with step 8's numbers to 4 decimals and no new API. `tokenizer.BitsPerByte`
> over the positions scored is where the GPT on tokens meets the models on characters, and
> the numbers to beat are 2.2334 (Shakespeare) and 2.5503 (Pan Tadeusz) for phase 4's best MLP,
> 2.1496 and 2.4000 for the deep MLP, and 2.2766 and 2.6338 for the bigram on tokens; a loss per
> token compares with nothing. Open question 1 of `tasks/06-bpe.md` has the numbers for
> choosing V: V = 1024 is the recommendation (2.40 bytes per token, so 64 tokens are 154 bytes;
> 131,072 parameters in the embedding at d = 128), and 2048 a second run. As on characters, a
> position is a target, and its context may lie in another part (D1 of `tasks/04-mlp.md`).
> Three things in `internal/recipe` assume characters: `Corpus.Tok` is a `*tokenizer.Char`,
> `Load` calls `ChunkSplit`, and `KeepChunks` cuts by `dataset.Chunk`, while chunks of tokens
> have unequal lengths, so `-train-frac` needs the segments. `Corpus.BitsPerNat`, which
> `cmd/mlp` and the studio's page share, goes through `Tokenizer` and needs no change. Only a
> model on tokens lets the page score a character outside the corpus, the emoji of phase 6's
> goal. A token can be half a character:
> `Decode` returns those bytes as they are, so a sample can end inside "ł", and `encoding/json`
> turns what is invalid into U+FFFD on its way to the page. The studio's score by tokens has
> to put two tokens over one character there. No token file of phase 6 holds a special token.

> Measured in phase 7: a GPT of 810k parameters (T = 64, d = 128, 4 heads, 4 blocks, tied) beats
> every earlier model on both corpora, on phase 4's val split, each position read from 64 ids. On
> Shakespeare it reaches 1.8880 bits per byte on tokens at V = 2048 and 1.8931 on characters,
> against the deep MLP's 2.1496, and on Pan Tadeusz 2.1771 on characters against 2.4000: 12% and
> 9% lower. At the deep MLP's size it still leads, by 0.030 and 0.039 nats. Attention's backward
> passed the gradient check on its first run. The check cannot see the mask, so causality is a
> test of its own, both ways. Long context buys little at this size: 70% of the lead over the MLP
> is there at context 8, T = 16 ties T = 64, and 15 of 16 heads look 2–6 rows back. The init is
> part of the rate: matrices at 1/√d beat 0.02 by 0.036–0.054, which the planning simulation had
> as a tie. On tokens the same text is 2.4 times fewer ids, the model overfits within 4000 steps,
> and dropout decides the result: p = 0.1 on Shakespeare and 0.2 on the poem, where weight decay
> moves a twentieth as much. At the same reading of the text, tokens tie characters on
> Shakespeare and lose 0.069 on the poem, in 1.7–2.7 times less time. Three seeds of the main
> model lie within 0.0044. A step of the main model takes about 280 ms on 8 cores, 7,000 tokens/s,
> and 8 cores make its pass only 1.88 times faster than one. `cmd/train` trains the GPT from
> `cmd/tokenize`'s files, and the studio builds, trains and scores it on the same page, its command
> line giving the same log to the byte.

## Phase 7b: The studio's page *(side phase)*

**Concepts:** design tokens, contrast (WCAG's relative luminance), images for screens with two
pixels per point, the browser's `<dialog>`, a URL fragment as the page's state.

- Two tabs: Train (the recipe, the run, its charts, the runs) and Sample (the sample and the
  score). The session's state, steps and val loss show in a sticky header on both. It is not
  called Chat: the model continues a text, and a chat is phase 12.
- A "?" beside each of the page's ten parts opens a dialog that explains it, field by field:
  what it is, the presets' values, what moving it does, and where its derivation is.
- The project's logo in the header and as the tab's icon, copies scaled from `assets/`.
- A design of its own in the look of shadcn/ui's components, written by hand in CSS. There is
  no Tailwind and no shadcn/ui, since one is a CSS library and the other React components.

**Done when:**

- every input of the page is explained in a dialog, and a test holds this;
- the tab survives a reload;
- every text but a disabled control's reaches 4.5:1 contrast;
- no number of the studio changes, and the page still loads nothing from outside the program.

Plan: `tasks/07b-studio-ux.md`

> Measured in phase 7b: the page's ten parts have 54 entries of help, which explain each of its 47
> fields once, with 15 "Read only with" lines made from the table that hides the fields, and 61
> links to 42 articles of the English Wikipedia. Checked against the code and the phases' plans,
> 14 of about 190 claims in the help were wrong or imprecise, among them one number (phase 7's
> preset reaches 1.45 nats, not 1.48). A 15th was on a chart: its noise line of 0.01 had sat over
> bits per byte since phase 6. Three of shadcn/ui's colors fail WCAG's 4.5:1 here: zinc-500 on the
> tabs' grey (4.40), white on red-500 (3.76), and a ring at half opacity (2.34). `TestPageContrast`
> reads the tokens from the CSS and measures every pair. The browser's `<dialog>` gives all ten
> dialogs their modality, focus and Esc. The glue for them is 32 lines, the "Read only with" lines
> included. The one thing the browser lacked was a backdrop click that a selection dragged out of
> the text cannot fake. The page grew from 182 lines of HTML, 250 of CSS and 266 of glue to 650,
> 642 and 326, and the binary by 66 kB. All 150 mutants of the phase are killed on the final code,
> 60 by the Go tests and 90 by a checklist of 96 checks in headless Chrome, which is not
> committed.

## Phase 8: Performance and training on TinyStories

**Concepts:** profiling, allocations and GC in Go, memory layout, parallelism,
gradient accumulation, checkpoints.

- `pprof` (CPU, memory); on macOS, check where the samples land first (phase 2 found
  many on waiting threads). An allocation-free training loop: preallocated activation and
  gradient buffers (the llm.c approach).
- Parallelism: matmul, attention over (batch, head), a worker pool.
- Data loader over the token file (`syscall.Mmap` or chunked reads).
- Checkpoints: saving and loading weights and optimizer state, resuming training.
- Gradient accumulation, periodic evaluation, logging.
- Training a 1–5M parameter model on a subset of TinyStories (~2 GB of text in total).
- A Polish counterpart, on a corpus chosen at the start of this phase (the Wolne Lektury
  collection, or a Polish TinyStories-style dataset if a suitable one exists).
- Optional: hand-vectorized matmul in Go assembly (arm64 NEON).

**Done when:** the model generates coherent short stories, and we have a val loss curve and
measured throughput (tokens/s).

Plan: `tasks/08-tinystories.md`. The Polish corpus is PolishStories, read from its
Parquet file by a reader of our own (D2 there).

> From phase 5b: the studio keeps its one model and its runs in memory; saving, loading
> and resuming come with this phase's checkpoints. A run stopped halfway through its cosine
> ends 0.03–0.04 nats above one planned that short, so resuming restores the schedule's
> step and the optimizer's moments, not only the weights. The studio stores a tick of 32
> bytes per step, 32 MB at 10⁶ steps; a plain slice serves until a run is that long (D16
> of `tasks/05b-studio.md`). Every point of a log evaluates the whole val split, which on
> Tiny Shakespeare takes as long as 450 steps of phase 5's recipe, so on TinyStories a
> point may need a sample of it.

> From phase 6: in a token file a segment is a story, encoded on its own, and a program puts
> `<|endoftext|>` between stories by its id, from `BPE.Special`: `Encode` never produces it
> (D9 of `tasks/06-bpe.md`). The file is little-endian `uint16` after a header of 56 + 8·S
> bytes, so its ids are aligned for mapping. What does not scale to 2 GB:
> - `ReadTokens` reads the whole file into `[]int`: 4 GB per 500 million tokens, against 1 GB
>   as `uint16`.
> - `SegmentSplit` writes out every position, another 4 GB per 500 million; a split by ranges of
>   segments needs none.
> - The keys of `Words` are slices of the text, so training keeps the whole corpus in memory.
> - Balanced counts reach 2·B_EN·B_PL, which meets int64's 9.2·10¹⁸ at two corpora of 2.1 GB, and
>   nothing checks that.
>
> The encoder has no cache and runs on one core at 23 MB/s, about 90 s for 2 GB, so parallel
> encoding comes before a cache (D8). `cmd/tokenize` knows the two small corpora and cuts by
> chunks of 1,000 characters. Open question 2 of `tasks/06-bpe.md` waits for this phase: whether
> one joint tokenizer serves both languages. Sharing V = 4096 costs English 5% of its bytes per
> token and Polish 15%, or 9% and 10% balanced, and doubling V about pays for it.

> From phase 7: a step of the main model (810k parameters, 32 windows of 64) takes 270–293 ms on
> 8 cores, 7,000–7,600 tokens/s, and three runs at once do 13,600 in all. Its pass takes 546 ms on
> 1 core and 292 on 8, the process uses 193% CPU, and by Amdahl's law 36–47% of the one-core time
> runs on one core: attention's heads, whose products stay below `MatMul`'s parallel threshold,
> GELU's `math.tanh` (11% of the samples) and the softmaxes' `math.Exp` (4%), while waiting threads
> take 36% (the phase review of `tasks/07-gpt.md`). Where to start: attention over (window, head),
> then GELU and the softmaxes over rows. What not to start with: the copies of `cut` and `paste`
> are 4% of attention, and `Tensor.Scale` on a broadcast is 22% of a head, about 11 ms of a step
> (steps 1 and 2 of `tasks/07-gpt.md`). A pass allocates 316 MB, which an allocation-free loop
> takes back. A log point scores val and a train column of
> the same size, and a pass of val takes about 9 s on Shakespeare's characters, so on TinyStories
> a point needs a sample of val. Checkpoints restore more than the weights and the moments: the
> RNG of the dropout masks, seeded from the init, and the RNG of the batches, or a resumed run is
> another run. Without them a run's result is its last step, and the log shows where val was
> lowest. At 2.3–5.9 parameters per train token phase 7's models overfit within 4000 steps and
> needed dropout. On all of TinyStories a model of 5M parameters has some 100 tokens per
> parameter, so its p is a question to measure again, not a number to copy. The train column is
> drawn with the batches' seed, so its first runs end beside the windows of the first batches; it
> gets a seed of its own once this phase's numbers start over (the second review of
> `tasks/07-gpt.md`). `cmd/train` is the program this phase extends (D10).

> From phase 7b: saving and loading go on the Train tab of the studio's page, and its tests
> ask four things of whatever they add.
> - Every new input of a form, and every new field of the run panel, needs one entry in its
>   part's dialog, or `TestPageHelp` fails. A field read only by some choices gets its "Read
>   only with" line from `readBy`.
> - No new id may be `train` or `sample`, the tabs' fragments (`TestPageTabs`).
> - A new color token must reach 4.5:1 in a pair, or draw no text (`TestPageContrast`).
> - A link out of the page goes to the English Wikipedia, in a new tab, from a dialog
>   (`TestPageLinks`).
>
> The glue is 326 lines, 60 more than phase 5b's 266, and only checklists in headless Chrome
> test it. They live in a scratchpad and are not committed; step 4 of `tasks/07b-studio-ux.md`
> lists what they check. D2 of `tasks/05b-studio.md` names happy-dom as the next step if the glue
> grows, and the buttons of checkpoints would grow it again. The noise line differs by model.
> Phase 5 took 0.01 nats for its MLP, 0.014 bits per byte on Shakespeare's characters, and three
> seeds of phase 7's GPT on its tokens end within 0.0044. A model on TinyStories needs its own,
> and the Runs' help then gets it.

> Measured in phase 8: a training step is 4.6 to 4.8 times faster than at the phase's start,
> 67 ms for phase 7's main model and 227 ms for M at 8 windows of 256, and every log of
> phases 4–7 is the same to the byte, at any number of cores. Three changes did it, each
> measured before and after. Every op of a step runs on all cores to the same bits, and 8 cores
> made M's step 4.2 times faster than one, where they made it 2.2 (3.9 after NEON, whose
> products are a smaller share of the step). After its first step a step allocates 88 KB, not
> 1.2 GB, which gave 4–6%. A NEON kernel in arm64 assembly, the project's one file of it, gives
> the Go kernel's bits 4.1 times as fast and a step 2.3 times. The products were 73–79% of a
> one-core step before it and are half after it; GELU's tanh and the softmaxes' exponentials
> come next. TinyStories' 2.2 GB are 558M tokens at V = 4096, one file
> of 1.1 GB that a run maps and reads in place, and a split is ranges of whole stories. The
> stories of PolishStories come out of their Parquet file through a reader of our own.
> A run resumed from a checkpoint writes the same CSV as the run straight through, with AdamW,
> dropout and accumulation on, and accumulation gives the large batch within float32 rounding.
> The wider M, 4.3M parameters on 85M tokens, reaches 1.5326 nats a token on all of val, 0.550
> bits per byte against the bigram's 1.2605. The Polish M, on 4 epochs of 12.6M tokens, reaches
> 0.797 against 1.4537. Width beat depth at equal parameters by 0.037 nats, inside the seeds'
> spread of 0.073 at 10M tokens. Dropout costs at a fraction of an epoch, and at two epochs of
> PolishStories too. What the models write is graded by a rubric (D15 there). 5 of the English
> M's 44 continuations reach 2 of 3 on every point, against the 30 that the phase asked, so that
> part of the goal is not met. The model takes up the prompt's situation in 35 and ends all 44,
> but names drift in 30, and 26 are mostly ungrammatical. The Polish M has 0 of 20, with
> made-up words in every one. The studio saves, loads and resumes a checkpoint.

## Phase 9: Inference and evaluation

**Concepts:** autoregressive generation, temperature, top-k, top-p (nucleus), KV cache, perplexity.

- Sampling strategies and a generation CLI (`cmd/sample`).
- KV cache, with a speed comparison with and without it.
- Perplexity on the test split.

**Done when:** generation with the KV cache produces identical logits to a full forward pass and is clearly faster.

Plan: `tasks/09-inference.md`. The sampler is one function of a row of logits, and the
cache shares attention's code path with training, to the bit. Past T the window shifts by T/2.
What sampling changes is measured on val and by a sweep before anything is graded, and the test
split of every model of phases 3–8 is read once, in one table.

> From phase 5b: the studio's sample has a length and a seed only; temperature, top-k and
> top-p join its form here.

> From phase 7: `gpt.Model.Sample` recomputes the whole window for every id (D14 of
> `tasks/07-gpt.md`), which is the baseline that the KV cache is measured against. `Losses` gives
> one loss per position, each read from T ids, which perplexity needs. The test split is best
> reported at a stride of 1, `LossAt(ids, pos, 1)`, as phase 7's tables are: it costs T passes
> over the split, about 3 minutes on Shakespeare's tokens and 8 on its characters with three runs
> at once, and the log's stride of T/2 reads 0.0003–0.0165 bits per byte lower on every row. A
> sample on tokens can end inside a character. `PrintSample` and the studio replace what is not
> UTF-8 when they show it, and the ids stay as drawn. On tokens `FirstTarget` cuts 16 ids, and Shakespeare's
> chunk 0 is in test, so its test on tokens lacks a few more bytes than on characters: compare in
> bits per byte over the bytes scored.

> From phase 8: the stories are where sampling is measured. The English M on 85M tokens and the
> Polish M are in `checkpoints/` (not in git, `mw85.ckpt` and `plm.ckpt`), and
> `go run ./cmd/train -resume <file> -prompts -n 0` continues the 44 prompts of the TinyStories
> paper or 20 Polish openings with seed 1 and 400 ids, cut at the first `<|endoftext|>`.
> `tasks/08-tinystories/` holds every continuation of plain sampling with its grades by D15's
> rubric, which is the baseline for temperature and top-k: 5 of 44 at 2 or more on every point.
> What fails is what a sharper draw should help: names that change within a few sentences
> while the prompt's names sit in the window, and made-up words (1.9% of the words in English,
> 5.1% in Polish, are not in train). On these corpora test is half of TinyStories' valid file,
> 13,815 stories, and 5% of PolishStories. At a stride of 1 and T = 256 it costs 714M tokens of
> forward passes, about 8 hours on M, and a KV cache does not shorten it, since every window
> starts again at position 0 of the learned table. So report the stories' test at S = T/2, as
> phase 8's table does, and keep a stride of 1 for the small corpora. Every element of a matrix
> product sums its terms in the order p = 0 … k−1, whatever the shape, the kernel or the cores
> (derivation 6 of `tasks/08-tinystories.md`), so a row computed alone should have the bits of
> that row in a whole product: the KV cache's logits can be asked to equal the full pass to the
> bit. A product of one row has no 4×16 block for the NEON kernel and runs in Go, at about a
> quarter of its speed. The cache belongs among the buffers a model keeps (D10 there): a result
> lives until the next call.

> Measured in phase 9: one sampler, `nn.Sampler`, draws for both models, the programs and the
> studio, with one uniform number per id. At τ = 1 with nothing cut it draws what `nn.Draw` draws
> from the softmax, to the bit, so phase 8's two reports repeat byte for byte, and each setting
> draws each id with derivation 3's probability, checked over a grid of 10⁶ values of the
> uniform number. A radix sort orders the ids for top-k and top-p, at 5% of a cached step on M.
> The KV cache gives the full pass's logits to the bit at every position, on random models and
> on two checkpoints, and past T the window shifts by T/2. With a NEON path for a product of one
> row, a cached id at the full window is 19.6 times faster than the window computed again on M,
> and 28.3 times at GPT-2's shape, where the phase asked 5 and 10. The 44 prompts take 3.2 s,
> against 175 s in phase 8's report. `cmd/sample` streams a sample of any checkpoint, and the
> studio samples with temperature, top-k and top-p.
> The models are calibrated: their loss on val is least within 0.03 of τ = 1, and a lower τ only
> costs loss. Of 13 settings, top-k 10 passes the rule against real stories with the fewest
> made-up words. At seed 1 it takes the English M from 5 to 15 of 44 continuations graded 2 or
> more on every point, against the 30 that phase 8 asked. Grammar moved most, 41 of 44 mostly
> grammatical against 18, and consistency least: 25 still slip more than once, against 30. At a
> repeated name the model ranks the true id first in 72% of cases, and no setting draws a name
> that the model does not rank first. The Polish M stays at 0 of 20, and ranks a repeated name
> first in 45%. The test split, read once for the 18 models and 8 bigrams of phases 3 to 8, is
> within 1.4 standard errors of val for every one. The wider M ends at 0.551 bits per byte on
> TinyStories' test.

## Phase 10: Verification with GPT-2 (124M) weights

**Concepts:** the safetensors weight format, architectural parity with the original, the GPT-2 tokenizer.

- A safetensors parser (8-byte length + JSON header + raw data; stdlib is enough).
- Loading GPT-2 124M weights (~500 MB in float32) into our architecture, and its vocabulary
  and merges into our BPE.
- Text generation.

**Done when:** our code with the official weights generates sensible English text. That proves
our forward pass matches GPT-2.

Plan: `tasks/10-gpt2.md`. Loading is naming: each tensor of the file fills one parameter,
and only the 256 rows of the bytes move, since GPT-2 numbers its byte tokens in another order.
Parity is checked by published outputs, without an oracle: a greedy text of Hugging Face's, which
the planning prototype already reproduced byte for byte, tiktoken's ids, and lm-eval's LAMBADA.
Then GPT-2 is set beside our models on our four corpora and on TinyStories' 44 prompts.

> This phase can be done right after phase 7 as an early, strong correctness check.

> From phase 6: `tokenizer.SplitGPT2` is GPT-2's pattern, cut by a hand-written scanner and
> checked against Go's `regexp` on any bytes (derivation 5 of `tasks/06-bpe.md`). `BPE` applies
> merges by rank as GPT-2 does, and puts them at 256 + rank, so `<|endoftext|>` is 50,256 =
> 256 + 50,000 + 0, and 50,257 tokens fit a `uint16` token file. What is left to bridge:
> GPT-2 numbers its 256 byte tokens in another order, through `bytes_to_unicode`, which is one
> permutation of 256 ids (D1), and `vocab.json` and `merges.txt` write bytes through the same
> table. A reader takes them once, into `BPE` through `newBPE` (D11), after which `WriteTo`
> gives our own file. `\p{L}`, `\p{N}` and `\s` come from Go's `unicode` tables here and from
> Python's `regex` there, so a character that only one of them knows may be cut differently.

> From phase 7: the GPT is GPT-2's layout.
> - `nn.Linear` computes X·W with W in×out, the layout of GPT-2's `Conv1D`, so its matrices go in
>   as they are stored.
> - `Attention.Proj` is `c_attn`, with Q, K and V in that order and each head's d_h columns side
>   by side, and `Out` is `c_proj`. Every Linear has its bias.
> - LayerNorm's ε is 10⁻⁵, GELU is the tanh form, positions are a learned table, and `Norm` is
>   `ln_f`.
> - The head is the embedding's table (D5), as GPT-2's `lm_head` is `wte`.
> - The scores are scaled by 1/√d_h. The mask is a softmax over the prefix, which GPT-2's large
>   negative number gives too, as its exponential is 0 in float32.
>
> So loading is naming: each tensor of the file has one field of `gpt.Model` or of a `Block`, and
> `Config{V: 50257, T: 1024, D: 768, Heads: 12, L: 12}` passes `Check`. What it costs:
> - `gpt.New` draws 124M numbers that the file replaces.
> - A forward pass keeps every head's T×T matrix A for a backward that inference never runs,
>   604 MB at T = 1024.
> - Without phase 9's KV cache each sampled id is a forward pass over the window, about 2·85M FLOPs
>   per id in it, so seconds per id at a full window. Doing phase 9 first, or sampling after a
>   short prompt, keeps that small.

> From phase 8: a file of float32 weights can be mapped and read in place, as `dataset.MapTokens`
> reads a token file (D5 and derivation 8 of `tasks/08-tinystories.md`): little-endian data at
> an aligned offset is `unsafe.Slice` of the mapped bytes, on darwin and linux, with a read
> elsewhere. Safetensors' own writer pads its JSON header to a multiple of 8 bytes, so its
> tensors start aligned, and where they do not, a copy serves, as `idsOf` copies the ids. A
> token file holds ids below 65,536, so GPT-2's 50,257 fit. At 124M parameters a training step
> is out of reach, but a forward pass is not: on 8 cores the products run 420–509 GFLOPS at
> 512³ and 1024³ (step 13 there), and a token of a full window costs about 2·85M FLOPs.
> `recipe`'s checkpoint is the format of our own runs and keeps the optimizer's moments; GPT-2's
> weights need no checkpoint, only a reader.

> From phase 9: `gpt.Model.Generate` draws through a KV cache whose logits are the full pass's to
> the bit, so a sample of GPT-2's weights checks `Forward` too. At GPT-2's shape with random
> weights, on 8 cores:
> - a cached id at a full window of 1024 takes 26.5 ms, and a prefill of 1024 rows 742 ms;
> - the cache holds 75.5 MB, 2·L·T·d float32s;
> - past T the window shifts by T/2, a prefill of 513 rows every 512 ids;
> - the head is transposed once per sample, 80 ms at V = 50,257;
> - `nn.Sampler` takes any V: a plain draw is 0.34 ms at 50,257, top-k or top-p 0.63–0.66 ms.
>
> `cmd/sample` reads a checkpoint of our own runs (`recipe.Resume`), so GPT-2's weights need a
> way in beside it. A sample stops at `<|endoftext|>` only on a corpus of stories
> (`Corpus.Ends`, D4 there), and GPT-2's is id 50,256. Only bits per byte compare across
> tokenizers (D9 there), so GPT-2's loss on our corpora reads beside step 11's table in them.

> Measured in phase 10:
> - **The way in.** Our own safetensors reader reads GPT-2's file, 160 tensors of F32, and
>   refuses every malformed file of its list; a fuzz target holds that no input panics.
>   GPT-2's tokenizer is our `BPE` with the 256 byte ids permuted. It gives tiktoken's ids for
>   its 19 test strings, and `vocab.json`'s id for every token.
> - **Loading.** It is naming: `gpt2.Load` fills a `gpt.Model` of 124,439,808 parameters from
>   every tensor once, moves only the rows of the bytes, and checks the 12 masks. A random model
>   written as GPT-2's files loads back with its logits to the bit. Of the 2.8 s that a program
>   waits, `gpt.New` takes 2.4 s.
> - **Parity, by published outputs alone.**
>   - Hugging Face's greedy text, byte for byte, through `Generate` and through `Sample`.
>   - On GPT-2's weights, the cache's logits equal `Forward`'s to the bit, up to 1024 ids.
>   - LAMBADA: 1,678 of 5,153 and a perplexity of 40.0554, lm-eval's to every digit, in 4 min
>     at 5.3 GB.
> - **The evaluation.** At GPT-2's shape it runs one window a batch: 351 ids a second at
>   2.62 GB, against the planning prototype's 280 at 6.8 GB. The head's product, whose Hᵀ of
>   154 MB does not fit the L2, runs in tiles of 256 columns at 376 GFLOPS, against 77 whole.
> - **Domain beats scale.**
>   - On our test splits, in bits a byte, GPT-2 beats our best model on Shakespeare by 0.078,
>     3.4 standard errors.
>   - It loses on TinyStories, 0.831 against the wider M's 0.551, and on Polish by more than a
>     bit a byte.
>   - On the 44 prompts at M's setting, none of its continuations is graded 2 or more on every
>     point, against M's 15. Its grammar is better (37 graded 3, against 11), but it ends 3 of
>     44 and leaves the genre, with violence in 13.
> - **Done later.** The studio's step for GPT-2 (D13 there), skipped at the user's decision, was
>   done after phase 10b (2026-11-16): GPT-2 samples and scores beside the session's model, and a
>   score says its bits per byte, so one text's two scores compare on the page.

## Phase 10b: The GPU, through Metal *(side phase)*

**Concepts:** how Go calls C without cgo (dynamic imports, trampolines, the runtime's
`syscall.syscall9`), AAPCS64, Objective-C's runtime and its ownership rules, a GPU's threads,
SIMD groups and threadgroups, Metal's command buffers, unified memory, the roofline, a matrix
product in tiles on `simdgroup_matrix`, determinism without atomic adds, and the error of a
float32 sum in any order.

- `internal/metal`: Objective-C and Metal from Go, with no cgo, on darwin/arm64. Buffers are Go's
  own memory, which the GPU borrows with no copy. Kernels are MSL, embedded and compiled at run
  time, without fast math.
- `internal/gpu`: one general matrix product, `C = α·op(A)·op(B) + β·C` with strides and two
  batch indices. It also holds the other kernels of a training step, each checked against the CPU
  op it replaces, and a GPT whose parameters the CPU's `gpt.Model` shares.
- `cmd/train -gpu`: training and evaluation on the GPU. AdamW, checkpoints and sampling stay on
  the CPU, unchanged. The CPU stays the default, and the GPU's oracle.

**Done when:**

- the product reaches 1.2 TFLOPS or more at 2048³;
- a step of the wider M runs three times phase 8's tokens a second;
- GPT-2 on the GPU gives the post's greedy text byte for byte, LAMBADA within a derived count
  of near ties, and Shakespeare's val three times faster than phase 10;
- phase 8's runs of S and the wider M, again on the GPU, are measured against the CPU's;
- every log of phases 4 to 10 is unchanged.

Plan: `tasks/10b-gpu.md`

> Measured in phase 10b:
> - **The call.** Go calls Objective-C and Metal with `CGO_ENABLED=0`: dynamic imports, three-line
>   trampolines and the runtime's `syscall9`. A message costs 23 ns on a P-core. Every other
>   platform, and `purego`, builds a stub whose `Default` returns `ErrUnsupported`. Metal's API
>   validation (`MTL_DEBUG_LAYER=1`) passes every test of `metal` and `gpu`.
> - **The machine.** The GPU's peak is 3.40 TFLOPS, its bandwidth 89–92 GB/s, and the ridge
>   between them 37–38 FLOPs a byte. A batch's round trip is about 110 µs, and a dispatch among
>   1,000 costs 1.3 µs, so a pass is one command buffer.
> - **The product.** One kernel computes every product of a step and of an evaluation, in tiles
>   of 32×32 on 8×8 SIMD-group matrices, with the CPU's bits. It runs 2,479–2,508 GFLOPS at
>   2048³, 74% of the peak and 4.9 times NEON's best, against the bar of 1,200. Derivation 4
>   bounded tiles by memory; on the M3 the caches serve most reads, and registers bound a tile.
> - **The kernels.** Each is checked against the CPU op it replaces: the same bits where the
>   operations are the same, the column sums in float64 by integers among them, and a derived
>   bound elsewhere. Every backward kernel passes the gradient check on the GPU.
> - **The model.** The GPU's logits, loss and gradients lie within 10·Δ of the CPU's, where Δ is
>   the largest change of an output when every weight moves by one ulp (derivation 6 there). On
>   GPT-2: the post's greedy text byte for byte; LAMBADA's 1,678 and 40.0554 with no passage
>   turned, in 40 s against 4 min; Shakespeare's val at 2,377 ids a second, 6.8 times phase
>   10's; the four corpora's val within the floor of phase 10's bits a byte, in 4.5 min against
>   31.
> - **Training.** `cmd/train -gpu` runs the passes on the GPU, over the `gpt.Model`'s own memory,
>   so a checkpoint resumes on either device. A step of the wider M runs 39,300–39,510 tokens a
>   second, 4.7 times phase 8's, against the bar of three times. Phase 8's runs again: S to its
>   1.9609 in 4.6 min of steps against 26, the wider M to 1.5320 against 1.5326 in 32 min
>   against 2.8 hours. The GPU did not slow over half an hour.
> - **Training is chaotic, the recipe is not.** S's run stayed within 10⁻⁵ of the CPU's, while
>   M's left it after the warmup and ended at weights 0.66 apart, with the same val to 0.0006.
>   A checkpoint's bits belong to its device; its val belongs to the recipe and the data.
> - **Not done.** AdamW and the norm on the GPU (step 8b, 4% of a run's step) and a fused
>   attention (step 8c, 20% of a pass at T = 256) were measured and left, at the user's decision.

## Phase 11: Modern improvements *(optional)*

- RMSNorm, RoPE, SwiGLU, possibly GQA. Each compared against the baseline GPT in a controlled experiment.
- A mini scaling-laws experiment: several model sizes at the same FLOP budget.
- bf16 emulated on `uint16`, to understand mixed precision (not for speed).

**Done when:** each change is an option of `gpt.Config` whose zero value keeps GPT-2's layout,
with its gradient check on the CPU and on the GPU, and is measured against GPT-2's layout over
paired seeds by a rule written before the runs; isoFLOP curves at three budgets give our
compute-optimal size, and a law fitted on them predicts phase 8's runs; three ways to train in
bf16 are measured against float32.

Plan: `tasks/11-modern.md`. Each change is written twice, the CPU's op the oracle and the
GPU's kernel the experiments' engine. Five variants (GPT-2's layout, each change alone, all
three) train S on TinyStories with five seeds each, paired by their data, and for RMSNorm and
RoPE by their initialization too. The scaling law runs on GPT-2's layout, so that phase 8's four
runs are points to test it on. bf16 is trained three ways (products in bf16, weights to nearest,
weights stochastically), and planning already measured that 81% of the wider M's last updates,
and every step of its weight decay, would be lost in bf16 weights. GQA and a cache that rolls
with RoPE are optional steps; after step 8 the user chose both.

> From phase 8: a run of S's 27M tokens now takes 26 minutes of steps and one of M's 85M about
> 3 hours, so several sizes at the same FLOPs fit in a day. Phase 8 has two points of such a
> law at 20 tokens a parameter: S at 1.9609 nats on all of val and the wider M at 1.5326, with
> the two M at 20M tokens, deeper 1.8746 and wider 1.8372. The noise line of a model on
> TinyStories is three seeds of S at 10M tokens, 0.073 nats apart (a standard deviation of
> 0.039), so a change of the architecture needs more than that, or more seeds. Where a step's
> time goes now, on one core at M: the products 50%, `math.Exp` 12%, GELU's tanh 10% and the
> transposes 8%. SwiGLU trades the tanh for a sigmoid, and RMSNorm is LayerNorm less a mean.
> The NEON kernel's contract is the Go kernel's bits (derivation 6 there), so a product in bf16
> needs a kernel of its own, or Go's.

> From phase 9: with learned positions, nothing of the cache survives a slide of the window,
> since every key holds its position. So past T the window shifts by T/2 and is filled again,
> about 3% of a step on M (derivation 8 of `tasks/09-inference.md`). RoPE puts the position into
> the product of q and k, which a rolling cache needs. What sampling could not fix is the
> model's. At a repeated name M's true id is the most probable in 72% of cases and the Polish
> M's in 45%, and the best setting still leaves 25 of 44 stories that slip more than once. A
> larger model can be read first by what needs no reader: the copy of names on val
> (`TestDistribution`) and the proxies against real stories (`TestSamplingSweep`). The test
> split has been read once for every model of phases 3 to 8; a new model reads its own once,
> at the end, by `-test`. The models use their whole window, a little: at random places in val
> the wider M gains 0.041 nats from a context of 65–128 ids to one of 193–256.

> From phase 10:
> - **GPT-2's weights pin our forward pass.** `TestGPT2Greedy`, `TestGPT2Cache` and `TestLAMBADA`
>   read GPT-2's files, and phase 10 holds each to Hugging Face's or lm-eval's numbers to the last
>   digit. So RMSNorm, RoPE and SwiGLU come in as options of `gpt.Config`, whose defaults keep
>   GPT-2's layout, and `gpt2.ReadConfig` keeps refusing what changes the pass (derivation 4 of
>   `tasks/10-gpt2.md`).
> - **A law of scale needs one domain.** GPT-2, 29 times the wider M, reads TinyStories at 0.831
>   bits a byte against M's 0.551, and Shakespeare at 0.078 better than our best. Sizes compared
>   at the same FLOPs belong on one corpus, and GPT-2 is not a point of a law on ours.
> - **The scale of the stream** is bf16's question. GPT-2's residual stream reaches |x| = 3,068
>   after block 10, with a root mean square of 8.75, where bf16 keeps 8 bits of mantissa.
> - An evaluation at any shape keeps its batch within 2.75 GiB (`evalBudget`). A product whose B
>   passes 16 MiB runs in tiles of 256 columns, to the same bits.

> From phase 10b:
> - **Runs are cheap on the GPU.** S's 27M tokens take 4.6 minutes of steps there and the wider
>   M's 85M take 32, about 1.1 TFLOPS by 6N. Several sizes at the same FLOPs, each with more
>   than one seed, fit an afternoon. Two runs on the GPU give the same bits, as on the CPU.
> - **A new layer is written twice.** The CPU's op stays the oracle, with its gradient check.
>   The GPU's kernel is checked against it: the same bits where the operations are the same,
>   and a bound derived before the GPU's numbers are seen elsewhere (derivations 6, 8 and 10 of
>   `tasks/10b-gpu.md`), and its backward passes the gradient check on the GPU. Until then
>   `gpu.NewModel` refuses the option, as it refuses dropout. RMSNorm is LayerNorm's row kernel
>   less a mean, SwiGLU's sigmoid is the GPU's `exp` (1.39 ulp without fast math), and RoPE
>   turns q and k before the product.
> - **Compare models by val over seeds, never by a checkpoint.** The wider M on the GPU left
>   the CPU's run after the warmup and ended at weights 0.66 apart, with the same val to
>   0.0006. The rounding of another device is one more seed.
> - **Attention waits on memory.** Its products at d_h = 32 are left of the roofline's ridge, at
>   about 1 TFLOPS. A fused attention (step 8c, not taken) is worth it once windows are long:
>   attention is 20% of a pass at T = 256 and 48% at T = 1024.

> Measured in phase 11:
> - **The changes, as options.** RMSNorm, SwiGLU, RoPE and G heads of keys and values are options
>   of `gpt.Config`, the recipe and `cmd/train` (`-norm rms`, `-act swiglu`, `-pos rope`,
>   `-kv-heads`), each with its gradient check, and its kernel on the GPU within a bound derived
>   before the GPU's numbers. Their zero values are GPT-2's layout: GPT-2's parity tests and the
>   logs of phases 4 to 10 give the same numbers, and S's run on the GPU the same bits. On the CPU
>   the three save 12% of a step, SwiGLU's SiLU most of it; on the GPU, whose step is its
>   products, they cost within 1%.
> - **The noise of a run.** S's 27M tokens on the GPU at five seeds of the initialization and five
>   of the data: σ_init = 0.0077 and σ_data = 0.0054, 0.0094 together, a quarter of phase 8's 0.039
>   at 10M tokens. The noise grows as a run gets shorter: at 10¹⁴ FLOPs a run of 505 steps has a
>   standard deviation of 0.128 over its seeds. Pairing the variants by seed bought almost nothing,
>   since a seed's luck does not carry from one layout to another.
> - **What helps at S,** five seeds each against GPT-2's layout, by a rule written before the runs:
>   RoPE, by 0.078 nats [−0.096, −0.060], with 2.4% fewer parameters; all three, by 0.058.
>   RMSNorm (+0.004) and SwiGLU (+0.023) are within the noise. One head of keys and values hurts,
>   by 0.043; two are within the noise. At the wider M, RoPE takes val from 1.5320 to 1.4898 and
>   test from 1.5367 to 1.4938, a perplexity 4.2% lower. Its 44 stories pass phase 8's rubric 10
>   times against M's 15, which one seed of each cannot tell apart.
> - **How to spend a budget.** 39 runs at 10¹⁴, 3·10¹⁴ and 10¹⁵ FLOPs, five sizes each, in 5.4
>   hours on the GPU. The best size grows as C^0.63 when N counts the embedding (Chinchilla's
>   count) and as C^0.89 when it does not (Kaplan's): on the same runs the two counts disagree by
>   0.26. The best model has 29, 21 and 16 tokens a parameter, so Chinchilla's 20 holds at
>   3·10¹⁴, where phase 8's S sat at its optimum. A law L(N, D) fitted on the runs predicts phase
>   8's four runs within 0.023 nats, the wider M at 2.4 times the largest budget within 0.002. Its
>   floor is about 1.2 nats, and its exponents are weakly determined.
> - **bf16.** Rounding on the bits agrees with a reference on all 2³² float32 patterns, and a
>   product of rounded operands summed in float32 is the float32 kernel's on them, to the bit, on
>   the CPU and on the GPU. Training S: products in bf16 change nothing measurable (−0.0007);
>   weights stored in bf16, rounded to nearest, hurt by 0.089, since 22% of the updates are lost
>   at the peak rate and 84% at the end, where derivation 7 predicted 22.3% and 81.2%; stochastic
>   rounding takes it back (+0.002). At inference, M's weights or stream in bf16 move val by under
>   0.0002, and GPT-2's weights in bf16 score Shakespeare 0.017 nats lower, 20 standard errors,
>   for a reason not found. fp16 would flush 2% of M's gradient to zero. Its entries span 39 of
>   fp16's 40 binades, so one scale of the loss, 2²⁰, keeps every entry, with almost no room.
> - **The cache.** At GPT-2's shape, one head of keys and values shrinks the cache from 75.5 to
>   6.3 MB and a cached step at 1024 ids by 17%. With RoPE a cache can roll past T, dropping its
>   oldest position: on val it reads as well as the window (+0.0003) and beats phase 9's shift by
>   0.002, and by 0.017 in stories begun more than T ids before, at a cached step's price and with
>   no prefill.
> - **The studio** builds a GPT with each option, loads a checkpoint with any of them, and trains
>   on the GPU at a switch: phase 7's GPT 3.6 times faster than on the CPU.

## Phase 12: Fine-tuning

- SFT on instruction → response data; loss masking on the prompt; a chat template.
- Optionally LoRA.

**Done when:** GPT-2's tokenizer has the chat template's three tokens, which no text encodes to;
GPT-2 grows by their rows at the mean within derivation 2's bound; the masked loss on padded
batches passes the gradient check on the CPU and on the GPU, and gives each conversation's loss
as that conversation alone; `cmd/train -base gpt2 -corpus oasst -gpu` fine-tunes and resumes to
the bit; the rate and the mask are decided by rules written before the runs; the final model is
measured against GPT-2 in a plain template on held-out replies, its stops, a rubric graded blind
and what it forgot; `cmd/sample -chat` answers a question and stops at `<|end|>`.

Plan: `tasks/12-finetune.md`. No longer optional, since phases 13 to 15 converse with
its model. GPT-2 (124M) is fine-tuned on OASST1's English conversations (Apache 2.0), the best
path of each tree, split by tree before any run. The template is three special tokens,
`<|user|>`, `<|assistant|>` and `<|end|>`, the ones phase 16 reserves; their rows start at the
mean of GPT-2's table, which bounds what they do to its distribution by ln(1 + 3/V). The loss is
a weighted mean over the replies' ids, in batches of conversations padded on the right by length,
one pass a step, since accumulating the means of masked parts would weigh short replies more.
A fine-tune is a recipe (`cmd/train -base gpt2 -corpus oasst -gpu`), so its checkpoint loads
wherever a GPT's does. Two experiments by rules written first (the rate, the mask), every run
three epochs, so the winning run is the final model, measured against GPT-2 prompted with a plain
template: loss on held-out replies in bits per byte, how often it stops, a rubric graded blind,
and what it forgot. The review counted the data: 3,617 English conversations, 1.31M ids. LoRA is
an optional step.

> From phase 10:
> - **GPT-2 is the base at hand.** `gpt2.Load` gives it as a `gpt.Model`, whose backward is
>   ours. What a step costs is not measured. From phase 10's numbers:
>   - a window of 1024 takes 0.87 s through the blocks;
>   - the head and the loss take about 1.2 ms a row;
>   - a step is about three forward passes (6N against 2N FLOPs).
>
>   So SFT should run on the order of 150 tokens a second, a million tokens in about two hours.
>   AdamW's two moments add 1 GB to the 1 GB of weights and gradients.
> - **Where a text ends is learned from the data.** In WebText `<|endoftext|>` closes a whole
>   page, so GPT-2 ended 3 of 44 stories within 400 ids, where M, trained on an
>   `<|endoftext|>` after each story, ended 99.5%. A chat template's end of a turn must be in
>   every example. GPT-2 has no token for it but `<|endoftext|>`. A new special token is a new
>   row of `wte`, and 50,257 + k ids still fit a `uint16`.
> - **Read the data's characters in GPT-2's tokens.** GPT-2 cuts “ and ” into two ids each, so
>   top-k 10 drew wrong third bytes, invisible characters among them (step 9 of
>   `tasks/10-gpt2.md`). A fine-tuning set heavy in such characters teaches pairs of ids.
> - **The studio has its seam.** Phase 10's step 10 (D13 there), done after phase 10b, gives
>   `Sample` and `Score` a `Source`: the session's model or GPT-2, which loads at its first use
>   and never trains, through `lm`, what a sample and a score use of a model. A fine-tuned GPT-2
>   is a checkpoint of a run, the session's model; GPT-2 stays beside it to compare.

> From phase 10b:
> - **GPT-2 trains on the GPU's code path already.** `gpu.NewModel` takes any `gpt.Model`, and
>   `LossGrad` is checked within the floor on small models. At GPT-2's shape a step is not
>   measured. From the GPU's evaluation, about 0.21 s a window of 1024, and a step of about
>   three passes, SFT would run on the order of 1,000 tokens a second, against the CPU's 150.
> - **AdamW on the CPU grows with the parameters, not the tokens.** At M it took 7.5 ms, 1.75 ns
>   a parameter. At GPT-2's 124M that is about 0.2 s a step, a fifth of a step of one window,
>   so step 8b (AdamW on the GPU) comes back, or a step accumulates several windows.
> - **The GPU runs without dropout** (D7 of `tasks/10b-gpu.md`). A fine-tune that wants it runs on
>   the CPU, or adds a kernel of the mask.
> - **Memory.** The training pass keeps each block's activations. At T = 1024 attention's
>   probabilities alone are 604 MB a window, beside 1 GB of weights and gradients and AdamW's
>   1 GB, all in the 16 GB that the CPU and the GPU share.

> From phase 11:
> - **GPT-2 keeps its layout.** It has LayerNorm, GELU and a learned table, and `gpt2.ReadConfig`
>   refuses every option of phase 11. Of the options, RoPE alone helped, by 0.078 nats at S and
>   0.042 at M. A model of our own, trained for a conversation, would take it; GPT-2 cannot.
> - **A fine-tune is a short run, and short runs are noisy.** Over seeds, S's val has a standard
>   deviation of 0.009 nats after 3,300 steps, and a run of 505 steps one of 0.128. The settings of
>   a fine-tune compare over several seeds, by a rule written before the runs (D9 of
>   `tasks/11-modern.md`), and never by one run.
> - **The rate depends on the size.** At 3·10¹⁴ FLOPs, twice phase 8's rate helped the family's
>   model of 0.75M parameters by 0.07 nats, within the noise, and hurt the one of 5.2M by 0.27.
>   GPT-2 is 29 times the wider M, so its rate is measured, not carried over.
> - **bf16 in a fine-tune.** Products in bf16 cost nothing measurable in the loss, but run 9%
>   slower on the M3's GPU, which has no bf16 units. Weights stored in bf16 lose every update
>   below half their spacing: 22% of them at S's peak rate of 3·10⁻³, 84% at its last of
>   3·10⁻⁴, and the share grows as the rate falls. So a fine-tune keeps its weights in float32,
>   or rounds them stochastically (`-precision bf16-weights-sr`, within the noise of float32 at
>   S).
> - **The studio trains on the GPU.** Its switch takes any GPT at a dropout of 0, so a fine-tune
>   in the studio can run there.

> Measured in phase 12:
> - **The data.** OASST1's 10,364 ready trees give 3,668 English best paths, 1.48M ids in GPT-2's
>   tokens with the chat tokens, 86.8% of the targets in replies. Cut to their whole exchanges in
>   T + 1 ids, 3,617 conversations and 1.31M ids remain, split by tree 3,302, 183 and 183 before
>   any run. GPT-2 cuts 2,047 of their 6,621 characters outside ASCII into more than one id.
> - **A step of GPT-2's shape on the GPU,** at 4,096 padded ids: 1,830 to 2,070 ids a second, and
>   10.7 GB at t = 1,024, the process's peak plus the device's buffers, since Metal wires the
>   pages of its buffers out of the resident size. The masked step costs what a plain one does,
>   within 1.2%, and a fine-tune of three epochs, 930 steps, takes 41 to 43 minutes.
> - **New rows at the mean cost nothing measurable.** GPT-2 grown by three rows at the mean of its
>   table scores Shakespeare 1.8·10⁻⁷ nats higher, 330 times under the bound ln(1 + 3/V). The same
>   rows at 0 cost 112.8 nats, the prediction from LSE(z) exactly: GPT-2's logits sit far below 0,
>   with a median LSE of −102 nats.
> - **The masked loss is one weighted pass.** A padded batch gives each conversation's loss as that
>   conversation alone, to the bit on the CPU. On the GPU the cross-entropy's kernel already read a
>   coefficient a row, 1/n, and now reads w_r/W: no kernel changed.
> - **The rate and the mask, by rules written first.** Of four rates from 10⁻⁵ to 3·10⁻⁴, 3·10⁻⁵
>   takes val's replies from 2.5105 to 2.1240 nats, best after the second of three epochs: 3,253
>   train conversations overfit within three epochs at any rate above 10⁻⁵. The loss on the whole
>   conversation hurts, by 0.0013 nats [+0.0006, +0.0021] over three paired seeds, so the mask
>   stays. A fine-tune's noise by the order of its batches is σ = 0.0011 nats, a fifth of phase
>   11's σ_data from scratch. Adam's step is noise to each weight (ρ = 0.23, 1/√19), and the
>   matrices move by 0.6% of their scale at the rate picked.
> - **The final model** (`checkpoints/phase12/final.ckpt`) against GPT-2 in a plain template: val's
>   replies at 0.6740 bits a byte against 0.7599, and test's, read once, at 0.6880 against 0.7764,
>   11% lower, paired by conversation. 91.6% of 500 replies end with `<|end|>` [89.1, 94.1], below
>   the bar of 95%, against GPT-2's 58%. Graded blind by a rubric written first, 34 of 52 replies
>   pass against GPT-2's 1, and 2 have their facts right: SFT taught the form of a reply, not
>   knowledge. Its sampler, chosen on val, is τ = 1 at top-p 0.95, since sharper settings loop.
> - **What it forgot is what it never read.** Shakespeare's val fell by 9.35% and TinyStories' by
>   3.56%, since OASST's replies are English prose broken into lines. The ids that train never
>   targets rose by 0.65 to 1.27 nats each, and through them alone the Polish corpora by 2%. LAMBADA
>   lost 44 of its 1,678 correct, its perplexity ×1.052.
> - **LoRA** of rank 8 beside each Proj and Out, with the chat tokens' rows of C, trains 0.36% of
>   the numbers. At its rate, 10⁻³, it gets 97% of the full fine-tune's fall of val and is 0.0113
>   nats worse [+0.0078, +0.0149] over three paired seeds; it overfits less, and a step is 7–8%
>   faster. Merged into the matrices, its val moves by 7.2·10⁻⁸ nats, 0.23 of the noise floor's
>   10·Δ.
> - **`cmd/sample -chat`** asks the final model a question and stops at its `<|end|>`. The studio
>   loads it, samples a continuation of its template, and shows each special token by its name.

Phases 13 to 15 come after phase 12 (the user's decision, 2026-11-16): a conversation with the
fine-tuned model, then on the desktop, then released as an app. Phase 10's skipped step 10, the
studio's GPT-2, was done right after phase 10b's review: its seam (a model in the studio without
training, `Source` and `lm`) is what all three build on.

## Phase 12b: CUDA on Windows *(side phase)*

Added on 2026-11-28 for the book, which covers phases 0 to 12: phase 10b runs only on a Mac,
and most readers who have a GPU have an NVIDIA card under Windows. It is also the first step
towards Big Tolk's CUDA (see Decisions). It comes after phase 12 and before phase 13.

**Concepts:** a DLL called from Go without cgo (`syscall.LoadDLL`, `SyscallN`, the Windows x64
calling convention, pinning Go's memory while C holds it), CUDA's driver API (a context,
modules, streams, a kernel's launch), CUDA C compiled at run time by NVRTC without fast math
(`--fmad=false`), memory that the CPU and the GPU do not share and the cost of a copy over PCIe,
warps and shared memory beside Metal's SIMD groups and threadgroup memory.

- **Windows first, on the CPU.** The whole module builds and its tests pass on windows/amd64.
  `GOOS=windows go vet ./...` passes since phase 12's review, and the tests that read what the
  process has used, such as `testutil.MaxRSS`, build there since this phase's step 2, from
  `GetProcessMemoryInfo`'s peak and its kin. The CPU's product runs the generic Go kernel there,
  at 1 to 2% of what a core can do (measured in step 2), and unfused: Go fuses a multiply-add on
  arm64 and not on amd64, so the CPU's bits differ by architecture. A kernel in AVX2 and FMA,
  beside phase 8's NEON, gives back both the speed and arm64's bits of the product (the user's
  decision, 2026-12-03). Since step 3 it does: a core of the machine's Xeon reaches 67 GFLOPS at
  1024³, 72% of its measured peak, with each strip of B copied once so that its rows run in order,
  and phase 7's run takes 26 minutes there, against about 3 hours on Go's kernel and the M3's 7.
- `internal/cuda`: the driver API (`nvcuda.dll`, which NVIDIA's driver installs) and NVRTC
  (`nvrtc64_*.dll`, from the CUDA Toolkit or NVIDIA's redistributable archive), through
  `syscall`, on windows/amd64 only, with a stub elsewhere. No cuBLAS, and no CUDA runtime API.
- `internal/gpu` split into the model and a device: Metal's, with its bits unchanged, and
  CUDA's. CUDA's kernels translate the four MSL files into CUDA C, and each is checked as in
  phase 10b: the CPU's bits where the operations are the same, a bound derived before its
  numbers elsewhere, the noise floor for a model, the gradient check for every backward kernel.
- `cmd/train -gpu` takes the device its platform has.

**Done when:**

- `go test -short ./...` passes on Windows without a GPU, and with an NVIDIA card;
- every kernel of `internal/gpu` and the GPT's gradient check pass on CUDA;
- phase 7's run with `-gpu` on Windows lies within the floor of the CPU's log, and GPT-2 gives
  the post's greedy text;
- every test on the Mac gives the same bits as before.

**Where it is tested.** The user's machine has no NVIDIA card.

- On the Mac: the code is written there, cross-compiled with `GOOS=windows`, and the stub is
  tested there.
- A rented Windows VM with a T4 (AWS's g4dn.xlarge or Azure's NC4as_T4_v3, about 0.5–0.6 USD an
  hour as of November 2026, plus Windows's licence), started for a session and stopped after it.
  New cloud accounts usually start with a GPU quota of 0, so the quota is raised first.
- Or another machine with an NVIDIA card under Windows, which the user may find instead: an RTX
  reached remotely, or a friend's machine (2026-12-03). The plan holds for any card of compute
  capability 7.5 or more.
- The user runs the commands on the Windows machine. Each run is one archive, one script and one
  log (D2 of `tasks/12b-cuda.md`).
- Later, if it pays: GitHub's Windows runner with a T4 (0.102 USD a minute, for organizations
  on the Team plan), to run the GPU's tests on each change; or a PC with an RTX card, which can
  also boot Linux. CI without a GPU, on Windows and Linux, is not wanted for now (the user's
  decision, 2026-12-03).

**Decisions:**

- **Kernels in CUDA C, compiled at run time by NVRTC** (the user's decision, 2026-11-28). They
  read beside the MSL ones, as Metal's compiler compiles those; the reader installs the CUDA
  Toolkit or NVRTC's archive. Hand-written PTX, which needs only the driver, was the other way.
- The T4 (Turing, sm_75) has no bf16 units, so bf16 products convert to float32 as they load, as
  on the M3. Tensor cores wait for Big Tolk.
- Linux is out of scope. Without cgo, a Linux process must first be set up the way cgo would set
  it up before it can call `libcuda.so` (the approach of purego's fakecgo). That is left to Big
  Tolk's decision.

> From phase 12: **the fine-tune needs no kernel of its own.** Its masked loss is the
> cross-entropy's kernel with a coefficient w_r/W a row in the place of 1/n, and a LoRA's six
> products go through the one general product, so phase 12's runs come to CUDA with phase 10b's
> kernels. At GPT-2's shape and 4,096 padded ids the device's buffers are 7.7 GB at t = 1,024
> (weights, gradients and the arena), within a T4's 16 GB; AdamW's moments stay on the CPU. The
> GPU's masked pass is checked as phase 10b's are: each window of a padded batch as alone, to the
> bit, and the gradient within 10·Δ (`TestModelPaddedAlone`, `TestModelPadded`).

Plan: `tasks/12b-cuda.md` (written 2026-12-03): step 1 splits `internal/gpu` on the Mac alone,
steps 2 and 3 bring Windows's CPU and the AVX2 kernel, steps 4 to 8 bring CUDA, and step 9 wraps
up.

> Measured in phase 12b (2026-12-28 to 30, on AWS's g4dn.xlarge: Windows Server 2025, two cores
> of a Xeon 8259CL, an NVIDIA T4):
> - **The CPU on Windows.** Go's kernel reaches 1–2% of a core there, and Go does not fuse
>   x·y + z on amd64, so its bits are not arm64's. Our AVX2 and FMA kernel gives arm64's bits of
>   the product, and 67 GFLOPS a core at 1024³, 72% of its measured peak.
> - **The card from Go without cgo.** `nvcuda.dll` and NVRTC are loaded by absolute paths, and
>   every call goes through `SyscallN`. The card's roofline: 7.90–7.96 TFLOPS at its 70 W cap,
>   228 GB/s with ECC on. Copies over its ×8 link run at 6.3–6.6 GB/s page-locked and 4.0–4.8
>   pageable. A launch costs 12.6–20.4 µs of the CPU, and under MCDM the card waits for each.
> - **The tiled product** reaches 4.2 TFLOPS at 2048³ under load, 53% of the peak, without tensor
>   cores. Every other kernel gives the CPU's bits or lies within its bound, subnormals kept.
> - **GPT-2 on the card:** the post's greedy text, and LAMBADA's 1,678 correct and 40.0554 with no
>   passage turned. Val runs at 3,242 ids a second, 1.38 times the M3, once one upload of the
>   weights serves a whole evaluation.
> - **A training step runs at 0.84–0.91 of the M3's GPU.** The pass is 1.2–1.5 times faster on
>   the card, copies included (11–19% of it). But AdamW on the VM's two cores takes 6.7–8.1 times
>   as long as on the M3's eight, 38–49% of a step. GPT-2's fine-tune step takes 2.27 s at 4,096
>   padded ids, 1,803 ids a second.
> - **Derivation 9's four rules pass.**
>   - Step 1 lies within 0.003 of 10·Δ.
>   - Phase 7's val is 3.4875 against the M3's 3.4771, 0.76σ of five seeds.
>   - The fine-tune's val is 2.1240, phase 12's to the four places, at D11's epoch, and its whole
>     log lies within 1.3·10⁻⁶ of the M3's. It took 49.6 min, at 0.77 of the M3's rate.
>   - Checkpoints resume across the machines to the four places, both ways.
> - **Every test on the Mac keeps its bits** (`TestSameBits`).

## Phase 12c: The optimizer along the symmetries *(research side phase)*

Added on 2026-12-03 at the user's request, from the side thread of `tasks/geometry.md`, which
reads a GPT through the user's own field: foliations, warped foliations and metric diffusion.
Research rather than a model: each step predicts a number before it measures it, and each waits
for the user's go-ahead. It comes after phase 12b and the book's drafts, and needs only phases
0–12's code, their checkpoints and GPT-2. It may run beside phases 13–17, none of which needs
it; phase 18 brings Muon to the same measurements.

**Concepts:** the symmetries of a GPT's parametrization foliate its parameters into leaves, each
of one function: a head's (W_V, W_O) ↦ (W_V·A, A⁻¹·W_O) under GL(d_h), its (W_Q, W_K) under
GL(d_h) or, with RoPE, a complex scale for each pair of channels, and LoRA's (B, A) under GL(r).
The loss cannot see a move along a leaf; the optimizer's later path and a quantized model's
error can. Weight decay pulls each point toward its leaf's balanced points, one orbit of the
symmetry's compact part (O(d_h), T^{d_h/2}, O(r)), and sets the rate at which a scale-invariant
matrix turns, as the warping factor of a warped foliation. SGD's step is orthogonal to these
compact leaves, and an optimizer that commutes with their rotations (Muon) keeps their Haar
measure. AdamW's rates per coordinate commute only with signed permutations, so its update has
a part along the leaves: a drift whose invariant measure is not Haar, a privileged basis.

1. **Weight decay as warping, on what we have.**
   - Gradient flow keeps each head's balance W_VᵀW_V + b_Vᵀb_V − W_O·W_Oᵀ (and LoRA's
     BᵀB − AAᵀ). Phase 12's fine-tunes ran at λ = 0, so there it should not move from its start,
     GPT-2's weights or LoRA's init rebuilt from the run's seed. Decoupled decay, which skips
     the bias, shrinks it by about (1 − η_tλ)² a step: phase 8's runs at λ = 0.1, predicted from
     the init and the schedule. Each is read from the checkpoints; what is left is AdamW's part
     and the finite step's.
   - The angle by which a step turns each matrix, against √(2ηλ·(1−β₁)/(1+β₁)) (Kosson et al.
     2024), on a run of S that logs it: which of a pre-norm GPT's matrices are scale-invariant
     enough for it to hold.
2. **The part of an update along a leaf.** A head's update split into its part along the
   O(d_h)-orbit of (W_V, W_O) and, with RoPE, along the T^{d_h/2}-orbit of (W_Q, W_K): in
   closed form at every point, by one eigendecomposition of S + R (a diagonal system for the
   torus).
   Tested where the answer is known: none of SGD's update, to rounding, and all of a pure
   rotation. Then its share of AdamW's update along a run of S.
3. **A toy where a leaf is a circle.** A factorization V·O ≈ M with d_h = 2, trained by AdamW
   on noisy samples: each compact leaf is a circle, and AdamW's motion on it a drift with
   noise, whose stationary density has a closed form on a circle. The density predicted from
   the measured drift and noise, against the histogram of the angle over many seeds. The
   mathematics here is worked out with the user.
4. **Is a head's basis privileged?** A head's basis means nothing to its function. If the
   optimizer commutes with the head's rotations, so does the law of its weights, and the
   spread of diag(W_VᵀW_V) over the head's coordinates then has a mean that the matrix's
   eigenvalues give in closed form. The ratio of the spread to that mean over every head of a
   model: about 1 at the init and under SGD (tested), measured for AdamW on phase 8's and 12's
   checkpoints and on GPT-2; with RoPE, the same for each pair of channels on phase 11's M.
5. **Horizontal AdamW.** AdamW with step 2's part removed at every step, derived and tested as
   every optimizer has been. S at 5 seeds against AdamW by D9's rule of `tasks/11-modern.md`:
   val, step 4's ratio, and the error of W_V and W_O rounded to int8 and int4 with a scale per
   channel. Either outcome teaches: if it loses, AdamW's drift along the leaves was doing
   useful work, as SOAP's rotation into a basis of the curvature suggests.
6. *Optional:* **which tokens can win.** After ln_f the last hidden state lies on an ellipsoid
   (the norm's sphere, scaled by γ and moved by β), and token i wins on a cell of an
   arrangement of round spheres on it, which the de Sitter model of the sphere's conformal
   geometry describes (Czarnecki–Walczak 2013). A row grown at the mean of C, as phase 12 grew
   the chat tokens, can never win: its logit is the mean of the others. Whether a token can
   win is settled from both sides, "never" by a convex relaxation to the ball and "can" by a
   point found on the sphere: the chat tokens before and after phase 12's fine-tune, then
   GPT-2's 50,257 (Grivas et al. 2022 found such tokens rare).
7. *Optional:* **seeds modulo symmetry.** Two seeds of S compared on the leaf space, heads
   aligned by O(d_h) and units by a linear assignment, with the loss along the straight path
   between them before and after (Entezari et al. 2021; Git Re-Basin). LoRA's leaf space under
   O(r) carries the Bures–Wasserstein distance, by which phase 12's three seeds of LoRA
   compare. It needs our own SVD (Jacobi's) and Hungarian algorithm.

**Done when:** steps 1–5 each report a number predicted before it was measured, beside a test
where the answer is known; horizontal AdamW is weighed against AdamW by D9's rule;
`tasks/12c-symmetry.md` says what held and what did not.

Steps 6 and 7 are taken, reduced and at the end (the plan's D10, since the literature checked on
2026-12-04 already covers most of step 7).

Plan: `tasks/12c-symmetry.md` (written and reviewed 2026-12-04, while phase 12b waits for AWS's
GPU quota). It needs only the Mac. Its decisions D1 to D11 were accepted as recommended on
2026-12-04, D1 listing what planning corrected in `tasks/geometry.md` (4.3, 4.6 and 4.8).

> Measured in phase 12c (2026-12-04 to 05, before phase 12b, which waits for AWS; about 3 hours
> of experiments on the Mac):
> - **Weight decay sets the size of a head's balance; AdamW sets its shape.** Decay alone predicts
>   ‖D_T‖ of S's values within 5–8%. What is left is AdamW's, 18 to 20 times the finite step's
>   part. At λ = 0 the fine-tune moved GPT-2's balances by 3·10⁻³ of their norm; gradient flow
>   would have kept them.
> - **Kosson's angle needs momentum's factor**, √(2ηλ)·√((1−β₁)/(1+β₁)), 0.229 of √(2ηλ). With it
>   S27's deeper blocks follow the path within 10%, though no matrix of a pre-norm GPT is
>   scale-invariant.
> - **AdamW puts less of its step on the leaves than a random direction**, 6 to 37% of the
>   isotropic share at the end of the full runs, all of it the preconditioner's.
> - **The toy's circle.** SGD leaves the angle uniform; AdamW pins it where the hidden
>   coordinates have equal norm at η = 0.03, and at η = 0.1 its noise turns it one way. Drift and
>   noise from 20 runs predict the law of 1,000 seeds; the turn was derived with the user, to
>   order η².
> - **Our heads' basis is democratic, GPT-2's privileged, and Adam's coordinates decide.** In 63
>   of 64 cells of our models a head's hidden coordinates are nearer equal in norm than any
>   rotation-invariant law allows; GPT-2's heads are privileged, ρ̄ = 1.9 to 3.8. Adam run in a
>   random basis per head carries the equal norms into that basis.
> - **Horizontal AdamW changes nothing measurable at S27:** val within 0.0025 nats over 5 paired
>   seeds, the same ratio and kurtosis, 4 to 6% more a step. The drift along the leaves is real,
>   and neither the loss nor the basis depends on it.
> - **Rounding is predictable:** the crest factors give int8's and int4's error of every matrix
>   within half a percent, and int4 attention costs about 0.03 nats at S27.
> - **Which tokens can win:** a row grown at the mean provably never wins; after the fine-tune
>   `<|end|>` wins, `<|user|>` provably never does, and `<|assistant|>` is left within an
>   interval of −0.11 to +0.016 nats.
> - **Seeds modulo symmetry:** the symmetries alone build a barrier of 5.1 nats, which alignment
>   removes. Between phase 8's three seeds it removes a fifth (3.9–4.0 to 3.1 nats): only C's
>   main direction matches, the heads and units no better than noise.
> - **Predictions first.** Sizes from closed forms held; signs and mechanisms guessed by analogy
>   failed, the plan's privileged basis among them. `tasks/geometry.md` is corrected where the
>   phase proved it wrong.

## Phase 13: Conversation

**Concepts:** a conversation as one text in phase 12's chat template; turns, and the end of a
turn as the stop of a draw; the KV cache kept across turns, so that a turn prefills only its own
ids; a history that outgrows the window, its oldest turns dropped whole; a reply streamed id by
id and stopped from the page; what a model of 124M parameters can and cannot answer, said on the
page.

- A conversation: its turns as the ids that the model read and wrote, in phase 12's template, and
  a reply drawn until one of the template's tokens, a stop, or the window's end. The oldest
  exchanges go whole to leave it 3T/8 of the window, and the last one stays while it leaves T/4.
- A cache that outlives a reply (`gpt.Cache`): each prompt runs only the ids after what it shares
  with the last one. It keeps the transposed head too, whose 102 ms are most of the wait for a
  short prompt's first id.
- How much history to keep: measured on OASST's val by a rule written first, since training had
  hardly a conversation of more than two exchanges.
- The studio's third tab, Chat, a conversation with the checkpoint of a chat model, each reply
  streamed over server-sent events as it is drawn, with a stop; and the same in the terminal,
  `cmd/sample -talk`.
- With learned positions no key of the cache survives a slide of the window (phase 9), so past
  the window the remaining history is prefilled again. RoPE (phase 11) is what would let it
  roll. Past the first layer a rolling cache is then a band of attention, not the window
  computed again, and phase 11's optional step 12 measures what that costs (derivation 9 of
  `tasks/11-modern.md`).

> From phase 11:
> - **A cache that rolls, with RoPE** (`gpt.Model.Roll`, step 12 of `tasks/11-modern.md`). Past T
>   it drops the oldest position of every layer, where `Generate` shifts by T/2 and prefills. Past
>   the first layer this is a band of attention of width T, not the window. On the wider M with
>   RoPE it reads val as well as the window (+0.0003 nats), and beats the shift by 0.002, and by
>   0.017 in stories begun more than T ids before. Every id costs a cached step, 0.54 ms at M,
>   with no pause for a prefill. GPT-2's learned table cannot roll, so a conversation with GPT-2
>   shifts, as phase 9 does.
> - **No sink to keep.** M with RoPE gives the first position of a window under a tenth of a
>   uniform share of its attention, so dropping it costs nothing. M learned on stories shorter
>   than its window; a model of longer texts may differ, and nothing here measures that.
> - **Fewer heads of keys and values** shrink the cache: at GPT-2's shape from 75.5 MB at G = 12
>   to 6.3 MB at G = 1, and a cached step at 1024 ids by 17%. At S one head cost 0.043 nats.
>   GPT-2 has twelve, and its cache fits in memory either way.
> - **The studio samples by `Generate`,** phase 9's shift past T. Whether a conversation with a
>   model with RoPE rolls is this phase's choice.

> From phase 12:
> - **The model and its template.** `checkpoints/phase12/final.ckpt` is GPT-2 grown by `<|user|>`,
>   `<|assistant|>` and `<|end|>` (ids 50,257 to 50,259), fine-tuned with the loss on the replies.
>   A conversation is `<|endoftext|>`, then each turn as its role's token, its text and `<|end|>`
>   (`chat.Template.Encode`); a reply is drawn after `<|assistant|>` until `<|end|>` (`chat.Draw`,
>   `cmd/sample -chat`). Training cut each conversation to its whole exchanges in T + 1 ids, so
>   the model has always read a conversation from its start, never from a turn cut in two.
> - **Its sampler is τ = 1 at top-p 0.95,** chosen by step 10's sweep on val. Phase 9's τ = 0.7
>   loops: a reply has no cut but the window, so a loop costs the rest of it. At the pick 91.6%
>   of replies stop, at a median of 171 ids, near OASST's 154. Of those that ran to the window a
>   third loop word for word, and the rest ramble, count up or write code; a prompt with nothing
>   to answer ("hello") ran to the window most often. A cap on a reply and a stop from the page
>   are this phase's.
> - **It is fluent, not right.** 34 of 52 replies pass the rubric, and 2 have their facts right:
>   the capital of France "has no definitive answer". Asked "Hi! Who are you?", it once said "I'm
>   Jean Paul." The page says what a model of 124M parameters is, and its identity is asked at
>   several seeds.
> - **The studio already loads it** (step 11 of `tasks/12-finetune.md`): a fine-tune's checkpoint
>   samples a continuation of its template, and `/api/sample` answers pieces, each special token
>   on its own and framed, so that a text holding a token's name stays text
>   (`tokenizer.BPE.IsSpecial`). It is loaded, sampled and scored, never resumed or trained there.
>   A LoRA's checkpoint is merged before `cmd/sample` draws (`gpt.Model.Merge`).
> - **GPT-2's learned table cannot roll,** so past the window a conversation with it shifts and
>   prefills, as phase 9's samples do. OASST's conversations were cut to whole exchanges for
>   training, and the oldest turns going whole is the same rule.

**Done when:** a conversation of several turns with phase 12's model runs in the studio, each
reply streamed as it is drawn; a reply drawn with the cache kept across turns is, at the same
seed, the reply drawn from the whole conversation recomputed, to the bit; past the window the
oldest turns go whole; the time to the first id and the ids a second are measured at GPT-2's
shape (phase 10: about 20 ms an id on the CPU).

Plan: `tasks/13-conversation.md` (written and twice reviewed 2027-01-01, on a prototype's
measurements). On the final model a kept cache gives the first id in 29 to 51 ms, where the whole
conversation computed again takes 140 to 550, and the same ids. A turn that drops an exchange, about
half of the later ones in a long conversation, runs its prompt again, in up to half a second. A
reply is kept as the ids drawn, since 93 of phase 12's 500 encode again to another number of them.

## Phase 14: A conversation on the desktop

**Concepts:** a macOS program without Xcode and without cgo; `NSApplication` and its event
loop on the main thread, driven from Go; an item in the menu bar (`NSStatusItem`) and a floating
panel (`NSPanel`); WebKit's `WKWebView`, showing the page of our own server on the loopback;
target and action pointed at selectors Cocoa already has, since our calls go from Go to C only
and a callback from C to Go would need cgo's machinery; a program that lives in the menu bar
(`LSUIElement`).

- The Objective-C half of `internal/metal` moves into a package of its own, imported by
  `metal` and by the desktop's.
- A program that serves phase 13's conversation on 127.0.0.1 and shows it in the panel. Every
  exchange with the page goes over HTTP, so nothing calls back into Go.
- WebKit is allowed as a system framework, as Metal is (the user's decision, 2026-11-16). The
  page follows the studio's rules: written by hand, embedded, no library, nothing from the
  network.

**Done when:** a click on the menu bar's item opens the panel, and a conversation runs in it as
in the studio's tab; the program builds with `CGO_ENABLED=0` and `go build` alone; quitting it
stops the server; the panel's page passes the studio's tests of its help and its contrast.

## Phase 15: Releasing a model with its app

**Concepts:** what a released model is: its weights without the optimizer's state, its
tokenizer and configuration, and a model card (the data, val and test in bits per byte, the
SHA-256 of every file, the licenses of the weights and of the data); safetensors written as
well as read; an `.app` as a directory (`Info.plist`, `MacOS/`, `Resources/`); code signing,
ad hoc on one's own Mac, Developer ID and Apple's notarization for anyone else; a disk image;
the app and its models released apart, so that a new model needs no new app.

- A writer of safetensors beside phase 10's reader (`safetest.Encode` writes them in tests
  today), and a program that exports a checkpoint to a released model and its card.
- A program that builds the `.app` from phase 14's program and a model.
- Open: who a release is for. Only the user's Mac needs an ad-hoc signature; anyone else needs
  a Developer ID and notarization. Decided when the phase is planned.

> From phase 11: **weights in bf16 would halve a release.** M's weights rounded to bf16 move its
> val by 0.00004 nats, and GPT-2's score Shakespeare 0.017 lower (step 9 of
> `tasks/11-modern.md`). Our safetensors reader parses a BF16 tensor's header but reads F32
> alone, so a release in bf16 needs BF16 in the reader and in the writer, widened by
> `tensor.BF16.Float32`.

> From phase 12:
> - **The model to release** is `final.ckpt`'s weights alone: 124,442,112 float32s, 498 MB, where
>   the checkpoint's 1.49 GB holds AdamW's two moments too. Its tokenizer is GPT-2's with the chat
>   tokens (`tokenizer.GPT2Chat`), its sampler τ = 1 at top-p 0.95.
> - **Its card's numbers** are measured: val's and test's replies at 0.6740 and 0.6880 bits a
>   byte, against GPT-2's 0.7599 and 0.7764 in a plain template; 91.6% of replies stop; 34 of 52
>   pass the rubric, 2 with their facts right; and what it forgot: Shakespeare and TinyStories
>   lower by 9.35% and 3.56%, the Polish corpora 2% higher, LAMBADA 1,634 correct against
>   GPT-2's 1,678. Its licenses are GPT-2's weights' (OpenAI's modified MIT) and OASST1's
>   (Apache 2.0).

**Done when:** the `.app` built from a clean checkout starts on the user's Mac and converses
with its model; the released weights load to the bits of the checkpoint's; the card's numbers
are computed again from the released files.

Phases 16 to 20 come after phase 15 (the user's decision, 2026-11-23): Little Tolk 1.0, a
bilingual model of our own, Polish and English, trained from scratch on the M3's GPU and released
into phase 15's app. Its budget is in "Compute budget" above. Phase 12 fixes the chat tokens that
phase 16's tokenizer reserves, and phase 15 already releases a model apart from its app, so
Little Tolk needs no new app. An app of its own comes after it: phase 21's editor of LaTeX
papers (the user's decision, 2026-11-27), which is why phases 16 to 19 teach it LaTeX and the
middle of a text.

## Phase 15b: Llama's layout, from SmolLM2's weights *(optional side phase)*

**Concepts:** phase 10's verification again, now for phase 11's options: a model in Llama's
layout (RMSNorm, SwiGLU, RoPE, G heads of keys and values, no biases) loaded into `gpt.Model`, so
that someone else's trained weights check our forward pass with every option at once; the
pairing of RoPE's dimensions (Hugging Face rotates halves, where adjacent pairs are the other
convention), which a permutation of the rows of the query and key matrices maps between; a
tokenizer read from `tokenizer.json`; what two trillion tokens of training buy a model of 135M
parameters, as a reference point for Little Tolk.

- SmolLM2-135M (Hugging Face, Apache 2.0): 30 layers, d = 576, 9 heads of queries and 3 of keys
  and values, V = 49,152, which fits a `uint16`. Its files are fetched at a pinned revision and
  SHA-256, as GPT-2's are.
- Its `config.json` is checked against our forward pass option by option (the base of RoPE, the
  norm's ε, the tied embedding), and every mismatch is refused, as `gpt2.ReadConfig` does.
- If its weights are stored in bf16 (checked when planned), the reader learns BF16 here rather
  than in phase 15.
- Open: whether to load it at all. These are someone else's weights, so the user decides.

**Done when:** every tensor loads by its name with its shape checked; the greedy text of a fixed
prompt is fluent English; a published score is reproduced under its protocol (chosen when
planned); its bits per byte on our four corpora stand beside GPT-2's.

## Phase 16: Little Tolk's data

**Concepts:** a corpus for a model of 50–100M parameters, about 1–1.5 billion tokens; web text
filtered for its educational value (FineWeb-Edu) and its Polish counterpart (FineWeb-2); exact
and near duplicates, MinHash with bands (LSH), and what the variance of its estimate of Jaccard's
similarity says about the number of hashes; a split for each source made before anything trains,
and checked against the evaluation sets for contamination; one byte-level BPE for Polish, English,
code and LaTeX; special tokens reserved before the tokenizer trains, among them the three of
fill-in-the-middle (FIM), by which a model learns a text's middle from both of its sides, as an
editor needs where the cursor stands inside a text (phase 21); an evaluation suite fixed before
the first run.

- Sources, each registered in `internal/fetch` with a pinned SHA-256:
  - FineWeb-Edu (English) and FineWeb-2's Polish (`pol_Latn`), both ODC-By, as a sample of their
    Parquet files, a few tens of GB in all against 184 GB free. Our Parquet reader knows Snappy
    alone; if the files are compressed otherwise, a decoder of our own comes first.
  - Wolne Lektury, as since phase 6.
  - Code: Go's own source, from the release's archive (BSD-3-Clause, read by `archive/tar` and
    `compress/gzip`). Go 1.27's tree holds 92.5 MB in 8,088 files of Go, about 25–30M tokens, all
    formatted by gofmt. Larger sets, such as The Stack v2, sit behind terms that the user would
    accept.
  - LaTeX, for phase 21's editor: the source of papers on arXiv whose license, in arXiv's
    metadata, is CC BY, CC BY-SA or CC0 (arXiv's default license grants no reuse). A paper's
    source is a gzipped tar or a single gzipped file: its `.tex` files are kept, its figures
    dropped. Whether they come from arXiv's bulk data (on S3, paid by the requester) or one by
    one at its rate limit, and how many, is decided when planned. Papers in Polish are few.
- Cleaning: filters of length and of the share of letters, exact duplicates by a hash, near
  duplicates by MinHash; what each step removes, reported for each source.
- A tokenizer of 32,768 ids trained on a sample of the mix, with `<|endoftext|>`, phase 12's chat
  tokens, a tag for each domain (`<|code|>` and `<|latex|>` among them) and FIM's three
  (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`) reserved. Its pre-tokenization lets
  runs of spaces and tabs merge, for code, and keeps a backslash with the letters after it, so
  that `\begin` or `\frac` can become one token (GPT-2's splits the backslash off). Its bytes per
  token on each source's val, against GPT-2's.
- The suite: bits per byte on each source's val; LAMBADA; HellaSwag in English, and a Polish set
  chosen when planned; for code, the share of sampled files that `go/parser` parses and
  `go/types` checks, with nothing run; for LaTeX, the share of sampled fragments whose
  environments and braces balance, by a check of our own; for FIM, the bits per byte of held-out
  middles of prose, code and LaTeX given both of their sides. GPT-2 and phase 8's M are its first
  rows, FIM's aside, since they know none of its tokens.

> From phase 12: **a row that training never targets drifts down.** In 930 steps of the fine-tune
> every id that train never targets lost 0.65 to 1.27 nats on each corpus, `<|endoftext|>` among
> them, which train reads only as a conversation's first id (+1.82 nats on TinyStories). Phase
> 16's reserved chat tokens are never a target before phase 20, so the big run may push their
> rows far down. Phase 19 measures where they end, and phase 20 can set them to the mean of the
> table first, as phase 12's `Grow` does, at the cost derivation 2 of `tasks/12-finetune.md`
> bounds.

**Done when:** every source is fetched against its SHA-256 and cleaned, with what each filter
removed; the splits are written, and train shares no long n-gram with val, test or the suite
beyond a share written first; the tokenizer and the token files are written; the suite runs on
GPT-2 and M.

## Phase 17: A long run's efficiency

**Concepts:** what changes when a run lasts a week rather than half an hour; attention fused into
one kernel, its softmax computed online over tiles, so that the T × T probabilities are never
stored and the backward pass computes them again; AdamW on the GPU; a run stopped and resumed to
the bit, saved every half hour by a rename; a batch drawn from several token files by their
weights; a rate held for hours, with the laptop's heat and fan among its causes.

> From phase 10b: **AdamW on the GPU and a fused attention were measured and left,** since at M
> they would have saved little. At 50–100M parameters and T = 1024 both come back: AdamW on the
> CPU, at 1.75 ns a parameter, takes about 0.15 s a step at 85M, and attention's probabilities at
> GPT-2's shape are 604 MB a window.

> From phase 12b: **on a card whose host is weak, the CPU's part bounds the step.** On the T4's
> machine AdamW and the clipped norm take 38–49% of a step, against 11–14% on the M3. The weights
> going up and the gradients coming down take 11–19% of a pass at 6 GB/s, and k times that with k
> micro-batches. AdamW on the GPU removes both: the weights, the gradients and the moments stay
> on the card, and only the losses cross. A pass of S has 146 launches. At 12.6–20.4 µs of the
> CPU a launch, that is 1.8–3.0 ms of its 16.8 ms, and the small kernels take 10–21 µs each,
> about a launch's time. That is the case for CUDA graphs, though phase 12b did not measure what
> they would save.

- The target shape is phase 18's: d of about 512–768, T = 1024, V = 32,768. Today a step runs
  about 1 TFLOPS at M, and its large products alone 2.2–2.5.
- Fused attention, forward and backward, each within a bound derived before its numbers, with
  the gradient check on the GPU.

**Done when:** a step at the target shape is measured before and after, with a goal of 1.5–2
TFLOPS; fused attention passes its bound and its gradient check; a run stopped and resumed has the
bits of one that was not; a run of a night keeps its rate, or what it loses is measured.

## Phase 18: The recipe and its ladder

**Concepts:** fixing a big run's recipe on small runs; a family of models on the new data, where
at V = 32,768 the embedding is a large share of a small model (16.8M parameters at d = 512); the
rate as a function of the size, or μP, which lets a small model's rate carry over to a large one;
a schedule of warmup, a constant rate and a decay (WSD), whose decay can start from any
checkpoint; optionally Muon, an update orthogonalized by a few Newton–Schulz iterations; the mix
of Polish, English, code and LaTeX as a setting, and the share of documents trained in FIM's
order; phase 11's law fitted again, to predict the big run
before it starts.

- A ladder of 5–40M parameters. Each change is compared over seeds by D9's rule of
  `tasks/11-modern.md`, written before its runs.
- Phase 11's options weighed again on the new data: RoPE helped there, RMSNorm and SwiGLU were
  within the noise, and one head of keys and values hurt.
- The layout's small changes of 2024–2026, each a candidate weighed by D9's rule: QK-norm (an
  RMSNorm on the queries and keys before their product, as in OLMo 2, Gemma 3 and Qwen 3), which
  lets a larger rate train stably; no biases; untied embeddings of the input and the output; a
  z-loss on the logits; WSD against the cosine; Muon on the matrices with AdamW on the rest.
  Phase 12c's horizontal AdamW is a candidate too (at S27 it matched AdamW's val within 0.0025
  nats, at 4 to 6% more a step), and Muon's part along the leaves is measured as AdamW's was
  there, by its `Watch`.
- The mix: the shares of Polish, English, code and LaTeX, judged by the whole suite, each
  language's bits per byte among them, not by one loss.
- FIM: the share of documents trained in its order (Bavarian et al. train at half of them), and
  their finding that it costs nothing to the loss read left to right, checked at our sizes by
  D9's rule.
- The budget: N and D for about a week of GPU at phase 17's rate, by the law fitted here.

> From phase 11: **the law was fitted on TinyStories, and its exponents are weakly determined.**
> The best size grew as C^0.63, on 29, 21 and 16 tokens a parameter at the three budgets, and a
> law of scale needs one domain (phase 10). Phase 18 fits again on its own mix and says how far
> its extrapolation goes.

**Done when:** the recipe is written (layout, size, tokens, mix, rate, schedule, optimizer), and
the predicted val loss of phase 19's run, with its interval, is written before that run starts.

## Phase 19: The big run, Little Tolk-base

**Concepts:** a run of days on one laptop; nights of GPU joined by resumption; watching a long
run: spikes of the loss, the gradient's norm, samples at checkpoints; WSD's decay at the end; a
prediction checked; the test split read once.

- About 50–100M parameters on about 1–1.5 billion tokens, by phase 18's recipe: about a week of
  GPU at 1 TFLOPS, half of it at 2.
- FIM's order on phase 18's share of the documents, from the first step: learning the middle
  afterwards, by a fine-tune, costs far more than learning it in pretraining (Bavarian et al.
  2022).
- GPT-2 on the same suite, beside it.

**Done when:** the run's val stands against phase 18's prediction; the suite's numbers stand
beside GPT-2's, for each source and language; the test split is read once; Little
Tolk-base is released by phase 15's exporter with its card.

## Phase 20: Little Tolk-chat

**Concepts:** phase 12's fine-tune on a base of our own: chat tokens that the tokenizer reserved,
so no new row of the embedding; instructions and replies in Polish and English, their licenses
checked; optionally DPO, learning from pairs of a better and a worse reply against a frozen
reference model, its loss and gradient derived; judging a model of conversation, where a loss
says little; translation between Polish and English as one more kind of instruction, since a
bilingual model needs no new architecture for it (the transformer of phase 7 was made for
translation); chrF, the F-score of character n-grams between a translation and a reference,
written by us.

- SFT by phase 12's pipeline: the prompt's loss masked, the chat template, the settings compared
  over seeds.
- Translation: pairs of Polish and English sentences among the instructions, in both directions,
  from parallel corpora such as OPUS's, their licenses checked; a held-out set of pairs scored by
  chrF. At 50–100M parameters simple sentences are the aim. Phase 21's editor asks for the terms
  and short sentences of papers; whether parallel pairs of that kind exist under a fit license is
  checked when planned.
- DPO is decided after SFT's replies are read.
- The model goes into phase 15's app as a new release, with no new app.

> From phase 12:
> - **The recipe that carries over:** the loss on the replies alone, since the whole conversation
>   hurt by 0.0013 nats; whole conversations in batches sorted by length within a budget of
>   padded ids, 0.5% of them pads; the best of three epochs, since 3,253 conversations overfit
>   by the third at any rate above 10⁻⁵; settings compared over three seeds of the order, paired,
>   whose noise is σ = 0.0011 nats. GPT-2's rate was 3·10⁻⁵. A base of another size measures its
>   own, as phase 11 found the rate depends on the size.
> - **A fine-tune forgets what it never reads.** English conversations made GPT-2's English better
>   (Shakespeare −9.35%) and its Polish 2% worse, all of it at the ids that train never targets,
>   the bytes of ą, ę, ś and ż. Conversations in both languages keep both read.
> - **The stop is learned; the bar is hard.** From 0 of 100 replies that stopped before the
>   fine-tune to 91.6% after, below D12's 95%: a reply runs as long as OASST's people write them,
>   and a few never end. Phase 9's sharper sampler loops.
> - **SFT teaches the form, not knowledge.** 34 of 52 replies pass the rubric and 2 are right: a
>   fluent, wrong reply passes a rubric that does not grade the facts, so phase 20's grades them.
> - **LoRA** got 97% of the full fine-tune's fall of val with 0.36% of the numbers, 0.0113 nats
>   worse; a model of 50–100M fine-tunes in full on this machine.

**Done when:** Little Tolk-chat converses in the app in Polish and in English, and
translates between them; held-out conversations are graded by a rubric written first, beside
phase 12's fine-tuned GPT-2; its chrF on the held-out pairs is reported in both directions; it
is released with its card.

## Phase 20b: Music *(side phase)*

**Concepts:** a transformer models any sequence of ids, so music needs a tokenizer, not a new
model; a score as text against a performance as events; MuseScore's files (`.mscz`, a zip of the
XML `.mscx`) against MIDI's (binary, read as events: a note's pitch, its duration, a shift in
time, optionally its velocity); a vocabulary of events designed by hand, and optionally BPE over
it; judging music: whether a sample parses, its bits per event against a simple baseline, and
listening.

- A small model of its own, of phase 8's sizes, about a night of GPU, not a share of Little
  Tolk's mix: a model of 50–100M parameters holds only so much, and a law of scale needs
  one domain.
- `archive/zip` and `encoding/xml` read MuseScore's files; a MIDI file is read and written in
  plain Go, so that a sample can be heard.
- The data: candidates such as PDMX (public-domain scores from MuseScore) or Lakh MIDI, their
  licenses checked when planned.
- Open: the format, MuseScore's or MIDI's (the user's word, 2026-11-23: later).

**Done when:** the model's samples parse and play from a MIDI file written in Go; its bits per
event on held-out scores stand beside a bigram's.

## Phase 20c: Past Llama's layout *(optional side phase)*

**Concepts:** what separates the models of 2024–2026 from Llama's layout of phase 11, each
derived on paper, written with its backward pass and gradient check, and weighed against Little
Tolk's recipe over seeds at a fixed budget of FLOPs, not by adding layers:

- **Mixture of experts:** a router's top-k of several MLPs, a shared expert, and the load
  balanced without an auxiliary loss, by a bias in the router (DeepSeek-V3). At this machine's
  scale, about 8 experts of a few million parameters each.
- **Multi-head latent attention (MLA):** keys and values compressed into a latent of low rank,
  a stronger form of phase 11's G heads of keys and values, its cache measured beside theirs.
- **Multi-token prediction:** extra heads that predict the ids after the next (DeepSeek-V3), a
  denser signal in training and a draft for speculative decoding.
- **A longer context:** sliding-window attention interleaved with global layers (Gemma 3), which
  shrinks the cache, and RoPE stretched after training (NTK, YaRN), against phase 11's rolling
  cache (`TestRolling`).
- **Speculative decoding:** a small model drafts, the large one checks several ids in one pass,
  and the sampled distribution stays exactly the large model's.
- **Reinforcement learning with a verifiable reward:** GRPO after phase 20's SFT and DPO, on
  tasks a program can grade (arithmetic, code checked by tests).

- Each item is its own step, chosen and ordered when the phase is planned; none is needed by
  phases 13–21. The proposed order: MoE first, the largest change of the layout in these years.
- Sources: the papers of DeepSeek-V2 and V3, Gemma 3, OLMo 2, YaRN, Leviathan et al. 2023
  (speculative decoding), DeepSeekMath (GRPO); pinned in References when planned.

**Done when:** each change taken has its derivation, its gradient check on the CPU and the GPU,
and a comparison over seeds against Little Tolk's recipe at the same FLOPs, written before its
runs.

## Phase 21: The LaTeX editor

**Concepts:** an editor of scientific papers in LaTeX whose source is the truth, with a view that
renders a known subset of it (sections, emphasis, mathematics, figures) and leaves the rest raw,
as Overleaf's visual editor does; a whole WYSIWYG of LaTeX cannot exist, since LaTeX is a
language of macros, not a format of documents (LyX gets one by a document model of its own, with
LaTeX only for export); a TeX engine run as an external program; a completion shown in grey after
the cursor and taken by Tab, drawn from the text on both sides of the cursor (FIM, phase 16),
within a delay that a typist does not notice; a model's work cut to what 50–100M parameters do
well; a browser as the app's one window to the network, and what its pages must not reach.

- A program on phase 14's stack: the Objective-C bridge without cgo, `WKWebView`, a server on the
  loopback, and phase 15's `.app`. Phase 14's calls go from Go to C only, so the editor's core
  (the cursor, the selection, undo, Polish input) lives in the page's JavaScript.
- The editor: the source with Tolk's completion in grey, and the view of the subset beside
  it. LaTeX's own structure is a parser's work in Go, not the model's: environments closed,
  `\ref` from the document's labels, `\cite` from its `.bib`.
- The PDF: a minimal TeX Live (the user's choice, 2026-11-27), such as BasicTeX, MacTeX's small
  distribution, with `tlmgr` adding the packages a paper needs. It runs as a program, outside
  `go.mod`, as Node does for the page's tests. WebKit shows the PDF, since it renders PDFs
  itself, and TeX's errors point back to lines of the source.
- Tolk: Little Tolk served from the same process, for completion, LaTeX's fragments and
  the translation of terms and short sentences between Polish and English. Rewriting a paragraph,
  summarizing a paper or citing are beyond 50–100M parameters and are not offered: a small model
  invents references. A larger model (Big Tolk) would come as a new release with no new app
  (phase 15).
- The browser: a simple web browser in a second `WKWebView`, for arXiv (its search, a paper's PDF
  and source) and other sources. It is the app's one window to the network; the editor's page
  loads nothing from it. The server on the loopback answers the app's own page alone, by a secret
  of each launch, since any page that the browser opens could otherwise reach 127.0.0.1.
- Open: whether the editor's page keeps the studio's rules (written by hand, no library,
  JavaScript as glue only), since an editor's core is more than glue. Decided when planned.

**Done when:** a paper written in the editor compiles by TeX Live into a PDF shown beside it, and
TeX's errors lead to their lines; Tolk's completion appears after a pause in typing, its
delay at Little Tolk's shape measured against a budget written first; a paper found on
arXiv in the browser opens; the server refuses a request from a page in the browser.

---

## Decisions

**Made**

- **Collaboration mode:** Claude implements and explains; the user reviews and asks questions.
- **Language:** roadmap, task files, CLAUDE.md and code comments in English; conversation in Polish.
- **Gradients from phase 4 on:** a hand-written backward per layer (as in llm.c), not a tensor
  autograd with a tape. It is faster and forces us to understand every gradient; the autograd
  mechanism itself is covered in phase 2.
- **No external oracle:** we do not compare numbers against PyTorch. Correctness comes from
  gradcheck and from the GPT-2 weights in phase 10.
- **Data:** English and Polish. EN: Tiny Shakespeare → TinyStories. PL: Wolne Lektury, with
  the large corpus chosen in phase 8.
- **Go:** module path `tolk` (it was `llm` until 2026-12-01), Go 1.27.3 pinned in `go.mod`.
- **Layout:** `cmd/` + `internal/`, no `src/` (see `tasks/00-foundation.md`).
- **Data location:** `data/` (not in git), every file verified against a pinned SHA-256.
- **Tensor:** strided views (transpose, reshape and broadcasting without copying); compute
  kernels such as matmul take contiguous slices. float32 only for now (see `tasks/01-tensors.md`).
- **Micrograd:** float64; each node stores its local derivatives and one generic loop
  applies the chain rule; leaf gradients accumulate until zeroed explicitly
  (see `tasks/02-micrograd.md`).
- **Bigram (phase 3):** a token is a Unicode code point, ids in code-point order, no special
  tokens; the cleaning of each corpus lives in `internal/dataset`; a contiguous 90/10 split
  until phase 4; a model is a V×V row-stochastic matrix that `NLL` and `Sample` share;
  softmax and cross-entropy are one fused function; the neural model trains on distinct
  pairs weighted by their counts; helpers shared by the tests of several packages live in
  `internal/testutil` (see `tasks/03-bigram.md`).
- **MLP (phase 4):** train, val and test are the target positions of chunks of 1,000
  characters, 80/10/10 at random, and the test split is read once, at the end; a layer is a
  struct with `Forward` and a hand-derived `Backward`, its gradients accumulate until
  `ZeroGrad`, and there is no `Layer` interface yet; the backward products go through
  `tensor.MatMul` on transposed views (dedicated A·Bᵀ and Aᵀ·B kernels were not needed:
  the copies are 6.5% of a step); float32 is the only type, which settles phase 1's
  generic tensor; a float32 forward pass is gradient-checked at h = 1 when it is linear in
  what moves, and otherwise at h = 5·10⁻³ with a tolerance of 10⁻³; training is minibatch
  SGD with L2 on the weights and one drop of the rate; experiments that run for minutes
  skip unless `LLM_LONG=1`; charts are SVG written by `internal/plot` (see
  `tasks/04-mlp.md`).
- **Deep training (phase 5):** the deep model is phase 4's `mlp.Model` with `Layers`,
  `Norm`, `Residual` and `Gain`, in the pre-activation form: a norm before every
  activation, and a skip around every layer but the first; weights are drawn with the
  gain 1/√E[φ(u)²] (1.5925 for tanh, 1.5336 for GELU), the residual branches unscaled;
  LayerNorm and BatchNorm are layers of `nn`, BatchNorm only to compare; an
  `optim.Optimizer` is `Step(lr)` over the parameters it was built from, a schedule is a
  function of the step, and only parameters of rank ≥ 2 decay; `Train` clips at a global
  norm and logs it; `internal/diag` measures numbers and tensors, and records update
  ratios by wrapping an optimizer; a deep model is gradient-checked at 3 and 4 layers, at
  h = 10⁻³ with a tolerance of 3·10⁻³ (5·10⁻⁴ with BatchNorm); the test split is not read;
  `cmd/mlp` grows flags, and no program is added (see `tasks/05-deep.md`).
- **Training studio (phase 5b):** a side phase between 5 and 6. A local web page served
  by `cmd/studio` on 127.0.0.1, on the standard library (`net/http`, `embed`, server-sent
  events), with plain HTML, CSS and JavaScript embedded and no npm, since every Go GUI
  library is a dependency and most need cgo; the charts are SVG from `internal/plot`, so
  the JavaScript computes nothing about the model; its pure logic is an ES module tested
  with `node --test` (no npm, no `package.json`), and the DOM glue is checked by hand; what
  fixes a run is an `internal/recipe.Recipe`, shared with `cmd/mlp`, so that the page's
  command line gives the same log; one session holds one model in memory, owned by one
  goroutine that serves requests between two steps, and the logs of its runs, compared on
  one chart; the page scores a text character by character; models are not saved until
  phase 8's checkpoints (see `tasks/05b-studio.md`).
- **BPE tokenizer (phase 6):** byte-level BPE in `internal/tokenizer`, ids 0–255 the bytes
  and 256 + k merge k, special tokens after the merges and never produced from text; pairs
  counted with overlaps, ties to the smallest pair; GPT-2's pre-tokenization written by
  hand, and a tokenizer names its split (`gpt2` or `none`); trained on the train chunks
  only; no normalization, and any bytes encode; naive first, kept as the tests' reference;
  the efficient trainer works on distinct pieces with an index and a heap, the encoder
  lowest rank first without a cache; a `Tokenizer` interface; our own text file for a
  tokenizer, read so strictly that it accepts only what writing writes, and a `uint16` token
  file that names it by SHA-256, encoded by phase 4's chunks so that bits per byte compare
  across tokenizers; bits per byte are computed from the bytes of the positions scored, by one
  method that `cmd/mlp` and the studio's page share; phase 4's split constants move to `dataset`;
  `internal/cli` and
  `cmd/tokenize` (see `tasks/06-bpe.md`).
- **GPT (phase 7):** `nn.Attention` in GPT-2's form, one `Linear` to Q, K and V, the batch one
  matrix of windows, and only attention knowing T; the mask a softmax over the prefix; phase 5's
  pre-norm block with attention added, a type of its own; tying on by default; tables at 0.02,
  matrices at 1/√d, and the end of each branch at 1/√(2L) of that; the T targets of a training
  window are all train positions, and every row of it is a prediction; evaluation scores each
  position once, at a stride of T/2 in the log and 1 in the tables; the loop in
  `internal/trainer`, shared with the MLP; dropout after the embeddings and at the end of each branch, from one RNG of the model; the GPT a
  second model of `recipe`, with its own program, `cmd/train`; V = 1024 on both corpora, p by
  corpus; sampling recomputes the window until phase 9; a whole GPT is gradient-checked at
  h = 5·10⁻⁴ with a tolerance of 3·10⁻³ (see `tasks/07-gpt.md`).
- **The studio's page (phase 7b):** a side phase between 7 and 8, which changes only the page.
  - **CSS.** Hand-written, in the look of shadcn/ui. Tailwind is a CSS library, whose CDN
    build is a script from the network, and shadcn/ui is React components.
  - **Palette.** Shadcn's zinc, with the logo's magenta, `#ce15a6`, as the one accent. Zinc-600
    and red-600 replace shadcn's colors where those fail 4.5:1. The charts and the score's heat
    keep `plot`'s colors, and the theme stays light.
  - **Tabs.** Two, Train and Sample, as links to `#train` and `#sample`. The second is not
    called Chat: the model continues a text, and a chat is phase 12.
  - **Help.** Ten dialogs in static HTML, on the browser's `<dialog>`. Their "Read only with"
    lines are made from `readBy` in `logic.mjs`. A term links to the English Wikipedia once in
    each dialog, in a new tab, the one URL out of the page.
  - **Logo.** The originals are in `assets/`, scaled to twice their size on screen with `sips`
    and embedded.
  - **Unchanged.** The API, the session and every number. The one string of Go that changed is
    the compare chart's title, which named a noise line of 0.01 over bits per byte. It now
    names none, since none fits every model, and the Runs' help gives both that were measured.

  See `tasks/07b-studio-ux.md`.
- **Performance and TinyStories (phase 8):** measure first, with the profiler checked against
  the process's CPU time; every op of a step on all cores through `tensor.ParallelFor`, without a
  pool of our own, to the same bits at any number of cores; no allocation after a step's first,
  each layer keeping its buffers, and a result living until the next call; a text is `[]uint16`,
  a token file is mapped, and a split is ranges of whole stories; TinyStories V2 and
  PolishStories, the latter read by our own Parquet reader; gradient accumulation in
  `trainer.Run`; a checkpoint is a run's whole state at a log point, and a resumed run is the
  same run to the byte; the log reads a sample of whole val stories; S of 1.35M and M of 4.3M
  parameters at 20 tokens a parameter, AdamW at β₂ = 0.95 and λ = 0.1, p = 0, V = 4096, T = 256
  (512 for Polish); coherence read and graded by a rubric; one file of NEON assembly, with the
  Go kernel's bits, and the Go kernel under the build tag `purego` and on other machines (see
  `tasks/08-tinystories.md`).
- **Inference and evaluation (phase 9):** measure first, and keep phase 8's two reports as the
  reference, to the byte; one sampler of a row of logits in `nn`, temperature, then top-k, then
  top-p of the top-k's mass, one uniform number per id, the ids ordered by a radix sort; a GPT
  keeps `Sample`, which computes the window again, as the oracle, and gains `Generate`, an
  iterator through a KV cache; a sample on stories stops at `<|endoftext|>`; the cache lives in
  attention, on the training pass's code path, keeps Kᵀ, and gives its bits; the head
  transposed once per sample, and past T the window shifted by T/2; a NEON path for the rows
  left over; perplexity per token and per byte, and the test split read once for every model,
  with test − val and its standard error; what sampling changes measured on val, then by
  proxies against real stories, and the setting that a rule written in advance picks graded
  by phase 8's rubric; `cmd/sample`, and the studio's three inputs (see
  `tasks/09-inference.md`).
- **Verification with GPT-2 (phase 10):**
  - **The weights and how they come in.** GPT-2 (124M) at a revision pinned in its URLs,
    checked by SHA-256. A strict safetensors reader of our own. GPT-2's tokenizer read into
    our `BPE`, its 256 byte ids permuted once. Loading is naming, with `wte`'s byte rows
    permuted on load and the masks checked.
  - **Parity by published outputs, without an oracle**: Hugging Face's greedy text, tiktoken's
    ids, and lm-eval's `lambada_openai`, in padded batches.
  - **An evaluation bounded by memory**: one window a batch at GPT-2's shape, and a B past
    16 MiB in tiles of its columns, to the same bits.
  - **GPT-2 beside our models**: our corpora in its tokens (`cmd/tokenize -gpt2`), compared in
    bits per byte, and the 44 prompts at M's setting, by phase 9's proxies and phase 8's rubric.
  - **The studio's GPT-2** (step 10, done after phase 10b): GPT-2 samples and scores beside the
    session's model, which it never replaces, and every score says its bits per byte.
- **The GPU, through Metal (phase 10b):**
  - **Our own calls, without cgo** (the user's choice, 2026-11-15): dynamic imports, trampolines
    and the runtime's `syscall9`, on darwin/arm64 only, with a stub elsewhere and under
    `purego`. Go owns the memory, and Metal borrows it with no copy.
  - **Our own kernels**: MSL, embedded and compiled at run time, without fast math; one general
    product for every product of the model; the embedding's gradient by a scatter without
    atomic adds; every argument checked in Go before Metal sees it.
  - **The CPU stays the default and the oracle.** A kernel gives the CPU op's bits where the
    operations are the same, and lies within a bound derived before its numbers are seen
    elsewhere. A model lies within 10·Δ of derivation 6's noise floor.
  - **The GPU model shares the CPU model's memory**, so checkpoints, sampling and AdamW stay as
    they were; `cmd/train -gpu` trains without dropout. AdamW on the GPU and a fused attention
    were measured and left (see `tasks/10b-gpu.md`).
- **Modern improvements (phase 11):**
  - **Options, not a new default.** RMSNorm, SwiGLU, RoPE, G heads of keys and values and bf16
    are options of `gpt.Config` and the recipe, whose zero values are GPT-2's layout. It stays
    every program's default, whatever the experiments found (D3). Each op is written twice: the
    CPU's op is the oracle, with its gradient check, and the GPU's kernel runs the experiments
    (D7).
  - **One change at a time, by a rule written first.** One corpus and one recipe, phase 8's S on
    TinyStories (D2); five seeds, paired by seed, against GPT-2's layout; a variant helps or
    hurts when its 95% interval leaves 0 (D8, D9).
  - **The scaling law** runs on one family, d = 32k and L = k, at three budgets: a parabola for
    each budget's isoFLOP curve, and a law L(N, D) by least squares on a grid of exponents (D10).
  - **bf16 on `uint16`, to understand mixed precision, not for speed** (D11 to D13): three ways to
    train with AdamW, and bf16 at inference.
  - **Experiments are tests** of `internal/scaling`. Each run keeps its report, log and result in
    `checkpoints/phase11/`, read back rather than trained again (D15).
  - **Both optional steps were taken** (the user's choice after step 8): GQA, and a cache that
    rolls. `Roll` is a method of its own beside `Generate`, which keeps the window's bits with
    every option.
  - **The studio** shows a GPT's norm, activation, positions and G, not its precision, and at the
    user's request trains on the GPU (D16). See `tasks/11-modern.md`.
- **Fine-tuning (phase 12):**
  - **GPT-2 is the base, OASST1 the data:** the English best path of each ready tree, split by
    tree before any run (D1 to D3). The chat template is three special tokens after GPT-2's
    `<|endoftext|>`, Phi-3's, whose rows start at the mean of GPT-2's table (D4, D5).
  - **One weighted pass a step:** conversations given whole, padded on the right, sorted by
    length into batches of at most 4,096 padded ids; the loss a mean weighted on the replies' ids
    and their `<|end|>`, so short replies weigh no more than long ones (D6, D7, derivation 1).
  - **Every run three epochs,** its best epoch's checkpoint kept, so the winning run is the
    final model; the rate and the mask decided by rules written first, as phase 11's (D11).
  - **The final model and its sampler:** `checkpoints/phase12/final.ckpt`, the masked run at
    3·10⁻⁵ after its second epoch, sampled at τ = 1 and top-p 0.95 (D12, derivation 11). It is
    the model of phases 13 to 15.
  - **LoRA was taken** (the user's choice after step 10, 2026-11-29), and the full fine-tune stays
    the final model, since LoRA is 0.0113 nats worse. See `tasks/12-finetune.md`.
- **After phase 12 (decided 2026-11-16):** a conversation, then on the desktop, then a release
  (phases 13 to 15). Not a WidgetKit widget, which takes no text and is written in Swift, but a
  panel in the menu bar. WebKit is allowed as a system framework, as Metal is: `WKWebView` shows
  our own server's page on the loopback, so our calls still go from Go to C only.
- **After phase 15 (decided 2026-11-23):** Little Tolk 1.0, a bilingual model of our own
  (phases 16 to 20), named so by the user because it will be small: its data, a long run's
  efficiency, a recipe fixed on a ladder of small runs, a big run of about a week of GPU, and a
  fine-tune into a conversation, released into phase 15's app.
  It aims to beat GPT-2 by far in Polish and in conversation, and to come near it in general
  English. Code is a small share of its mix (Go's own source), set by phase 18; music is a model
  of its own (phase 20b). Understanding still comes first: MinHash, fused attention, WSD, Muon
  and DPO are derived and checked as everything before them.
- **After phase 20 (decided 2026-11-27):** an editor (phase 21), an app of its own for
  scientific papers in LaTeX, with a simple web browser for arXiv and other sources, where Little
  Tolk completes the text and its LaTeX and translates terms and short sentences. So LaTeX
  is a share of phase 16's mix, and FIM's tokens are reserved in its tokenizer and trained from
  phase 19's first step: decided now, since a tokenizer and a big run are made once. The PDF
  comes from a minimal TeX Live, run as a program outside `go.mod`; a TeX of our own is open.
- **The name (decided 2026-11-29):** the models are Tolk (Little Tolk, Big Tolk, Tolk-base and
  Tolk-chat), no longer Claudette; the repository was renamed with them. Tolk names the models
  only: an app may take a name of its own and say that Tolk drives it, and phase 21's editor is
  named when that phase is planned.
- **Tools:** standalone tools outside the module are allowed: `benchstat` (installed with
  `go install`), Graphviz (`dot`) for drawing graphs, and Node 20 or later for the
  studio's JavaScript tests (phase 5b). None is a module dependency, so `go.mod` stays
  without `require`, and no test needs them: the Go test that runs the JavaScript tests
  skips without Node.

**Open**

- **Who a release is for** (phase 15): the user's Mac alone, signed ad hoc, or anyone, with a
  Developer ID and notarization.
- **SmolLM2-135M** (phase 15b): someone else's weights (Apache 2.0), so whether to load them is
  the user's call.
- **Code beyond Go's source** (phase 16): larger sets, such as The Stack v2, are gated behind
  terms that the user would accept.
- **Music's format** (phase 20b): MuseScore's files or MIDI, decided when the phase is planned.
- **Big Tolk** (after phase 20): a model of about a billion parameters, trained once on a
  larger machine and run on small ones. At the ~30% of peak that our kernels reach on Metal, 1B
  parameters on 20B tokens (1.2·10²⁰ FLOPs) take about four years on the M3, six months on a Mac
  Studio with the M3 Ultra (80 GPU cores, which keeps our Metal code), and five days on one
  rented H100 (~300 TFLOPS). The Ultra's month buys about 400M parameters. The H100 is Linux and
  NVIDIA, so it needs a side phase like 10b: CUDA reached from Go without cgo, our own kernels
  (no cuBLAS), bf16 on its tensor cores, and with several cards our own all-reduce of the
  gradients. Phase 12b brought CUDA's driver API and our kernels, on Windows and a T4
  (2026-12-30). What is left here is Linux's loader without cgo; the tensor cores, which our
  float32 product left unused at 4.2 TFLOPS, 53% of the T4's float32 peak; AdamW on the GPU,
  since a cloud machine's few cores bound a step (phase 17); and the all-reduce. Running it on
  small machines takes training past Chinchilla's 20 tokens a parameter
  (Llama 3 8B saw about 1,900), and weights quantized to 8 or 4 bits at release: 1B parameters
  in 4 bits are 0.5 GB, against about 16 bytes a parameter in training. Polish text may run short
  at this size. Decided after phase 20, by what Little Tolk's recipe shows.
- **Images and speech** (after phase 20): the blocks, their backward passes and the GPU's kernels
  serve any sequence; what changes is what a token is. Images as patches of 16 × 16 pixels, each
  made a token by a linear layer, with attention unmasked (ViT): a small classifier on CIFAR-10
  trains on the M3 in hours, and `image/png` and `image/jpeg` are in the standard library. Speech
  to text as a spectrogram (an FFT of our own), convolutions and an encoder read by the decoder
  through cross-attention, as in Whisper: from scratch only at a toy's size (single words), or
  Whisper's weights (MIT) loaded as GPT-2's were in phase 10. Text to speech needs an audio codec
  or a vocoder, networks of their own, and at our compute would sound robotic. Each new op
  (unmasked attention, cross-attention, convolutions, the FFT) comes with its backward pass,
  gradient check and kernel, as every op so far.
- **A TeX of our own** (after phase 21; the user's word, 2026-11-27: some day, not now). Knuth
  published TeX as a literate program, *TeX: The Program* (`tex.web`, in Pascal), with the trip
  test that an implementation must pass to call itself TeX, so a port to Go would be checked by
  it. LaTeX needs more than Knuth's TeX: e-TeX's extensions, and a PDF made from TeX's DVI with
  its fonts. A smaller step in the project's spirit: phase 21's view laid out by our own Go,
  mathematics by Appendix G of *The TeXbook* and paragraphs by Knuth and Plass's line breaking.

## References

**Courses and reference code (to read, not to import)**
- A. Karpathy, *Neural Networks: Zero to Hero* (micrograd, makemore, "Let's build GPT", "Let's build the GPT Tokenizer")
- A. Karpathy, *llm.c*: GPT-2 in plain C with a hand-written backward pass
- *The Annotated Transformer* (Harvard NLP)

**Papers**
- Bengio et al. 2003, *A Neural Probabilistic Language Model* (phase 4)
- Glorot & Bengio 2010; He et al. 2015 (initialization, phase 5)
- Ioffe & Szegedy 2015 (BatchNorm); Ba et al. 2016 (LayerNorm); He et al. 2016 (ResNet) (phase 5)
- Kingma & Ba 2014 (Adam); Loshchilov & Hutter 2017 (AdamW) (phase 5)
- Gage 1994, *A New Algorithm for Data Compression* (BPE as compression, phase 6)
- Sennrich et al. 2015, *Neural Machine Translation of Rare Words with Subword Units* (BPE, phase 6)
- Vaswani et al. 2017, *Attention Is All You Need* (phase 7)
- Radford et al. 2019, *Language Models are Unsupervised Multitask Learners* (GPT-2, phases 7 and 10)
- Paperno et al. 2016, *The LAMBADA dataset: Word prediction requiring a broad discourse context* (phase 10)
- Eldan & Li 2023, *TinyStories* (phase 8)
- Fan et al. 2018, *Hierarchical Neural Story Generation* (top-k); Holtzman et al. 2019, *The Curious
  Case of Neural Text Degeneration* (top-p); Guo et al. 2017, *On Calibration of Modern Neural
  Networks* (temperature) (phase 9)
- Kaplan et al. 2020; Hoffmann et al. 2022 (scaling laws, phase 11)
- Su et al. 2021 (RoPE); Zhang & Sennrich 2019 (RMSNorm); Shazeer 2020 (SwiGLU) (phase 11)
- Touvron et al. 2023, *LLaMA: Open and Efficient Foundation Language Models* (the three changes
  together); Dauphin et al. 2017 (gated linear units); Ramachandran et al. 2017 and Elfwing et
  al. 2018 (Swish, SiLU) (phase 11)
- Shazeer 2019, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA); Ainslie et al.
  2023 (GQA) (phase 11, optional)
- Pearce & Song 2024, *Reconciling Kaplan and Chinchilla Scaling Laws*; Besiroglu et al. 2024,
  *Chinchilla Scaling: A replication attempt* (phase 11)
- Xiao et al. 2023, *Efficient Streaming Language Models with Attention Sinks* (a rolling cache,
  phases 9 and 11)
- Micikevicius et al. 2018, *Mixed Precision Training*; Kalamkar et al. 2019, *A Study of
  BFLOAT16 for Deep Learning Training*; Gupta et al. 2015, *Deep Learning with Limited Numerical
  Precision* (stochastic rounding) (phase 11)
- Allal et al. 2025, *SmolLM2: When Smol Goes Big* (phase 15b, optional)
- Penedo et al. 2024, *The FineWeb Datasets*; Broder 1997, *On the Resemblance and Containment of
  Documents* (MinHash); Zellers et al. 2019, *HellaSwag* (phase 16)
- Dao et al. 2022, *FlashAttention*; Milakov & Gimelshein 2018, *Online normalizer calculation
  for softmax* (phase 17)
- Hu et al. 2024, *MiniCPM* (WSD); Hägele et al. 2024, *Scaling Laws and Compute-Optimal Training
  Beyond Fixed Training Durations*; Yang et al. 2022, *Tensor Programs V* (μP); K. Jordan et al.
  2024, *Muon* (phase 18)
- Wei et al. 2021, *Finetuned Language Models Are Zero-Shot Learners* (FLAN); Zhou et al. 2023,
  *LIMA: Less Is More for Alignment*; Köpf et al. 2023, *OpenAssistant Conversations*; Shi et
  al. 2024, *Instruction Tuning With Loss Over Instructions*; Hu et al. 2021, *LoRA: Low-Rank
  Adaptation of Large Language Models* (phase 12)
- Ouyang et al. 2022, *Training language models to follow instructions with human feedback*;
  Rafailov et al. 2023, *Direct Preference Optimization*; Popović 2015, *chrF: character n-gram
  F-score for automatic MT evaluation*; Tiedemann 2012, *Parallel Data, Tools and Interfaces in
  OPUS* (phase 20; InstructGPT's SFT also phase 12's)
- Huang et al. 2018, *Music Transformer*; Huang & Yang 2020, *Pop Music Transformer* (REMI);
  Long et al. 2024, *PDMX* (phase 20b)
- Bavarian et al. 2022, *Efficient Training of Language Models to Fill in the Middle* (FIM,
  phases 16, 18 and 19)
- Knuth 1984, *The TeXbook*; Knuth 1986, *TeX: The Program*; Knuth & Plass 1981, *Breaking
  Paragraphs into Lines* (phase 21, and a TeX of our own)
