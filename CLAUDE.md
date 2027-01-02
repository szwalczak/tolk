# CLAUDE.md: LLM from scratch in Go

## Goal

An educational project: understand how language models work by building and training
a GPT-style model from scratch in Go. **Understanding matters more than speed.**
Plan and phase status: [ROADMAP.md](ROADMAP.md).

## Hard constraints

- Go 1.27 and the standard library only: no `require` in `go.mod`, no cgo, no Python.
  Module path is `tolk`; `go.mod` pins `go 1.27.3`, and `GOTOOLCHAIN=auto` fetches that toolchain
  even if the system Go is older.
- No ready-made implementations (BLAS, gonum, etc.). If something seems to need a library,
  we write it ourselves or ask first.
- The GPU (phase 10b) is reached without cgo too: `internal/metal` calls Objective-C and Metal
  through dynamic imports, trampolines and the runtime's `syscall9`, on darwin/arm64 only, with
  a stub elsewhere and under `-tags purego`. The kernels are our own MSL, embedded and compiled
  at run time without fast math; no Metal Performance Shaders.
- The studio's page (phases 5b, 7b and 13) is plain HTML, CSS and JavaScript, written by hand and
  embedded with `embed`: no npm, no JavaScript or CSS library (its look is shadcn/ui's, in CSS
  on the tokens of `:root`), nothing loaded from the network. The help's links to the English
  Wikipedia are the one URL out, opened in a new tab. The page's tests hold that every input
  has one entry in the help and every text reaches 4.5:1 contrast. The
  JavaScript is glue only; everything that computes, the charts included, is Go. Its pure
  logic (`logic.mjs`) is tested with Node's built-in runner, `node --test`, still without npm
  or a `package.json`; a Go test runs it when Node 20+ is installed and skips otherwise.
- No external numerical oracle (e.g. PyTorch): correctness comes from gradcheck tests and the GPT-2 weights.
- Datasets and weights (Tiny Shakespeare, TinyStories, Wolne Lektury, GPT-2, OASST1) are data, not
  libraries, so downloading them is fine. We work with both English and Polish text. Every dataset is
  registered in `internal/fetch` with a pinned SHA-256 and stored verbatim in `data/`.

## How we work

- **Collaboration mode:** Claude implements and explains; the user reviews and asks questions.
- **Gradients:** a hand-written `Backward` per layer (llm.c style). The only autograd is the scalar
  micrograd from phase 2.
- **Language:** talk to the user in Polish, using feminine grammatical forms for yourself
  ("zrobiłam", "napisałam"). Everything written to the repo (roadmap, task files, CLAUDE.md,
  code comments) is in English.
- Before code, explain the math and derive the formulas (forward and gradient). The code should mirror the derivation.
- Small steps. Each ends with something runnable: a test, a benchmark, or a falling loss.
- Do not jump ahead of the roadmap. Concepts from later phases come in only when agreed.
- Correct first (plain loops), fast later. Optimize only after measuring (benchmarks, pprof).
- When there are several reasonable approaches, briefly show the trade-off and recommend one.

## Code conventions

- Contract before code: every layer and op has a comment with input/output shapes,
  the forward formula and the gradient formula.
- Each package has one package comment, which names the phase plan. It goes in the file
  named after the package (`tensor/tensor.go`), or in `doc.go` if there is no such file
  (`micrograd`).
- Model in float32. Numerical gradient tests in float64, or with a tolerance suited to float32:
  a float32 parameter is perturbed to float32(x ± h), so divide by the step actually taken,
  not by 2h (h = 10⁻³, tolerance 10⁻⁵; derivation 9 of `tasks/03-bigram.md`). This is
  `testutil.GradCheck` with `testutil.GradStep` and `testutil.GradTol`. A forward pass that
  itself rounds to float32 has a higher floor: `testutil.GradStep32` and `GradTol32` (h = 5·10⁻³,
  tolerance 10⁻³; derivation 11 of `tasks/04-mlp.md`), or h = 1 for a layer that is linear in
  what the check moves. A deep network is more curved and rounds more:
  `testutil.GradStepDeep` and `GradTolDeep` (h = 10⁻³, tolerance 3·10⁻³; D12 and derivation
  14 of `tasks/05-deep.md`), on a small model at L = 3 and 4 hidden layers, since at L = 8 no
  step keeps the error ten times below the tolerance; with BatchNorm, whose statistics move
  with every entry of a small batch, `testutil.GradStepBatch` (h = 5·10⁻⁴) with `GradTolDeep`; a
  whole GPT, whose small tables sit under large matrices, `testutil.GradStepGPT` (h = 5·10⁻⁴) with
  `GradTolDeep` (derivation 11 of `tasks/07-gpt.md`); and a whole GPT with SwiGLU at its own
  init, whose gate times value curves the loss far more on those tables,
  `testutil.GradStepSwiGLU` (h = 5·10⁻⁵) with `GradTolDeep` (step 5 of `tasks/11-modern.md`).
- **Every op with a backward pass has a gradcheck test** (finite differences). No exceptions.
- The GPU against the CPU (phase 10b): a kernel gives the CPU op's bits where the operations
  are the same, and lies within a bound derived before its numbers are seen elsewhere
  (derivations 8 and 10 of `tasks/10b-gpu.md`); a model's outputs lie within 10·Δ of the CPU's,
  where Δ is the largest change of an output when every weight moves by one ulp
  (`testutil.Nudged` and `testutil.Floor`, derivation 6 there). Every backward kernel passes
  the gradient check on the GPU too. `internal/gpu` reaches a device only through its seam
  (`device.go`, phase 12b): numbers cross by a batch's uploads and downloads alone, and its tests
  run on any device, or on a fake one that counts the copies (`fake_test.go`). Without a GPU
  they skip, or fail under `LLM_GPU_REQUIRED=1`; other packages' tests get the GPU from
  `gpu/gputest`, which holds that rule.
- Table-driven tests, deterministic RNG seeds.
- Tolerance checks are written `!(err <= tol)`, so that a NaN fails them.
- Experiments are tests that log their numbers with `t.Logf`; they skip under `go test -short`.
  Those that run for more than about a minute also skip unless `LLM_LONG=1`
  (`testutil.LongExperiment`).
- Code passes `gofmt` and `go vet`.

## Commands

```sh
go test ./...                          # all tests, with the experiments (about 3 min)
go test -short ./...                   # skips the experiments (about 50 s)
go test -race -short ./...                     # the race detector over the fast tests (about 8 min)
go test -run TestName ./internal/tensor        # a single test
go test -bench . -benchmem ./internal/tensor   # benchmarks
benchstat old.txt new.txt                      # compare benchmark runs (go install, not in go.mod)
go vet ./...
go run ./cmd/fetch                             # download every dataset into data/ and check its SHA-256; TinyStories' train is 2.2 GB
go run ./cmd/fetch gpt2 gpt2-vocab gpt2-merges gpt2-config lambada  # only GPT-2's files (548 MB of weights) and LAMBADA (phase 10)
go test -run GPT2 -v ./internal/gpt2           # GPT-2 loaded from data/, and the greedy text of Hugging Face's post (about 6 s, 1.7 GB)
go test -v -run TestGPT2SampleCost ./internal/gpt2  # GPT-2's start and the time of an id against n, beside gpt.New's random weights (about 17 s, 4.4 GB)
LLM_LONG=1 go test -v -run TestGPT2EvalCost ./internal/gpt2  # GPT-2 scores Shakespeare's val in batches of EvalWindows: ids/s and the peak (about 100 s, 2.6 GB)
LLM_LONG=1 go test -v -run 'TestLAMBADA$' ./internal/gpt2  # GPT-2 on LAMBADA as lm-eval's lambada_openai: 1,678 correct and perplexity 40.0554, lm-eval's (about 4 min, 5.3 GB)
go test -v -run 'LAMBADA|PaddedBatch' ./internal/gpt2  # LAMBADA's file in GPT-2's ids, the split, and 20 passages in padded batches against each alone (about 10 s)
LLM_LONG=1 go test -v -timeout 0 -run TestGPT2Corpora ./internal/gpt2  # GPT-2's val and test on our four corpora in bits per byte, from cmd/tokenize -gpt2's files (about 63 min, 3.8 GB)
LLM_LONG=1 go test -v -run TestEvalCost ./internal/gpt  # where a window of an evaluation goes at GPT-2's shape: its parts and a profile (about 32 s, 2.6 GB)
go test -run TestGPT2Cache ./internal/gpt      # the cache against Forward on GPT-2's weights, to the bit (about 11 s, 3.1 GB; skips under -race)
go run ./cmd/micrograd                         # train a small MLP, draw its decision boundary
go run ./cmd/bigram -model neural              # bigram model: losses, a sample (-model count, -csv)
go run ./cmd/mlp -csv loss.csv -svg loss.svg   # MLP language model: train, report the losses (phase 4)
go run ./cmd/mlp -layers 8 -hidden 128 -norm layer -residual -act gelu -opt adamw -lr 3e-3 \
  -wd 0.01 -sched cosine -warmup 500 -clip 2   # phase 5's deep MLP and its recipe (4–5 min)
go run ./cmd/plot -y 'loss (nats)' loss.csv    # CSV → loss.svg: the first column is x, one line per other column
go run ./cmd/plot -cols norm,max_norm -o norm.svg loss.csv  # only these columns: the gradient norms
go run ./cmd/studio                            # the training studio on 127.0.0.1:8080, opened in the browser (phase 5b)
go run ./cmd/studio -addr 127.0.0.1:9000 -open=false  # another loopback port, no browser
go test -v -run TestTrainOnGPU ./internal/studio  # the studio's run on the GPU against the CPU's log, and resumed there (phase 11 step 13, under a second)
go test -run 'GPT2' ./internal/studio            # GPT-2 in the studio: its sample, score, errors and routes on a small GPT-2 (phase 10 step 10, 1 s)
node --test internal/studio/static/logic.test.mjs  # the page's logic (Node 20+, no npm); go test runs it too
LLM_LONG=1 go test -timeout 0 ./internal/mlp   # also the experiments that run for minutes (about an hour and a half in all)
LLM_LONG=1 go test -run TestWatching ./internal/studio  # what watching a run costs (about 2 min)
LLM_CHARTS=tasks/05-deep go test ./internal/mlp # experiments also draw their charts into that directory
go run ./cmd/tokenize -vocab 1024 -out data/tokens  # train a BPE tokenizer on Tiny Shakespeare, write it and the tokens (phase 6)
go run ./cmd/tokenize -corpus shakespeare,pan-tadeusz -balance -vocab 4096 -show 20  # both corpora, weighing the same; the first merges
go run ./cmd/tokenize -corpus pan-tadeusz -text 'Zażółć gęślą jaźń'  # the tokens of a text
go run ./cmd/tokenize -corpus tinystories -vocab 4096 -out data/tokens  # the stories, <|endoftext|> after each, on all cores (about 40 s, 7.6 GB; polishstories about 2 s)
go run ./cmd/tokenize -corpus tinystories -gpt2 -out data/tokens  # a corpus in GPT-2's tokens, read from data/, not trained (phase 10; about 20 s, 8.1 GB; the others 1 s each)
go test -run '^$' -fuzz '^FuzzRoundTrip$' -fuzztime 10m ./internal/tokenizer  # fuzz one target; also FuzzPieces and FuzzReadBPE here, FuzzReadTokens in ./internal/dataset, FuzzReadStrings and FuzzSnappy in ./internal/parquet, FuzzRead in ./internal/safetensors, FuzzChat, FuzzReadOASST and FuzzTalk in ./internal/chat; under a few minutes add -fuzzminimizetime 10x, or minimizing takes the run
go run ./cmd/train                             # phase 7's GPT on Shakespeare's tokens at V = 1024, from cmd/tokenize's files: val in bits per byte, a sample (about 7 min)
go run ./cmd/train -vocab 0 -csv loss.csv -svg loss.svg  # the same GPT on characters, its log and chart
go run ./cmd/train -corpus pan-tadeusz -dropout 0.2 -prompt '🙂\n'  # the poem's tokens (cmd/tokenize -corpus pan-tadeusz first); a sample after a character no corpus has
go run ./cmd/train -corpus tinystories -vocab 4096 -context 256 -dropout 0 -beta2 0.95 -wd 0.1 \
  -warmup 330 -steps 3300 -accum 4 -every 250 -eval 524288 -save s.ckpt  # phase 8's S on 27M tokens of the stories (about 40 min)
go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -norm rms  # phase 7's sweep model with RMSNorm in the place of each LayerNorm (phase 11 step 4, about 2.3 min)
go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -act swiglu  # the same with SwiGLU in the place of each GELU MLP (phase 11 step 5, about 2 min)
go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -pos rope  # the same with rotary positions in the place of the learned table (phase 11 step 6, about 2.3 min)
go run ./cmd/train -resume s.ckpt -prompts -n 0  # all of val again, then the continuations of the TinyStories paper's 44 prompts, to grade by hand (about 4 min)
go run ./cmd/train -resume checkpoints/mw85.ckpt -test -n 0  # the test split, once: its loss and perplexity, the bigram's, test − val and its standard error (phase 9, 13 min); cmd/mlp has -test too
LLM_LONG=1 LLM_CHARTS=tasks/07-gpt go test -v -timeout 0 -parallel 3 -run 'TestFinal$' ./internal/gpt  # phase 7's final runs (3 h 40 min); its other experiments run by name, as tasks/07-gpt.md says, about 11.5 h in all
go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompt 'Once upon a time' -temp 0.8 -topp 0.95  # stream a sample of a checkpoint (phase 9)
go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompts -temp 0.7 -seeds 10  # the evaluation prompts, seeds 1 to 10; -cache=false draws by Sample
go run ./cmd/sample -gpt2 -prompt 'I enjoy walking with my cute dog' -temp 0 -n 40  # GPT-2 from data/: the post's greedy text (phase 10, about 4 s)
go run ./cmd/sample -gpt2 -corpus tinystories -prompts -topk 10  # GPT-2 on the 44 prompts, at M's setting, from cmd/tokenize -gpt2's files (about 6 min)
LLM_LONG=1 go test -v -timeout 0 -run 'TestGPT2Sweep$' ./internal/recipe  # GPT-2 and M on the 44 at top-k 10, seeds 1 to 10, by phase 9's proxies (about 34 min, 6.9 GB)
go test -run '^$' -bench Step -benchtime 10x ./internal/gpt  # a whole training step at two shapes: phase 8's baseline, before and after each change (about 15 s)
go test -v -run TestStepCost ./internal/gpt    # where a step's time goes, on 1, 2, 4 and 8 cores; alone on the machine (about 40 s)
go test -run '^$' -bench Sample ./internal/gpt  # one id of Sample against the window's length at S and M (phase 9); GPT-2's shape with LLM_LONG=1
go test -run '^$' -bench SamplerDraw ./internal/nn  # one draw of the sampler at V = 4096 and 50,257, for each kind of setting (phase 9)
go test -run '^$' -bench OneRow ./internal/tensor  # a product of one row: the Go kernel against NEON's 1×16 path, at M's and GPT-2's shapes (phase 9)
go test -run '^$' -bench Tiles ./internal/tensor  # a B past the L2, whole against tiles of 64 to 1024 columns: GPT-2's head of a window and of a cached step among them (phase 10, about a minute)
go test -v -run 'TestSample(Cost|Parts)' ./internal/gpt  # where an id's time goes, and the parts of a cached id (about 10 s)
go test -run '^$' -bench Generate ./internal/gpt  # a cached step after 32 others, the prefill and the window against n at S and M (phase 9, about 7 min); GPT-2's shape with LLM_LONG=1
go test -v -run TestGenerateCost ./internal/gpt  # where a cached step's time goes, at M (about 9 s); GPT-2's shape with LLM_LONG=1
LLM_LONG=1 go test -v -run TestGenerateOnCheckpoints ./internal/recipe  # the cache against Sample on phase 8's checkpoints (about 3 min)
LLM_LONG=1 LLM_CHARTS=tasks/09-inference go test -v -run 'TestDistribution$' ./internal/recipe  # what S, M and the Polish M's distributions say on val (about 5 min)
LLM_LONG=1 LLM_CHARTS=tasks/09-inference go test -v -timeout 0 -run 'TestSamplingSweep$' ./internal/recipe  # 13 sampling settings × 10 seeds on M and the Polish M, against real stories (about 9 min)
go test -tags purego ./internal/tensor          # the Go kernel in place of the NEON or AVX2 assembly (phase 8 step 13, phase 12b step 3)
go test -v -run 'FMA32|MatMulBy|MatMulBits' ./internal/tensor/tensortest ./internal/tensor  # an exact float32 FMA against arm64's own on 10⁷ triples, and the bits of a product, fused on arm64 and by AVX2, not by Go on amd64 (phase 12b steps 2 and 3, about 1 s)
GOARCH=amd64 go test -short ./...               # the module as amd64 code under Rosetta, whose float32 rounds x*y + z twice (phase 12b step 2, about 4 min)
GOOS=windows GOARCH=amd64 go vet ./...          # the Windows build, its tests too, checked on the Mac (phase 12b step 2)
go test -v -run 'X86|AVX|MatMulBits' ./internal/tensor  # amd64's AVX2 kernel: the processor's bits, its switch, its parts against the fused reference; skips where there is no AVX2, as under Rosetta (phase 12b step 3)
go test -run '^$' -bench 'FMAPeak|MatMul/(avx|blocked|parallel)' ./internal/tensor  # a core's FMA peak and latency, and the AVX2 kernel beside the Go one, on amd64 (step 3)
go test -run '^$' -bench BlockRows ./internal/tensor  # the parallel product in blocks of 4 to 128 rows on seven products: where packedRows goes (step 3)
go test -run '^$' -bench MatMulCPU ./internal/gpu  # the CPU's products of a step of S, M and GPT-2, without a GPU (step 3)
go test -v ./internal/cuda                     # CUDA from Go: on the Mac its calls against a fake of the driver, its checks and its stub; on Windows the card too (phase 12b step 4)
LLM_GPU_REQUIRED=1 go test -v -run 'Device|Names|Compile|Params|Vector|Stream|Canaries|Memory|GPUTime|Illegal|DLLs' ./internal/cuda  # on the card: its limits, the tables of names, NVRTC's log, a vector add, the stream's order, canaries, a fault in a child, the DLLs' paths, a GiB of the card against the host's commit
go test -v -run TestRoofline ./internal/cuda   # the card's peak with nvidia-smi's clock and power during it, and its bandwidth (step 4)
go test -run '^$' -bench 'Copy|Batch|Compile' ./internal/cuda  # copies up and down, pageable and page-locked, 4 KiB to 512 MiB; a batch, and a launch with its CPU's and GPU's parts; NVRTC's compile (step 4)
LLM_GPU_REQUIRED=1 go test -v -run 'MatMul|Tiles|NewTiled|CUDA' ./internal/gpu  # the product on the card at theCUDATile, and the adapter (phase 12b step 5)
LLM_GPU_REQUIRED=1 go test -v -run 'TestMath$|Subnormals|Add$|Linear$|GELU|Embed|Gather|SwiGLU|Rotary|LayerNorm|RMSNorm|Softmax|CrossEntropy|ColSums|SumColumns' ./internal/gpu  # the other kernels on the card: its functions against NVIDIA's maxima, its subnormals kept, each kernel against the CPU (phase 12b step 6)
go test -v -run 'TestModelFloors|TestModelGradRule|Reserve|TestModelBF16$' ./internal/gpu  # the small models' floors on the CPU alone, D9's rule of the gradients, a run's passes refused past the device's memory, bf16's share of bits over 20 texts (phase 12b step 7)
go test -v -run 'TestRunGPUTooLarge|TestPhase7FirstSteps|TestLargestPass|TestReserve$' ./cmd/train ./internal/recipe ./internal/gpu  # a run past the GPU's memory refused before its first step, the rows and window that bound a run's passes, and phase 7's first ten steps on the GPU beside the CPU's, step 1 within 10·Δ (phase 12b step 8; the last skips without Shakespeare's tokens at V = 1,024)
MTL_DEBUG_LAYER=1 go test -count=1 ./internal/metal ./internal/gpu  # the GPU's tests under Metal's API validation, which aborts on any misuse (phase 10b); also with MTL_SHADER_VALIDATION=1; -count=1, since Go's cache does not see Metal's variables
go test -v -run 'TestSameBits$' ./internal/gpu  # every kernel, the small models' passes and ten steps of training against the SHA-256s of internal/gpu/testdata/bits.txt, on the M3 alone; LLM_RECORD_BITS=1 records them again (phase 12b step 1, about 1 s)
LLM_GPU_COPY=1 LLM_GPU_REQUIRED=1 go test -count=1 ./internal/gpu  # the copying Metal, whose buffers the host does not see: a copy that a pass forgets gives wrong numbers; LLM_GPU_REQUIRED=1 fails where there is no GPU (phase 12b step 1, about 100 s)
go test -tags purego -v ./internal/metal ./internal/gpu  # the stub of every other platform: Default returns ErrUnsupported, the rest skips
go test -run '^$' -bench Message ./internal/metal  # one message from Go to Objective-C, and a pool's scope (phase 10b)
go test -run '^$' -bench Batch ./internal/metal  # a batch's round trip, and the cost of a dispatch in batches of 1 to 1,000
go test -v -run TestRoofline ./internal/metal  # the GPU's peak, its bandwidth and the ridge between them (about 1 s)
go test -run '^$' -bench MatMul ./internal/gpu  # the GPU's tiled and plain products beside NEON's: the products of a step of S and M, of GPT-2's evaluation, 1024³ and 2048³ (about 3 min)
LLM_LONG=1 go test -v -run TestTileSweep ./internal/gpu  # the tiled product at 114 tiles on Metal, 108 on CUDA: the plain kernel's bits, then 2048³ and the products of a pass of S, M and GPT-2 after a second of load (about 3 min; on the T4 NVRTC's first compile of them adds 12)
go test -v -run TestMatMulRoofline ./internal/gpu  # each product of a pass on the measured roofline, M3's or T4's, after a second of load (about 2 s)
go test -v -run 'TestMath|TestFloat64' ./internal/gpu  # the GPU's exp, tanh, log, rsqrt and division in ulp, a card's against NVIDIA's maxima; the M3's float64 by integers against Go's
go test -v -run TestKernelCost ./internal/gpu  # each kernel of a step but the products, in a pass of S, M and GPT-2, by the GPU's clock (about 4 s)
go test -v -run TestModel ./internal/gpu       # the GPT on the GPU against the CPU on small models, within derivation 6's floor (phase 10b step 6)
go test -v -run 'TestModel(Grad|Train)$' ./internal/gpu  # LossGrad on the GPU: every gradient within its floor, and ten steps of trainer.Run beside the CPU's (step 7)
go test -v -run TestModelGradCheck ./internal/gpu  # gpt's gradient check on the GPU at L = 3, tied and untied (about 9 s; L = 1 under -short)
go run ./cmd/train -dropout 0 -gpu             # phase 7's run without dropout, its passes on the GPU; -gpu takes any run at -dropout 0, and -resume either way (step 8)
go test -run '^$' -bench Step -benchtime 10x ./internal/gpu  # a whole training step on the CPU and on the GPU, at phase 8's four shapes (about 10 s)
go test -v -run TestStepCost ./internal/gpu    # where a GPU step's time goes: its parts by the CPU's clock, each kind of kernel by the GPU's (about 8 s)
go test -v -run 'TestRMSNorm|TestSwiGLU|TestRotary' ./internal/gpu  # phase 11's kernels against the CPU's ops within derivation 10's bounds, and their gradient checks (step 7)
go test -v -run 'GPU$' ./internal/gpt2         # GPT-2 on the GPU: the post's greedy text within the floor, and padded batches to the bit (about 20 s)
LLM_LONG=1 go test -v -run 'TestGPT2EvalCostGPU$' ./internal/gpt2  # GPT-2 scores Shakespeare's val on the GPU: ids/s and the peak (about 17 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestLAMBADAGPU$' ./internal/gpt2  # LAMBADA on the GPU, against the CPU's floor and margins (about 9 min)
LLM_LONG=1 go test -v -timeout 0 -run 'TestGPT2CorporaGPU$' ./internal/gpt2  # the four corpora's val on the GPU, against phase 10's bits per byte within the floor (step 9, about 6 min, 4.8 GB)
go test -run '^$' -bench RunStep -benchtime 10x ./internal/gpu  # a run's step of phase 11's family, k = 2 to 8, on the GPU: 32 windows in 4 micro-batches (phase 11, about 40 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestNoise$' ./internal/scaling  # S's run at five seeds of the initialization and five of the data, on the GPU; its files in checkpoints/phase11/noise/ (phase 11 step 1, about an hour)
go test -v -run TestFitNoise ./internal/scaling  # step 3's fits rehearsed on points of a known law, with step 1's noise and phase 8's (phase 11 step 2, about 1 s)
go test -v -run TestIsoReport ./internal/scaling  # step 3's whole analysis rehearsed on runs made by a known law (about 1 s)
LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestIsoFLOP$' ./internal/scaling  # 3 budgets × 5 sizes × 2 seeds and the rate's 4 runs on the GPU, the law fitted on them; files in checkpoints/phase11/isoflop/ (phase 11 step 3, about 5 h; seconds once they are there)
LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestArchitectures$' ./internal/scaling  # GPT-2's layout against RMSNorm, SwiGLU, RoPE and all three, 5 seeds each, paired by seed, on the GPU; files in checkpoints/phase11/architectures/ (phase 11 step 8, about 3 h; seconds once they are there)
go test -v -run 'BF16|Nearest' ./internal/tensor  # bf16: all 2³² float32 patterns rounded, stochastic rounding, every product of two bf16 exact, sums in bf16 (phase 11 step 9, about 6 s; a sample under -short)
go test -v -run TestFP16Gradient ./internal/scaling  # a gradient of M and of S against fp16's range, by the scale of the loss (step 9, about 4 s)
go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -precision bf16-weights-sr  # the sweep model with its weights stored in bf16, rounded stochastically; -precision bf16 rounds every product's operands, bf16-weights to nearest; with -opt adamw only (phase 11 step 10)
go test -v -run 'BF16' ./internal/nn ./internal/gpt ./internal/optim  # every product of rounded operands to the bit, the cache with them, and the updates that bf16 weights lose by derivation 7 (step 10)
go test -v -run 'TestMatMulBF16|TestModelBF16' ./internal/gpu  # the GPU's product of rounded operands, the CPU's bits, ties, infinities and NaNs among them; the bf16 model within derivation 11's floor, and the share of its bits kept (step 10, about 4 s)
LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestPrecision$' ./internal/scaling  # S27 in three ways of bf16 × 5 seeds on the GPU, against step 8's baseline; files in checkpoints/phase11/precision/ (phase 11 step 10, about 1.8 h; seconds once they are there)
LLM_LONG=1 go test -v -timeout 0 -run 'TestBF16Inference$' ./internal/scaling  # GPT-2 and M with their weights, their stream or both in bf16, on the CPU (step 9, about 21 min)
go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -kv-heads 1  # the sweep model with one head of keys and values for its 4 heads of queries (phase 11 step 11)
LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestGQA$' ./internal/scaling  # S27 with G = 1 and 2 heads of keys and values × 5 seeds on the GPU, against step 8's baseline; files in checkpoints/phase11/gqa/ (phase 11 step 11, about 70 min; seconds once they are there)
LLM_LONG=1 go test -v -run TestGQACacheCost ./internal/gpt  # GPT-2's shape with G = 12, 4 and 1: the cache's memory and a cached step's time (step 11, about a minute)
go test -v -run 'TestRoll|TestKVDrop' ./internal/gpt ./internal/nn  # a cache that rolls past T with RoPE: a band of attention within its floor, the window at L = 1 (phase 11 step 12)
go test -run '^$' -bench 'PastT|KVDrop' ./internal/gpt ./internal/nn  # an id past T, Generate's shift against Roll, at S and M; a Drop of one layer's cache (step 12, about 20 s)
LLM_LONG=1 LLM_CHARTS=tasks/11-modern go test -v -timeout 0 -run 'TestRolling$' ./internal/scaling  # M with RoPE on val past T: the window, the shift and the roll (step 12, about 5 min); TestRollSinks, where its attention goes (1 s)
go run ./cmd/fetch oasst1                      # OASST1's ready trees, 34 MB, the conversations of phase 12's fine-tune
go run ./cmd/tokenize -corpus oasst -gpt2 -out data/tokens  # OASST1's English best paths in GPT-2's ids with the chat tokens, one segment a tree (phase 12 step 3, about 1.5 s)
go test -v -run TestOASST ./internal/chat  # OASST1 as phase 12 reads it: conversations, ids, reply targets, the cut to T, the split by tree, the characters GPT-2 cuts (about 3 s)
LLM_LONG=1 go test -v -run 'TestGPT2Step$' ./internal/gpu  # a training step of GPT-2's shape on the GPU at t = 256 to 1,024 and B·t = 1,024 to 4,096, each in a process of its own: ids/s and the peak (phase 12 step 1, about 2.5 min, 10.7 GB at its largest)
LLM_LONG=1 go test -v -run 'TestGPT2Head$' ./internal/gpt2  # GPT-2's LSE(z) and ‖h‖ on Shakespeare's val, and derivation 2's predictions of three new rows (phase 12 step 1, about 2 min, 2.6 GB)
go test -v -run 'TestGPT2Weights$' ./internal/gpt2  # the size of GPT-2's weights, and η/σ_W at phase 12's four rates (step 1, about 3 s)
go test -v -run 'Grow' ./internal/gpt ./internal/gpu ./internal/recipe  # a model grown by rows at the mean: its tables, logits and bound, gradient check, the GPU's model, its checkpoint (phase 12 step 4)
LLM_LONG=1 go test -v -run 'TestGPT2Grow$' ./internal/gpt2  # GPT-2 grown by three rows at the mean, at 0 and at random, on Shakespeare's val: derivation 2's rise of the loss (step 4, about 6 min)
go test -v -run 'Padded' ./internal/gpt        # the masked pass on padded batches: each window as alone, to the bit; the gradient check with pads and weights of 0 (step 5, about 1 s)
go test -v -run 'Padded' ./internal/gpu        # the masked pass on the GPU: the CPU's floor, each window as alone, weights of 0, the gradient check (step 6, about 13 s)
LLM_LONG=1 go test -v -run 'TestGPT2PaddedStep$' ./internal/gpu  # a fine-tune's step of GPT-2's shape beside step 1's, at 4,096 padded ids (step 6, about 1 min 45 s, 10.7 GB)
go test -v -run 'Fit|Batches|Pad|Epoch|Permutation' ./internal/chat ./internal/trainer  # D7's cut, batches of a budget of padded ids, a batch padded; batches by epochs, a resume mid-epoch (phase 12 step 7)
go test -v -run 'Chat|Batched|FromBase|Replies' ./internal/recipe ./cmd/train  # a fine-tune on a small GPT-2: the corpus, the replies, the adapter, the base grown, the report, a resume to the bit on the CPU and the GPU (step 7, about 3 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestRealChatGPU$' ./cmd/train  # GPT-2 fine-tuned 30 steps on OASST1 on the GPU, val falling, resumed at step 10 to the bit (step 7, about 7 min, 10.7 GB)
go test -v -run 'Replies|Ended|Plain|Cut|Score|Draw' ./internal/chat  # D12's formats: our template and the plain one, the replies' losses as each conversation alone, a reply drawn to its end (phase 12 step 8, about 4 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestChatBaselines$' ./internal/gpt2  # GPT-2 on val's replies, plain and grown in ours: bits per byte, the ends, the stop rate at one seed; replies in checkpoints/phase12/step8/ (step 8, about 50 min, 5.6 GB)
go test -v -run 'FineTune|BestEpoch|RateReport|MaskReport|PickRate|EpochVals|Watched|ReadUpdates' ./internal/scaling  # step 9's harness of a fine-tune on a small GPT-2, and its analyses rehearsed (phase 12 step 9, about 2 s)
LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestFineTuneRate$' ./internal/scaling  # GPT-2 fine-tuned on OASST1 at 4 rates, 3 epochs each on the GPU, D11's pick, the update ratios and the move against derivation 10; files in checkpoints/phase12/rate/ (step 9, about 3 h; a minute once they are there)
LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestFineTuneMask$' ./internal/scaling  # at the rate picked, the mask against the whole conversation × 3 seeds, paired, and 50 replies of each run; files in checkpoints/phase12/mask/ (step 9, about 4.5 h; seconds once they are there)
go test -v -run '^Test(DrawAll|ChatHelpers|Forgetting|SamplerGrid|ProxiesOf|ShareRatio|PickSampler|Loops|StopRate|Lengths|RatioError|ConvText|Blind|TopRises)$' ./internal/gpt2  # step 10's instruments on made-up numbers and a small GPT-2: the replies drawn by copies at once, the sweep's rule, the stop rate's and the ratio's errors, the blind file and its grades, what forgetting counts (phase 12 step 10, under a second)
LLM_LONG=1 go test -v -run 'TestFinalReadBack$' ./internal/gpt2  # phase 12's final model, checkpoints/phase12/final.ckpt, read back: its val on the GPU, the log's to the bit (step 10, about 15 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalForgetting$' ./internal/gpt2  # what the fine-tune forgot: the four corpora's val and LAMBADA before and after, on the GPU; the new ids' share of the mass and the targets that moved most (step 10, about 12 min, 4.4 GB)
LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalSampler$' ./internal/gpt2  # derivation 11's sweep: 9 settings × 50 of val's prompts, the proxies and the rule's pick; files in checkpoints/phase12/final/sweep/ (step 10, about 40 min; seconds once they are there)
LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalStops$' ./internal/gpt2  # the stop rate at the pick: the final model's 500 replies, GPT-2's 100 in the plain template (step 10, about 36 min; seconds once they are there)
LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalGrades$' ./internal/gpt2  # 52 prompts × 2 models into blind.txt and key.json; once grades.txt is there, the rubric joined (step 10, about 8 min; seconds once they are there)
LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalReplies$' ./internal/gpt2  # val's and test's replies in bits per byte, the final model against GPT-2's plain template, paired by conversation (step 10, about 4 min, 7.5 GB)
go run ./cmd/train -base gpt2 -corpus oasst -dropout 0 -batch 1 -budget 4096 -lr 3e-5 -beta2 0.95 -wd 0 -warmup 28 \
  -epochs 3 -every 31 -clip 1 -gpu -save ft.ckpt -n 0  # phase 12's fine-tune: GPT-2 on OASST1's conversations, 3 epochs of 310 batches (D10, D11)
go run ./cmd/sample -ckpt checkpoints/phase12/final.ckpt -chat 'What is a prime?' -topp 0.95  # phase 12's chat model replies, to its <|end|> or the window's end (step 11)
go run ./cmd/studio -checkpoints checkpoints/phase12  # the studio with phase 12's final model to Load: a conversation on the Chat tab, each reply as it is drawn (phase 13 step 6), and on the Sample tab a continuation of its template, its special tokens framed
go test -v -run 'Chat|Pieces' ./cmd/sample ./internal/studio  # -chat, and the studio on a small fine-tune: loaded, sampled, scored, not resumed (step 11, about 1 s)
go test -v -run 'LoRA|Merge' ./internal/nn ./internal/gpt ./internal/gpu ./internal/recipe ./internal/scaling ./cmd/sample ./internal/studio  # LoRA: its gradient check, the start to the bit, the merge within the floor, the GPU's model, C's mask, a resume, the harness (phase 12 step 12, about 15 s)
go test -v -run 'TestRunChatResume' ./cmd/train  # a fine-tune, full and by -lora 4, resumed to the bit on the CPU and the GPU, GPT-2's other weights kept by LoRA (about 1 s)
go run ./cmd/train -base gpt2 -corpus oasst -dropout 0 -batch 1 -budget 4096 -lr 1e-3 -beta2 0.95 -wd 0 -warmup 28 \
  -epochs 3 -every 31 -clip 1 -lora 8 -gpu -save lora.ckpt -n 0  # the same fine-tune by LoRA of rank 8 beside each Proj and Out, with the chat tokens' rows of C (D14)
LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestLoRARate$' ./internal/scaling  # LoRA at 4 rates, 3 epochs each on the GPU, D11's pick; files in checkpoints/phase12/lora/ (step 12, about 2.7 h; seconds once they are there)
LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestLoRA$' ./internal/scaling  # LoRA at the pick × 3 seeds against step 9's full runs, paired, the chat rows' move, and the merge on the GPU within the floor (step 12, about 80 min; about 40 s once they are there)
go test -v ./internal/symmetry                 # phase 12c step 0: Jacobi, a model's heads and LoRAs as pairs X·Y, the moment map, the part along the orbit (under a second)
go test -v -run 'Split|ApplyDirection|MomentsPanics' ./internal/optim  # AdamW split into Moments and Apply: Step's bits, and the bits of the loop before the split (phase 12c step 1)
go test -v -run 'Balance|Watch|Shrink|AnglePath' ./internal/symmetry ./internal/scaling  # derivation 2's balance under SGD, Watch's runs to AdamW's bits on the CPU and the GPU (step 1, about 3 s)
LLM_LONG=1 go test -v -run 'TestBalance(Predictions|Checkpoints)$' ./internal/symmetry  # each head's balance on phase 8's and 12's checkpoints: predicted from their starts, then read (step 1, about 35 s)
LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestWarping$' ./internal/scaling  # S27 at seed 1 on the GPU under Watch, every step measured; files in checkpoints/phase12c/warping/ (step 1, about 7 min; seconds once they are there)
go test -v -run 'Null|Drift|FirstMoment' ./internal/symmetry ./internal/optim ./internal/scaling  # the isotropic null, at S27's shape too, Drift by hand, and on a small GPT SGD's step, a turn and momentum along the leaf (phase 12c step 2, about a second)
LLM_LONG=1 go test -v -run 'TestOrbit(Predictions|Share)$' ./internal/symmetry  # AdamW's next step along the leaf on 8 checkpoints of phases 8, 11 and 12, the GPU's passes: sin²θ first, then the shares (step 2, about 45 s each, 5.6 GB)
LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestWarpingOrbit$' ./internal/scaling  # the logged run's share along the leaf at every step, from TestWarping's files (step 2, seconds once they are there)
go test -v -run 'TestCircle|TestToy|TestW1|TestStationary|TestKramers|TestSmooth|TestSVDRoundingCycle|TestQR2' ./internal/symmetry  # phase 12c step 3's toy: its angle, Adam's symmetry to the bit, SGD's uniform law, the estimator on known diffusions, the full batch's KKT points (about 12 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestCirclePrediction$' ./internal/symmetry  # the toy's 20 long runs at η = 0.03 and 0.1: drift and noise by Kramers–Moyal, the predicted laws; files in checkpoints/phase12c/circle/ (step 3, about 5.5 min)
LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestCircleDensity$' ./internal/symmetry  # 1,000 seeds of the toy at each rate against those predictions (step 3, about 7 min)
LLM_LONG=1 go test -v -timeout 0 -run 'TestD11' ./internal/symmetry  # D11 at η = 0.1: the interventions on v̂, the laws' crossings, the drift free of the jitter's bias, its theory to second order, the pinned angle (step 3, about 22 min)
go test -v -run 'Ratio|PairRatios|Kurtosis' ./internal/symmetry  # phase 12c step 4's known answers: the ratio and the kurtosis by hand and against their Haar nulls, S's init, SGD's runs (about 3 s)
LLM_LONG=1 go test -v -timeout 0 -run 'TestPrivileged$' ./internal/symmetry  # every head of phases 8, 11 and 12 and of GPT-2: its basis against Haar's, the kurtosis of its values on val (step 4, about 40 s)
go test -v -run 'Horizontal|Rotated|Wrapped|Quantize' ./internal/symmetry ./internal/scaling  # phase 12c step 5's known answers: AdamW without its step along each orbit, Adam in a random basis per head, rounding by column against derivation 9, the harness on a small GPT (about 3 s)
LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestHorizontal$' ./internal/scaling  # S27 at seeds 1 to 5 under AdamW, Horizontal and Rotated on the GPU: val by D9's rule, ρ, kurtosis, int8 and int4; files in checkpoints/phase12c/horizontal/ (step 5, about 2 h; seconds once they are there)
go test -v -run 'TestWin' ./internal/symmetry  # phase 12c step 6's known answers: CanWin's two bounds against a margin worked out exactly, a row at the mean, witnesses read back in float32 (under a second)
LLM_LONG=1 go test -v -timeout 0 -run 'TestCanWin$' ./internal/symmetry  # which of phase 12's chat rows can win: GPT-2 grown at the mean and the final model, on val's states on the GPU and on all of ln_f's ellipsoid (step 6, about 6.5 min)
go test -v -run 'TestHungarian|TestAlign' ./internal/symmetry  # phase 12c step 7's known answers: the assignment against brute force, each gain against its definition, a symmetry planted in a small GPT found again, a fixed point, both starts and a climb of two sweeps (under a second)
LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestSeedsModulo$' ./internal/symmetry  # phase 8's three seeds aligned modulo the symmetries: distances and the loss along the straight path, before and after, beside a planted symmetry and two inits, from both of Align's starts (step 7, about a minute)
go test -v -run 'TestCache|TestKVKeep' ./internal/gpt ./internal/nn  # a cache kept from one sample to the next: 400 edits of a text on nine kinds of model against Forward, to the bit, passes between two ids, a panic, a Reset (phase 13 step 1, about 2 s)
LLM_LONG=1 go test -run '^$' -bench FirstID -benchtime 5x ./internal/gpt  # the wait for the first id at GPT-2's shape, 8 to 512 new ids after 0 to 900 held, kept against the whole prompt again (phase 13 step 1, about a minute)
go test -v -run 'Talk|Reply|Prompt|Ask|Again|Partial' ./internal/chat ./internal/tokenizer  # a conversation on ids written by hand: how a reply ends, characters cut in two, the exchanges that fit the window, a panic mid-reply; with the cache and without on a small GPT (phase 13 step 2, under a second)
go run ./cmd/sample -ckpt checkpoints/phase12/final.ckpt -talk -topp 0.95  # a conversation with phase 12's chat model: a question a line, Ctrl-D ends it (phase 13 step 3)
go test -v -run 'Talk|Limits' ./cmd/sample ./internal/chat  # -talk on a small fine-tune against a Talk on the model itself, its refusals, its times, a LoRA; the limits of a window (phase 13 step 3, about 1 s)
LLM_LONG=1 go test -v -run 'TestFinalTalk$' ./internal/gpt2  # the final model's conversation of six questions at three seeds through the cache, against Forward over the whole text, id for id (phase 13 step 3, about 90 s, 8.5 GB)
go test -v -run 'HistorySet|Pick$|StrangerArms|LastReplies|WeighHistory|PairedError|MostExchanges|Rotations|EndedWithin|TalkReplies' ./internal/gpt2  # step 4's instruments on made-up conversations: the arms of a history, what it is worth on a scorer of known losses, the rule for K, the rotations, the replies of conversations drawn by copies at once (phase 13 step 4, under a second)
LLM_LONG=1 go test -v -run 'TestHistory$' ./internal/gpt2  # what the exchange before a question is worth and what 1, 2 and 4 unrelated older ones cost, in bits a byte on val, on the GPU; derivation 5's rule against chat.LimitsOf's K (phase 13 step 4, about a minute, 4.4 GB)
LLM_LONG=1 go test -v -timeout 0 -run 'TestDepth$' ./internal/gpt2  # how often a reply ends at each turn: 60 questions in 60 conversations of four turns; files in checkpoints/phase13/history/ (phase 13 step 4, about 12 min, 8.5 GB; seconds once they are there)
go test -v -run 'Say|Repl|Talk|SlowReader|CloseAs|EventJSON' ./internal/studio  # the studio's conversation on a small fine-tune: against a Talk on the model itself, each way that a reply ends from outside, every action refused meanwhile, the routes and their stream, a race (phase 13 step 5, about 3 s)
curl -N -H 'Content-Type: application/json' -d '{"text":"What is a prime?","seed":1,"topp":0.95}' 127.0.0.1:8080/api/chat/say  # one turn with the chat model that the studio has loaded, its events as they come (phase 13 step 5)
LLM_LONG=1 go test -v -timeout 20m -run 'TestReplyTime$' ./internal/studio  # the wait for the first text of the final model's reply through HTTP, and its ids a second, by the kind of turn: at once, after a pause, recomputed; alone on the machine (phase 13 step 7, about 8 min, up to 8.5 GB)
go test -v -run 'TalksOf|Wilson|OpenName|Speakers|TurnGrades|Written' ./internal/gpt2  # step 8's instruments: the conversations drawn, a share's interval, the labels and grades that a reader writes, their sums by turn (phase 13 step 8, under a second)
LLM_LONG=1 go test -v -run 'TestWho$|TestGreeting$|TestTenTalks$' ./internal/gpt2  # what phase 12's final model can do in a conversation: who it says it is over 60 replies, 40 replies to a greeting, ten conversations of three turns graded; the Chat tab says these numbers; files in checkpoints/phase13/replies/ (phase 13 step 8, about 6 min, 7 GB; seconds once they are there)
GOMAXPROCS=1 go run ./cmd/train -cpuprofile cpu.prof -memprofile mem.prof  # the profiles of a run; on macOS read on one core (D1 of tasks/08-tinystories.md)
go tool pprof cpu.prof
```

**On Windows** (phase 12b), in PowerShell, the commands above run as they are, with a variable
set before rather than as a prefix: `$env:LLM_LONG = '1'`, and `$env:LLM_LONG = ''` to clear it.
The card's tests need NVIDIA's driver, whose `nvcuda.dll` the driver installs, and NVRTC from
the CUDA Toolkit, which sets `CUDA_PATH` (part C of `tasks/12b-cuda/machine.md`):

```powershell
nvidia-smi                                          # the card, its driver, and the newest CUDA the driver takes
$env:LLM_GPU_REQUIRED = '1'; go test -short ./...   # every test, the card's among them, none skipped for want of a GPU (about 4.5 min on the T4's machine)
go run ./cmd/train -dropout 0 -gpu                  # phase 7's run without dropout on the card (83 s on the T4)
```

The variables of the GPU's tests:

- `LLM_GPU_REQUIRED=1`: a GPU's test fails where there is no GPU, rather than skipping
  (`gpu/gputest`); every run on the card's machine sets it.
- `LLM_GPU_COPY=1`: on the Mac, Metal copies to buffers of its own, which the host does not see,
  as a card's memory is not, so that a copy a pass forgets gives wrong numbers (phase 12b step 1).
- `LLM_NVRTC`: the absolute path of NVRTC's DLL, in place of `nvrtc64_130_0.dll` and then
  `nvrtc64_120_0.dll` in `CUDA_PATH`'s `bin\x64` and `bin` (D6 of `tasks/12b-cuda.md`). A path
  that is not absolute is an error: the search path is never used, so that a DLL planted in the
  working directory is never loaded.

## Layout (directories appear as phases progress)

No `src/` (a GOPATH-era convention). Following the official Go module layout for projects
that are not libraries: programs in `cmd/`, all other code in `internal/`.

```
cmd/              # programs: fetch (phase 0), micrograd (phase 2), bigram (phase 3), plot and mlp (phase 4), studio (phase 5b), tokenize (phase 6; GPT-2's tokens in phase 10; OASST1's conversations in the chat template in phase 12), train (phase 7; -gpu in phase 10b; -norm, -act, -pos, -precision and -kv-heads in phase 11; -base, -budget, -prompt-loss and -epochs, a fine-tune, and -lora in phase 12), sample (phase 9; GPT-2 in phase 10; -chat, a chat model's reply, and a LoRA merged, in phase 12; -talk, a conversation in the terminal, in phase 13)
internal/         # library code, importable only from inside this module
  fetch/          # dataset download and checksum verification (phase 0); TinyStories and PolishStories, and the progress of a large download (phase 8); GPT-2's files at a pinned revision, and LAMBADA (phase 10); OASST1's ready trees (phase 12)
  tensor/         # tensor, matmul, RNG (phase 1); the parallel loop of every op, the buffers a layer keeps, and the NEON kernel of arm64 (phase 8); NEON's path for a product of one row, and a B read in place by its row stride (phase 9); a B past the L2 in tiles of its columns (phase 10); bf16, a format to store numbers in, rounded to nearest or stochastically (phase 11); the AVX2 kernel of amd64, and MatMulFused (phase 12b); tensortest/, the two roundings of a step, FMA32 and MulAdd32, and the product by either, for tests (phase 12b)
  micrograd/      # scalar autograd (phase 2)
  bigram/         # the bigram model, counted and learned (phase 3); the baseline of phase 4, counted over runs of a uint16 text (phase 8); the loss of each position (phase 9)
  nn/             # layers with Forward/Backward; softmax + cross-entropy, sampling (phase 4); LayerNorm, BatchNorm (phase 5); Attention, Dropout (phase 7); the sampler: temperature, top-k, top-p, its order by a radix sort, and the first n ids of a generator; the KV cache, which keeps Kᵀ, and Attention.Extend (phase 9); the losses of a batch's rows in one call (phase 10); RMSNorm, SwiGLU and rotary positions (Rotary, by Attention.Rotary), the Norm and Activation interfaces that mlp and gpt share, and the products of Linear and of attention's heads in bf16 (BF16), and heads of queries that share G heads of keys and values (NewGroupedAttention, a KV of G heads), and a KV that forgets its oldest positions (Drop), so that a cache rolls (phase 11), or its newest, so that a cache goes back to an earlier row (Keep, phase 13); the first ids of a generator up to a stop of the caller's, the end of a story or of a reply (TakeUntil, phase 12); a low-rank update beside a Linear, LoRA, and its merge into W (Linear.LoRA, Merge, phase 12)
  mlp/            # the MLP language model of Bengio 2003 (phase 4), and its deep form (phase 5); generation one id at a time (phase 9); its norms and activations through nn's Norm and Activation (phase 11)
  optim/          # SGD, Adam, AdamW, LR schedules (phase 5); their state as bytes, for a checkpoint (phase 8); an Adam's weights stored in bf16, rounded to nearest or stochastically, with the updates lost counted (BF16, phase 11); Adam's step split into Moments and Apply, so that a caller reads or changes the direction between them, and its first moment read (FirstMoment) (phase 12c)
  trainer/        # the training loop, for any model with Params, ZeroGrad, LossGrad and Loss; its log and CSV (moved from mlp in phase 7); gradient accumulation, and the state of a run that resumes it (phase 8); Accumulate, a step's micro-batches, exported for gpu's benchmark of a run's step (phase 11); batches by epochs, a permutation of train each, drawn from a seed of the epoch's own (Config.Epochs, phase 12)
  diag/           # looking inside a network: layer statistics, histograms, update ratios (phase 5); the ratios of a model of 124M weights in one copy of them (phase 12)
  recipe/         # what fixes a training run: corpus, model, optimizer, schedule; shared by cmd/mlp and cmd/studio (phase 5b); a GPT, on characters or tokens, and cmd/train (phase 7); the corpora of stories, checkpoints and the evaluation prompts (phase 8); a continuation that stops at the end of a story, the prompts' continuations at several seeds, and the report's lines of test with their standard error (phase 9); a corpus in the tokens of any tokenizer by its name, GPT-2's among them, and a part's mean loss with its error by segments (phase 10); a GPT's passes on another device, which cmd/train -gpu sets, without importing gpu (phase 10b); a GPT's norm, activation, positions and precision, bf16 products or weights (phase 11); a fine-tune: a base, GPT-2 grown by the chat tokens (Base, Run.FromBase), the chat corpus oasst cut into padded batches of a budget (Budget, Chat), the loss on the replies or on every id (PromptLoss), and the adapter of a GPT's masked passes, a batch a position (phase 12); Words and Repeats, phase 9's words and repeated 4-grams, which step 10 of phase 12 counts too; the positions that a log scores, a fine-tune's the replies' (Targets); a fine-tune by LoRA, whose optimizer and clipping take C and the adapters, C's gradient masked to the chat tokens' rows (LoRA); the replies' mean loss of a fine-tune's batches on either device, a log's val again (Chat.Loss); the rows and the window that bound every pass of a run, which a device reserves before its first step (LargestPass, phase 12b)
  studio/         # the training studio: a session that owns one model, its HTTP handlers and embedded page (phase 5b); a GPT, its score by tokens (phase 7); the page's two tabs, its help, its look and logo (phase 7b); a sample by temperature, top-k and top-p, through the cache (phase 9); GPT-2 beside the session's model, which samples and scores without training, and a score's bits per byte (phase 10, step 10); a GPT's positions, its table or RoPE, its norm, activation and heads of keys and values, and a run's passes on the GPU (phase 11); a fine-tune's checkpoint loaded, sampled and scored, not resumed, its template continued and the special tokens shown apart from the text (Drawn, Piece, phase 12); a conversation with a chat model, held by the owner and published as turns, its replies streamed as server-sent events while the session is Replying, and ended by StopReply, by the request that goes away or by Close (talk.go, phase 13); the page's third tab, Chat, which reads the turns from the server after every change and the reply's events from the body of its POST (phase 13 step 6)
  tokenizer/      # character-level and byte-level BPE, GPT-2's pre-tokenization, the tokenizer's file, bits per byte (phases 3, 6); tokentest/, the files that other packages' tests write (phase 7), in the tokens of any tokenizer (phase 10), or of segments the test encoded, such as conversations (Segments, phase 12); stories encoded on all cores (phase 8); GPT-2's tokenizer read from its vocab.json and merges.txt (phase 10); GPT-2's with the chat template's three tokens, GPT2Chat, and the ids of the special tokens told apart (IsSpecial) (phase 12); the bytes of ids, as they are drawn, turned into whole characters (Partial, phase 13)
  dataset/        # corpus loading, cleaning, splitting (by chunks from phase 4, by segments from phase 6, into ranges of positions from phase 8), the token file (phase 6), mapped (phase 8), a text as uint16 (phase 8), the stories of TinyStories and PolishStories and their split (phase 8), batching (phases 3–4, 6, 8)
  cli/            # what the programs share: a printer that keeps its first error, writing a file (phase 6), replacing one by a rename (phase 8)
  parquet/        # one column of strings from a Parquet file: the Thrift compact protocol, Snappy, the hybrid of run-length and bit-packed runs, dictionary pages (phase 8)
  safetensors/    # a strict reader of the safetensors format, which copies one tensor at a time; safetest/, the files that tests write (phase 10)
  testutil/       # helpers shared by tests: real corpora and stories, the experiment gates, a writer that fails, a row of an experiment's table and the writer of its chart, one-hot matrices, the gradient check, NaN-aware comparisons, a normal quadrature, positions and random texts, a reader of CPU profiles, the same bits at any number of workers, what a call allocates (phases 3–8); a panic's message, a generator n draws on, the directory of the checkpoints, the samples of one label of a profile, two slices of the same bits, the least of a few counts of allocations (phase 9); whether the race detector runs, the process's peak resident size, a file that cmd/fetch downloads or a skip that names its command, and the number of files the process has open (phase 10); the noise floor of a model, from its weights nudged by one ulp (phase 10b); the gradient check's step of a GPT with SwiGLU, and the floor's factor of 10 (phase 11); data gzipped, and a data directory with OASST1's ready trees (phase 12); what the process has used, on Windows too: its peak memory, its CPU time, its open files (phase 12b step 2), and the step by which the wall clock moves, a tick of the timer on Windows (step 6)
  gpt/            # the GPT: blocks of attention, windows, evaluation at a stride, sampling, and phase 7's experiments (phase 7); the cost of a training step (phase 8); generation one id at a time (phase 9); an evaluation's batch bounded by the memory its blocks keep, and the logits of chosen rows alone (phase 10); an evaluation's batches, which the GPU's model shares (phase 10b); an RMSNorm in the place of every LayerNorm, by Config.Norm, SwiGLU in the place of GELU's MLP, by Config.Act, rotary positions in the place of the table, by Config.Pos, and every product's operands in bf16, by Config.BF16, and G heads of keys and values, by Config.KVHeads, and with RoPE a sample whose cache rolls past T, a band of attention, and its losses (Roll, RollLosses) (phase 11); a vocabulary grown by rows at the mean of its table, the chat template's tokens (Grow), and batches of whole windows padded on the right with a weight on every row, the masked loss of a fine-tune (Padded, LossGradPadded, LossPadded), and a LoRA beside each Proj and Out, its adapters listed after every other parameter, merged for sampling (Config.LoRA, Adapters, Merge) (phase 12); a cache kept from one sample to the next, which runs only the ids of a prompt after what it shares with the last text, and keeps Hᵀ too (Cache, phase 13)
  gpt2/           # GPT-2 (124M) loaded into gpt.Model: config.json checked against our forward pass, each tensor by its name, the byte rows of wte permuted, the masks checked; LAMBADA as lm-eval's lambada_openai, in batches padded on the right; the tokenizer alone, for cmd/tokenize -gpt2; the prompt of a sample, which cmd/sample and the studio share (phase 10); gpt2test/, GPT-2's files of any model, which tests write, and a chat corpus beside them, of conversations it makes up (phase 12); LAMBADA on any Scorer, the GPU's too, with each passage's margin (phase 10b); its tests weigh phase 12's final model against GPT-2: the replies of val and test, the sampler's sweep, the stop rate, replies graded blind, what the fine-tune forgot (phase 12 step 10), hold its conversations through the cache against the same recomputed, and measure what a conversation's history is worth, how often a reply ends at each turn, who the model says it is, and ten conversations graded by a rubric (phase 13)
  metal/          # the GPU from Go without cgo: C called through the runtime's syscall9 by dynamic imports and trampolines, Objective-C's runtime (classes, selectors, messages, autorelease pools, NSStrings), the device; buffers over Go's own memory, MSL compiled at run time into pipelines specialized by function constants, and batches of dispatches in one command buffer, every argument checked before Metal sees it; a stub on every other platform and under purego (phase 10b)
  cuda/           # an NVIDIA GPU from Go on Windows without cgo: nvcuda.dll and NVRTC loaded by their absolute paths, their functions by versioned symbol through syscall.SyscallN, every Go pointer pinned; the card, its primary context and one stream, buffers of its memory and Go's memory page-locked, CUDA C compiled by NVRTC into modules of kernels, and batches of copies and launches, every argument checked against the card and the kernel's parameters before the driver sees it; a stub elsewhere, and a fake of the driver for its tests on every platform (phase 12b step 4); the card's warp, and a kernel's local memory, where its spills go (step 5)
  gpu/            # the GPT on the GPU: one general matrix product, C = α·op(A)·op(B) + β·C over two batch indices, every operand read in place, checked against float64 and the CPU; tiled in 8×8 simdgroup matrices at the tile of a sweep, with the CPU's bits (phase 10b); the other kernels of a step, each checked against the CPU op it replaces: its bits, the column sums by float64 in integers, or a derived bound; the GPT's evaluation on the GPU over the CPU model's memory, within derivation 6's noise floor (step 6); its training pass, with every column sum of the backward pass in one dispatch (step 7); a whole step beside the CPU's, and its profile by kind of kernel (step 8); a run's step of phase 11's family, and the kernels of RMSNorm, SwiGLU and RoPE, each within a bound derived before its numbers, and a model with any of them; the product with its operands rounded to bf16 as they load, and a model with it, within the bf16 model's floor; a model of G heads of keys and values, each product of attention's heads once for each member of a group (phase 11); the masked pass of a fine-tune on padded batches, LossGradPadded and LossPadded, each row weighed by its coefficient w_r/W, and a LoRA's six products, two forward and four backward, in the CPU's order of roundings (phase 12); the seam between all of that and a device: its Buffers, a Batch of uploads, dispatches and downloads, which a profile may cut to one kind of dispatch, and the mirrors of the weights and the gradients, with Metal behind it, on shared memory or copying; gputest/, the GPU for other packages' tests, or their skip (phase 12b step 1); CUDA behind it too: matmul.cu's plain and tiled kernels, each device with the tile of its own sweep (phase 12b step 5), and ops.cu, sums.cu and rows.cu, the other kernels, a warp a row and the column sums in the card's own float64 (step 6); the host's sides of the mirrors page-locked on a card, one upload of the weights a call of LossesAt, a run's passes refused before it past the device's memory (Reserve, Held), and D9's rule of the gradients checked in every test binary (step 7); a fine-tune's padded passes reserved by their most rows and their longest window, which need not make whole windows (step 8)
  scaling/        # the arithmetic of phase 11's experiments: the mean and the standard deviation of a few runs, Student's t and a paired comparison by D9's rule, the FLOPs of a GPT and the family of sizes, a parabola, a line and Chinchilla's law fitted by least squares (phase 11); the tokens of a budget, the two counts of N and their inverse, an isoFLOP curve's vertex, a law's best size over the family, the pooled σ of a budget's seeds (phase 11 step 3); its tests run the experiments on the GPU, each run's report, log and result in checkpoints/phase11/<experiment>/, read back rather than trained again (phase 11); and on the CPU, bf16 at GPT-2's and M's inference and fp16's range of a gradient (phase 11 step 9); three ways to train S in bf16 against float32, and the updates that bf16 weights lose (phase 11 step 10); S with fewer heads of keys and values against GPT-2's layout (phase 11 step 11); the wider M with RoPE on val past T, its window, Generate's shift and a cache that rolls (phase 11 step 12); phase 12's fine-tunes of GPT-2 on the same harness, from the base, each keeping its best epoch's checkpoint and recording its update ratios, the rate by D11's rule and the mask against the whole conversation over paired seeds, with each run's replies (phase 12 step 9); LoRA's rate and its three seeds against those runs, and its merge (phase 12 step 12); S27 under phase 12c's Watch, its optimizer wrapped by the harness (phase 12c step 1); S27 under AdamW, Horizontal and Rotated, each run's end read back: its heads' ratios, kurtosis, rounding errors and val with the attention rounded (phase 12c step 5)
  chat/           # the chat template: a conversation's turns as ids between <|user|> or <|assistant|> and <|end|>, and back; the weight of each target, 1 on the replies; OASST1's ready trees read into the English best path of each, and their split by tree; a conversation cut to its whole exchanges in a window (Fit), conversations cut into batches of a budget of padded ids (Batches), a batch as a padded pass's windows (Pad), a reply's prompt (Prompt); a Format, our template or the plain one of GPT-2's baseline (Plain), conversations cut to fit every format (Cut), the losses of their replies and ends as each alone (Score), a reply drawn until its format's end (Draw), the template's own three tokens (Added) (phase 12); a conversation: its turns as the ids read and drawn, the prompt cut to the whole exchanges that leave the reply room, a reply streamed as text until it ends, is halted or fills the window (Talk, Limits), and the limits of a window, which every program shares (LimitsOf) (phase 13)
  symmetry/       # the pairs X·Y of a GPT's heads and LoRAs, on which GL(k) acts without changing the function: read out and put back (Heads, Put, LoRAs), the moment map N(U), which a gradient's is 0, and its part in RoPE's algebra, the part of a velocity along the compact orbit, O(k) or RoPE's torus, in closed form (Orbit); cyclic Jacobi for eigenvalues and the SVD, and Haar's orthogonal matrices, in float64 (phase 12c); a step's change of a pair's balance in derivation 2's three parts (BalanceStep), and Watch, an Adam's steps taken unchanged and measured (phase 12c step 1); what a step puts along the leaf beside its first moment's and the isotropic null (Drift, Null), which Watch records too (phase 12c step 2); a toy pair whose leaf is a circle, its AdamW and its angle (Toy, ToyRun, Angle), and the law of an angle on a circle: histograms, W₁, Kramers and Moyal's drift and noise, the stationary law of a diffusion (Hist, W1, KramersMoyal, Stationary) (phase 12c step 3); whether a head's basis is privileged: a Gram matrix's diagonal against a Haar basis's, and the kurtosis of a head's value coordinates on text (Ratio, PairRatios, RatioNull, Kurtosis, ValueKurtosis) (phase 12c step 4); AdamW without the part of its step along each pair's orbit (Horizontal), Adam in a random Haar basis of each pair (Rotated), and a matrix rounded by output column to b bits beside derivation 9's prediction of its error (Quantize) (phase 12c step 5); which rows of a head can win behind its LayerNorm, a point where a row's margin is positive or weights of the others whose bound shows it never is (CanWin) (phase 12c step 6); two runs of one recipe aligned modulo the symmetries, the stream's coordinates, the heads and the MLP's units by our own Hungarian method and each head by its Procrustes (Align, Alignment, Hungarian) (phase 12c step 7)
  plot/           # CSV → SVG charts (phase 4+)
tasks/            # the phase notes: a private repository of its own (tolk-notes), ignored here
book/             # the book's manuscript: a private repository of its own, ignored here
site/             # the site, szymonwalczak.dev: a public repository of its own (szwalczak.github.io), ignored here
assets/           # the logo's originals, from which the studio's and the site's copies are scaled (phase 7b); the README's picture of the studio
data/             # downloaded datasets, and in data/tokens/ the tokenizers and token files made from them (phase 6), not in git
checkpoints/      # saved weights, not in git
```

## Tasks

- `ROADMAP.md`: the overall plan and phase status.
- `tasks/NN-<name>.md`: a detailed plan for one phase, created when the phase starts.
  Contains goals, a checklist, derivations and takeaways.
- `tasks/` is a repository of its own, private, which this one ignores: commit a phase's
  notes there (`git -C tasks …`) beside the code's commit here.
- When a phase is finished, update its status in the ROADMAP.

## Hardware

Apple M3 (4 P-cores + 4 E-cores, and a GPU of 10 cores), 16 GB of memory that the CPU and the
GPU share. The CPU is the default of every program and the GPU's oracle; since phase 10b,
`cmd/train -gpu` runs a GPT's passes on the GPU, about five times faster (`tasks/10b-gpu.md`).
All model-size and training-time estimates are made for this machine.

A machine of tests, not of work (phase 12b): AWS's g4dn.xlarge under Windows Server 2025, two
cores of a Xeon Platinum 8259CL with AVX2 (4 threads), 15.8 GiB, and an NVIDIA T4 of 16 GB on
PCIe. It is stopped between sessions, and every run on it is one archive, one script and one log
(`tasks/12b-cuda/machine.md`). Its card runs a training step at 0.84–0.91 of the M3's GPU: the
passes run faster there, but AdamW on its two cores runs 7–8 times slower than on the M3's eight.
