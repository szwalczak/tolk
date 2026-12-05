# Tolk

A language model built from scratch in Go, to understand how language models work: the
matrix product, autograd, a tokenizer, a transformer, its training on the CPU and on the
GPU, and fine-tuning. Understanding comes before speed. Each layer's forward pass and gradient are
derived on paper before they are written. Every gradient is checked against finite differences.

[The site](https://szymonwalczak.dev/tolk/) ·
[the book, *LLMs in Go. From scratch*](https://leanpub.com/llmsingofromscratch) ·
[Sponsor](https://github.com/sponsors/szwalczak)

![The training studio: a GPT's recipe on the left; its run and its losses charted on the right](assets/studio.png)

*The training studio, a local page served by Go: a GPT of 208,320 parameters trained on
Shakespeare's plays character by character, on the GPU, in 38 seconds.*

Tolk is the name of the models trained here. The word means "interpreter" in Dutch, Swedish,
Danish and Norwegian, from a Slavic root (*tъlkъ*, "interpretation").

## Constraints

- Go and its standard library only: no dependencies in `go.mod`, no cgo, no Python.
- No ready-made numerics (BLAS, gonum, PyTorch). The matrix product and its NEON kernel,
  the layers and their backward passes, the optimizers and the tokenizer are written here.
- The GPU is reached without cgo too. `internal/metal` calls Metal through the Go runtime's
  dynamic imports, and the kernels are our own MSL.
- No external numerical oracle. Correctness comes from gradient checks and from GPT-2's
  (124M) weights: loaded into our model, they give the greedy text of Hugging Face's
  example and the score that lm-eval gives GPT-2 on LAMBADA.

## Where it stands

Phases 0 to 12 are done:
- tensors and a scalar autograd;
- a bigram model, an MLP and a GPT, with BPE;
- training on TinyStories, in English and Polish;
- sampling with a KV cache;
- GPT-2's weights;
- the GPU through Metal;
- RoPE, RMSNorm, SwiGLU and small scaling laws;
- GPT-2 fine-tuned into a chat model on OpenAssistant's conversations, and LoRA;
- a research side phase, 12c: what AdamW does along the symmetries of a GPT's heads, where the
  loss cannot see.

Next come phase 12b, the GPU's work on NVIDIA cards under Windows, and a conversation with the
chat model, in the studio and then on the desktop. Later phases train Little Tolk, a small
Polish and English model, and put it in a desktop app. The plan and the status of each phase are
in [ROADMAP.md](ROADMAP.md).

## Running it

It needs Go 1.27. `go.mod` pins 1.27.3, and `GOTOOLCHAIN=auto` fetches it.

The CPU path is plain Go, with a NEON kernel on arm64. The GPU path needs macOS on Apple
silicon. The times and sizes in the notes were measured on an Apple M3 with 16 GB.

```sh
go run ./cmd/fetch    # the datasets and GPT-2's weights into data/, each checked by its SHA-256 (about 2.7 GB)
go test -short ./...  # the tests, without the experiments (about a minute)
go run ./cmd/studio   # the training studio: a local page to build, train, watch and sample a model
go run ./cmd/sample -gpt2 -prompt 'I enjoy walking with my cute dog' -temp 0 -n 40  # GPT-2's weights in our code
```

[CLAUDE.md](CLAUDE.md) lists every command, with its time and memory.

## How it is made

Claude, Anthropic's model, writes the code and derives the math behind it, in Claude Code.
Szymon Walczak designs the plan, reviews each step and verifies its results. Each step ends
with something that runs: a test, a benchmark or a falling loss.

## The phase notes

Comments, tests and error messages cite derivations and decisions in `tasks/NN-*.md`, for
example "D7 of tasks/10b-gpu.md". Those files are the notes of each phase: its derivations,
experiments and takeaways. For now they are kept in a private repository, as the raw material of a
book, *LLMs in Go. From scratch*.

## The book

*LLMs in Go. From scratch* follows Tolk step by step: the math derived by hand, the Go code that
mirrors it, and an experiment you can run. It is published
[on Leanpub](https://leanpub.com/llmsingofromscratch) chapter by chapter, while it is being written.

## Support

Tolk is free and open. [Sponsorship on GitHub](https://github.com/sponsors/szwalczak) pays for
what it costs beyond time: Claude, which writes the code; Apple's developer program, to sign the
desktop app; the domain; and later, GPU hours for a larger model.

## Contributing

Issues and Discussions are welcome. Pull requests are not accepted for now; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT; see [LICENSE](LICENSE). The datasets and GPT-2's weights are not part of this
repository. `cmd/fetch` downloads them, and each keeps its own license.
