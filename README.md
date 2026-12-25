# MLX Runner

**Run MLX models on your Mac. Natively, fast, with nothing in between.**

A native macOS app for discovering, downloading and chatting with **MLX models from Hugging Face**, in the spirit of LM Studio. It is written entirely in Swift, with its own Metal inference engine. Made by [21no.de](https://21no.de).

**[Download at mlx-runner.21no.de](https://mlx-runner.21no.de)**: a `.dmg` for Apple silicon Macs (macOS 15+) and the `mlxr` command-line tool. Every release ships an Ed25519-signed `SHA256SUMS` and signed build provenance; see [verifying a download](#verifying-a-download).

![MLX Runner](site/assets/screenshot-chat.jpg)

- **Zero third-party dependencies.** The project uses the Swift standard library and Apple's system frameworks only: SwiftUI, AppKit, Foundation, Metal, Network, CryptoKit and Security. It has no SwiftPM packages, no vendored code and no Python.
- **Native MLX format.** It reads MLX-community repos directly: `safetensors` plus MLX affine quantization at 2, 3, 4, 5, 6 or 8 bits, with group sizes of 32, 64 or 128.
- **Fast.** Hand-written Metal kernels cover every layer:
  - fused decode matvecs
  - simdgroup-matrix GEMMs for prefill
  - flash attention
  - KV-cache prefix reuse across chat turns
  - sparse decode attention at long contexts (on by default from 5,128 tokens)
  - Sieve, an opt-in screen of the output layer: up to 15% faster decode on a fitted model
- **Signed updates.** "Check for Updates…" installs a new release only after its Ed25519 signature, its SHA-256 and the app's code signature all verify, then swaps it in atomically and restarts.

> **On "native MLX support" with "no external dependencies":** Apple's `mlx-swift` is a third-party package, so it is not used. MLX Runner runs MLX *models* with an engine written from scratch on Metal instead. It loads the same files `mlx-lm` uses, so any compatible `mlx-community` repo works without conversion.

## Install

1. Download `MLX-Runner-<version>-macos-arm64.dmg` from [mlx-runner.21no.de](https://mlx-runner.21no.de) or the [releases page](https://github.com/BackendStack21/mlx-runner/releases/latest).
2. Open it and drag **MLX Runner** to Applications.
3. The app is ad-hoc signed, not notarized by Apple, so the first launch needs one extra step: right-click the app and choose **Open**, or run
   `xattr -dr com.apple.quarantine "/Applications/MLX Runner.app"`.

Later versions arrive through **MLX Runner → Check for Updates…**. The app checks GitHub at launch and every 6 hours; turn that off in Settings.

The CLI on its own (no app needed; [the landing page](https://mlx-runner.21no.de/#cli-install) fills in the latest version):

```bash
curl -LO https://github.com/BackendStack21/mlx-runner/releases/download/v<version>/mlxr-<version>-macos-arm64.tar.gz
tar -xzf mlxr-<version>-macos-arm64.tar.gz
sudo mkdir -p /usr/local/bin
sudo install -m 755 mlxr-<version>-macos-arm64/mlxr /usr/local/bin/mlxr
```

A browser download is quarantined by macOS and the binary won't start until you run `xattr -d com.apple.quarantine /usr/local/bin/mlxr`. From 2.0 on the CLI updates itself: run `mlxr upgrade` (`sudo mlxr upgrade` when it is installed in `/usr/local/bin`). 1.x has no upgrade command, so repeat these steps once to move to 2.0.

### Verifying a download

```bash
shasum -a 256 -c SHA256SUMS --ignore-missing                       # checksums
gh attestation verify MLX-Runner-<version>-macos-arm64.dmg --repo BackendStack21/mlx-runner   # build provenance
```

`SHA256SUMS.sig` is a raw Ed25519 signature of `SHA256SUMS` by the key in [`packaging/update-key.pub`](packaging/update-key.pub); the in-app updater refuses anything it doesn't verify.

## Features

**Discover**
- Search the Hugging Face Hub for MLX models (`library: mlx`), sorted by downloads, likes, trending or recency.
- Every result shows its exact architecture (read from `config.json`) and its quantization. A "Runnable only" filter hides models the engine can't run.
- A "Recommended for this Mac" strip lists curated picks that fit your memory.
- The detail pane shows the model card, download size, and a check of whether the model fits in memory.

**Downloads**
- Background downloads with progress, speed and cancel.
- Interrupted downloads resume with HTTP range requests, and every LFS file is checked against its SHA-256 from the Hub.
- A Hugging Face token (Settings) is stored in the Keychain and only ever sent to huggingface.co hosts, never to the CDN a download redirects to. The gated-model path hasn't been tested against a real gated repo.

**My Models**
- A card grid of installed models with load, eject, delete and "Show in Finder".
- Models already in your `~/.cache/huggingface/hub` (for example from `mlx-lm`) are picked up automatically.

**Chat**
- Streaming responses with Markdown rendering: headings, lists, tables, quotes, and code blocks with syntax highlighting and copy.
- Qwen3 and Qwen 3.5 thinking mode: reasoning appears in a collapsible "Thought for N s" block. A per-model toggle turns it on or off; each model starts with its own default (Qwen3.5 0.8B and 2B answer directly, as their model cards advise).
- Live tok/s while generating. Each reply also shows tok/s, token count and time to first token.
- A context meter shows how full the model's context window is, and the chat marks where older messages were left out to fit. A reply that stops early says why (reply limit, full context) and offers to raise the limit.
- Sending with no model loaded loads the last one used. Optionally (Settings), the last model loads and the local server starts when the app opens.
- Edit and resend, regenerate, copy, a per-chat system prompt, and searchable, persistent chat history grouped by day, with undo for a deleted chat.
- Keyboard shortcuts for the common actions (⌘L load a model, ⌘R regenerate, ⇧⌘] / ⇧⌘[ switch chats), VoiceOver labels and actions throughout, and Reduce Motion support.
- An inspector panel for temperature, top-p, top-k, min-p, repeat penalty, max tokens, context length, draft model, long-context sparse attention and Sieve.
- Sieve (off by default): a switch in the inspector and a **Fit** button that fits the loaded model once. On a fitted model decode is up to 15% faster and output changes slightly; see [Performance](#performance).

**Local Server**
- OpenAI-compatible: the Responses API (`POST /v1/responses`, with typed streaming events), Chat Completions (`developer` role, content parts, `max_completion_tokens`, `stream_options.include_usage`), legacy Completions, and `/v1/models`.
- Qwen3 and Qwen 3.5 thinking is returned as `reasoning_content` (Chat Completions) or a `reasoning` item (Responses). A request that doesn't set `enable_thinking`, `chat_template_kwargs.enable_thinking` or a reasoning effort gets the model template's default.
- Tool calling (function tools) in both APIs, streaming and non-streaming, for Qwen2.5, Qwen3, Qwen 3.5, Llama 3.1+ and Mistral v0.3 models. Prompts are rendered in each model's native tool format, checked byte for byte against the official chat templates and `mistral-common`. `tool_choice` supports `auto`, `none`, `required` (the function name is constrained to the tools you defined) and a named function. `parallel_tool_calls` and the full call → `tool` result → answer loop are supported. Models without a tool format (Phi-3.5, Gemma) answer tool requests with a 400.
- Features it can't honour (JSON mode, images, logprobs, built-in tools such as web search) are rejected with an OpenAI-style 400 instead of being silently ignored.
- Safe by default: binds to localhost, rejects other `Host` headers (DNS rebinding) and unknown browser `Origin`s, accepts JSON bodies only, and enforces timeouts plus connection, queue and size limits. An API key is optional on localhost and required in LAN mode.
- Includes a request log.

**Reliability and security**
- Model files are untrusted input: safetensors headers, tensor offsets, config dimensions, token ids and every weight shape are validated before anything reaches the GPU.
- Chat message text is tokenized as plain text, so a message can't inject control tokens and forge turns.
- Links in model cards and replies open only for https (with a confirmation for non-Hugging Face hosts) and mailto.
- Chat history is never overwritten if it can't be read; it is saved on send and on quit.
- A memory guard refuses models that won't fit in GPU-addressable memory, with a clear message; the model already loaded stays loaded.
- Long chats are trimmed to fit the context window, oldest turns first. The system prompt and the latest message are always kept.
- Cancellation is per request, so the server and the chat UI never cancel each other.
- Errors such as a gated model, a network failure, a full context or an unsupported architecture surface in the UI.

## Supported models

| `model_type` | Verified checkpoint | Notes |
|---|---|---|
| `qwen3` | Qwen3-0.6B-4bit | per-head q/k RMSNorm, thinking toggle |
| `qwen2` | Qwen2.5-0.5B-Instruct-4bit | q/k/v biases |
| `llama` | Llama-3.2-1B-Instruct-4bit | Llama-3 RoPE scaling |
| `mistral` | Mistral-7B-Instruct-v0.3-4bit | SentencePiece BPE + byte fallback |
| `phi3` | Phi-3.5-mini-instruct-4bit | fused qkv / gate_up, LongRoPE |
| `gemma` | gemma-1.1-2b-it-4bit | (1 + w) RMSNorm, GeGLU, scaled embeddings |
| `gemma2` | gemma-2-2b-it-4bit | sandwich norms, attention and final-logit soft-capping, sliding window |
| `gemma3_text`, `gemma3` | gemma-3-1b-it-qat-4bit, gemma-3-270m-it-4bit | q/k norms, 5:1 sliding/global layers with their own RoPE bases; `gemma3` multimodal exports run their language model |
| `gemma4`, `gemma4_text` | gemma-4-e2b-it-OptiQ-4bit | head dims 256/512, proportional RoPE, KV sharing across layers, per-layer input embeddings, mixed 4/8-bit layers |
| `gemma4_unified` | gemma-4-12B-it-OptiQ-4bit | as above, K = V in the global layers; the vision part of the export is ignored |
| `qwen3_5`, `qwen3_5_text` | Qwen3.5-0.8B-4bit, Qwen3.5-2B-4bit, Qwen3.5-4B-4bit | hybrid: Gated DeltaNet linear attention (a recurrent state, no KV cache) in 3 of every 4 layers, gated full attention with partial RoPE in the rest; thinking toggle (off by default on the 0.8B and 2B, as in their templates); the vision part of the export is ignored |

Each checkpoint above passes end-to-end generation and the prefill-versus-decode consistency test; the Gemma and Qwen 3.5 checkpoints also match mlx-lm's logits position by position (teacher-forced: the same argmax at every position, within 0.05 of a float32 mlx-lm run; Qwen3.5-0.8B within 0.004). Other models of the same type, such as larger Qwen3, Qwen2.5-Coder or other Llama 3 fine-tunes, should work too, unless they need a feature that isn't implemented.

## Limitations

- **Unsupported model types:** mixture-of-experts (Mixtral, Qwen3-MoE, Gemma 4 26B-A4B, Qwen 3.5 MoE), Gemma 3n, and the vision and audio parts of multimodal models (Gemma 3 and Gemma 4 exports run as text-only). Discover marks unsupported types as not runnable.
- **Gemma:** no tool calling and no Gemma 4 thinking mode (Gemma 4 runs with thinking off, its template's default). Sliding-window layers keep a ring of window + 512 K/V rows, so a chat whose shared prefix with the previous request ends more than 512 tokens before that request's end is processed from the start instead of reusing the cache.
- **Qwen 3.5:** tool calls use its XML format (`<tool_call>` holding `<function=…>` and one `<parameter=…>` per argument); the server renders tools and history as its template does and returns the calls as OpenAI `tool_calls`, typed by each tool's parameter schema. No multi-token prediction. Its linear-attention layers keep a recurrent state that, unlike a KV cache, cannot be rolled back: the engine saves a checkpoint of it 8 tokens before the end of each prompt, so a chat follow-up (or a regenerated reply) resumes from there. A request that diverges from the previous one earlier than that is processed from the start. Speculative decoding (prompt lookup or a draft model) is off for these models. With Think turned on, the 0.8B and 2B often keep thinking without reaching an answer, as Qwen's model cards warn (Qwen recommends a presence penalty, which the engine does not implement yet); they answer directly by default.
- **Chat templates:** the prompt format is detected (ChatML, Llama 3, Mistral, Phi-3, Gemma, Gemma 4) rather than executed as Jinja, so a model with an unusual template may get a near-match format.
- **Prefill speed:** about 259 tok/s on a 7B model on an M2 Pro, against about 305 for mlx-lm on the same files. The pure-FP32 `128×64` GEMM tile with fused `q/k/v` and `gate/up` projections reaches about 3.7 TFLOPS (3.76 TFLOPS on Llama 3.2 1B, 3.74 on Qwen3 0.6B); medium prompts around 128 tokens use a `32×64` tile, and shorter prompts use `32×32` or `8/16`-token tiles. Long prompts fall further behind, because prefill attention grows with the prompt: at 30K tokens mlx-lm prefills 1.4–2× faster (Mistral 7B: 107 against 202 tok/s, so 280 s against 149 s for the prompt). See [docs/sparse-decode-attention.md](docs/sparse-decode-attention.md#against-mlx-lm).
- **Long-context decode against mlx-lm:** with sparse attention (the default) decode is level with mlx-lm at 8K on 7–14B models and 1.4–2.4× faster at 30K. Dense decode (`--sparse off`) is 3–11% behind mlx-lm on 7–14B models.
- **Speculative decoding is opt-in and, for now, slower.** Prompt lookup (`mlxr run --spec`) and a draft model (`mlxr run --draft <model|auto>`, or the app's "Draft model" setting) both verify exactly, so greedy output is identical to a plain run. But verifying 3–8 drafted tokens costs about three decode steps on this GPU (the batched kernel is ALU-bound, see CHANGELOG 1.3.0), verifying 2 costs about 1.5, and Qwen3 0.6B's drafts for Qwen3 8B are accepted about 45% of the time on chat text: Qwen3 8B generates at 28 tok/s with the draft instead of 38. Both stay off by default until the verify kernel pays for them.
- **Sieve is opt-in and changes output.** After `mlxr sieve <model>` has fitted a model once (one to six minutes), `--sieve balanced` (or the inspector's Sieve switch) screens the output layer with a low-rank sketch and computes exact scores for the likeliest rows only (SVD-softmax with a basis fitted to the model). Decode is 8–15% faster on models up to 4B with a large vocabulary, 4% on Qwen3 8B and under 1% on Phi 3.5 mini and Mistral 7B; the likeliest token is kept in 99.5–100% of test states (see [Sieve](#sieve) under Performance). Benchmark scores, perplexity, other sampler settings and long contexts were not measured. Models over 8B could not be fitted on 16 GB, and Sieve is not used with a draft model or prompt lookup. Off by default; without it nothing changes. See [docs/sieve-head.md](docs/sieve-head.md).
- **Sparse decode attention changes output at long contexts.** It is on by default from 5,128 tokens of context, where each new token attends to the first and latest tokens and the 2,048 earlier ones that score highest. That makes decode 1.4–3× faster at 30K, but greedy output is no longer identical to dense decode: perplexity on real text rises by at most about 3% on every model measured except Gemma 4 E2B (+8% at 30K) and Gemma 1.1 (+3.6% at 7K). Turn it off in the inspector's Long context section, with `--sparse off`, or with `MLXR_SPARSE_ATTN=0`. See [docs/sparse-decode-attention.md](docs/sparse-decode-attention.md).
- **Glass effects:** set `MLXRUNNER_NO_GLASS=1` to use plain materials instead of Liquid Glass.

## Performance

Measured with `mlxr bench` on an **M2 Pro (16 GB)**. Decode is measured with greedy sampling, as generation runs it: the token is selected on the GPU and the next step is queued before the current one is read back, so these are also the rates the app and `mlxr run` reach. Sieve is off in every table except the one under [Sieve](#sieve). The tables were measured for different releases, so a model's figure can differ between them by run-to-run variation (Qwen3 0.6B: 302 tok/s here, 288 in the Sieve session); compare within a table.

| Model (4-bit) | Weights | Prefill (512 tok) | Decode @16 | Decode @1K ctx |
|---|---|---|---|---|
| Qwen2.5 0.5B Instruct | 278 MB | 4,270 tok/s | 343 tok/s | 278 tok/s |
| Qwen3 0.6B | 336 MB | 3,186 tok/s | 302 tok/s | 244 tok/s |
| Llama 3.2 1B Instruct | 695 MB | 1,814 tok/s | 210 tok/s | 196 tok/s |
| Phi-3.5 mini | 2.15 GB | 487 tok/s | 70 tok/s | 61 tok/s |
| Mistral 7B v0.3 | 4.08 GB | 259 tok/s | 41.0 tok/s | 39.3 tok/s |
| Gemma 3 1B (QAT) | 732 MB | 2,125 tok/s | 187 tok/s | 177 tok/s |
| Gemma 3 4B | 2.56 GB | 498 tok/s | 67 tok/s | 62 tok/s |
| Qwen3.5 0.8B | 424 MB | 2,891 tok/s | 256 tok/s | 249 tok/s |
| Qwen3.5 2B | 1.06 GB | 1,158 tok/s | 133 tok/s | 130 tok/s |

**Compared with mlx-lm.** Same weight files on the same M2 Pro, mlx-lm 0.32.2 (mlx 0.32.4), one run each. Decode is 128 tokens at a short context for MLX Runner and `stream_generate` for mlx-lm, with greedy sampling. Prefill is a timed raw forward of 512 tokens from an empty cache.

| Model (4-bit) | Decode: MLX Runner | mlx-lm | Prefill 512: MLX Runner | mlx-lm |
|---|---|---|---|---|
| Qwen3 0.6B | 302 tok/s | 260 | 3,186 tok/s | 2,340 |
| Qwen2.5 0.5B | 343 | 296 | 4,270 | 4,030 |
| Llama 3.2 1B | 210 | 205 | 1,814 | 1,720 |
| Gemma 3 1B | 187 | 181 | 2,125 | 2,010 |
| Gemma 2 2B | 94 | 113 | 782 | 791 |
| Gemma 1.1 2B | 78 | 81 | 763 | 868 |
| Gemma 4 E2B | 73 | 76 | 809 | 639 |
| Phi-3.5 mini | 70 | 66 | 487 | 572 |
| Mistral 7B | 41.0 | 41.2 | 259 | 305 |
| Qwen3.5 0.8B ¹ | 256 | 254 | 2,891 | 2,420 |
| Qwen3.5 2B ¹ | 133 | 136 | 1,158 | 1,030 |
| Qwen3.5 4B ¹ | 62.3 | 65.7 | | |

¹ Medians of three (0.8B), two (2B) or one (4B) rounds that alternate the two engines, against `mlx_lm.benchmark` (128 generated tokens after a 16-token prompt; its prefill figure is `prompt_tps` at 512 tokens, which reads higher than a raw forward). At 1,024 tokens of context the 0.8B decodes at 260 tok/s against 245 (+6%), and a 256-token chat reply runs at 269 tok/s against 252 for `mlx_lm.generate` (+7%).

MLX Runner decodes faster on the smallest Qwen models (Qwen3.5 0.8B by 6–7%) and Phi-3.5, is close on most others (Qwen3.5 2B is 2% behind, the 4B 5%), and is well behind on Gemma 2. It prefills 512 tokens faster on Qwen3 and Gemma 4 and is behind on Gemma 1.1, Phi-3.5 and Mistral 7B. At 128 tokens, where the 32×32 tile runs, mlx-lm prefills 4–36% faster on every model except Gemma 4, which is level.

**Against Ollama and mlx-lm.** `swift scripts/bench-compare.swift` runs the same prompt through the release `mlxr`, a running Ollama server and an mlx-lm install, all on MLX with the same weights (it imports the MLX model directory into Ollama once, which keeps the quantization and uses Ollama's MLX runner), and prints prefill and decode speeds: the median of three runs, greedy, no repetition penalty. `--help` lists the options. Qwen 3.5 4B (mlx-community 4-bit, 3.03 GB), 490-token prompt, 256 generated tokens, M2 Pro (16 GB):

| Engine | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| MLX Runner 2.0.0 | 403 | 62.1 |
| Ollama 0.40.15 (MLX runner) | 378 | 64.4 |
| mlx-lm 0.32.2 (mlx 0.32.4) | 375 | 64.3 |

Ollama's own `qwen3.5:4b` build uses nvfp4 weights (3.97 GB) and decodes at 45.9 tok/s on the same machine (`--ollama-model qwen3.5:4b`). Each tool reports its own figures.

### Sieve

Sieve is opt-in (2.2.0): a 4-bit low-rank sketch scores every vocabulary row, and the output layer's own score is computed only for the likeliest rows. Each model is fitted once with `mlxr sieve <model>` (one to six minutes, 9–58 MB next to the model). It changes output, so the table gives both sides: decode speed with `MLXR_BENCH_DECODE=1 mlxr bench` at 16 tokens of context (median of three alternating dense and Sieve runs, same M2 Pro, 2026-11-12), and what the fit and a generation comparison measured. A tenth model, a second quantization of Qwen3 0.6B, is in the doc.

| Model (4-bit) | Vocabulary | Dense | Sieve | Gain | Gain, default sampler | Likeliest token kept | Tokens changed, default sampler |
|---|---|---|---|---|---|---|---|
| Gemma 3 1B (QAT) | 262K | 188.1 tok/s | 216.5 tok/s | +15.1% | +14.9% | 99.51% | 0.22% |
| Qwen3.5 0.8B | 248K | 254.8 | 286.3 | +12.4% | +12.4% | 99.61% | 0.29% |
| Gemma 4 E2B OptiQ | 262K | 73.3 | 82.2 | +12.1% | +12.2% | 99.90% | 0.07% |
| Llama 3.2 1B | 128K | 202.4 | 219.6 | +8.5% | +8.3% | 99.95% | 0.19% |
| Qwen3 0.6B | 152K | 287.9 | 311.6 | +8.2% | +7.9% | 100.00% | 0.20% |
| Qwen3.5 4B | 248K | 61.8 | 66.8 | +8.1% | +8.1% | 99.85% | 0.07% |
| Qwen3 8B | 152K | 38.3 | 39.8 | +3.9% | +3.9% | 100.00% | 0.00% |
| Phi-3.5 mini | 32K | 70.2 | 70.8 | +0.9% | +0.7% | 99.71% | 0.15% |
| Mistral 7B v0.3 | 33K | 41.1 | 41.4 | +0.7% | +0.2% | 100.00% | 0.00% |

- **Dense, Sieve, Gain:** greedy decode (temperature 0, no repetition penalty). **Gain, default sampler:** the same comparison with the app's sampler (temperature 0.7, top-k 40, top-p 0.95, repetition penalty 1.05). At 1,024 tokens of context the gains are within 2 points of these, lower on most models (Gemma 3 1B +13.7%, Qwen3 0.6B +6.5%).
- **Likeliest token kept:** measured by the fit on up to 2,048 held-out test states. The fit raises its rank until this reaches 99.5%, so those states take part in that one choice and in nothing else.
- **Tokens changed:** ten prompts answered dense and with Sieve under three seeds, up to 96 tokens each; answers that changed, divided by the tokens compared up to each first change. Dense against itself was identical every time.

The gain follows the output layer's share of a step: large on a small model with a large vocabulary, and not worth turning on for Phi-3.5 mini or Mistral 7B. No benchmark score, perplexity or long-context run was measured with Sieve on, and other sampler settings (higher temperatures, top-p or min-p without top-k) were not measured either. [docs/sieve-head.md](docs/sieve-head.md) has the full tables, the method and the limits.

**The 7B ceiling.** Decoding one token reads every weight once, so speed is capped by memory bandwidth. This M2 Pro measures 197 GB/s with a plain read kernel, which caps a 4.08 GB model at about 48 tok/s. MLX Runner reaches 41.0 tok/s, about 85% of that cap. Reaching 50+ tok/s on a 4-bit 7B model therefore needs one of: a Mac with more bandwidth (M-series Max chips have about 400 GB/s), a 3-bit model (which would raise the ceiling to about 60 tok/s, but only 4-bit has an optimized decode kernel so far), or speculative decoding (see Limitations).

Loading copies the weights once, in file order, into a page-aligned Metal buffer (MLX writes `safetensors` without the 16-byte alignment the kernels' vector loads need), then releases the file mapping, so the GPU holds exactly one copy: about 0.5 s for the small models, 3 s for Mistral 7B and 11 s for the 9 GB Gemma 4 12B from the page cache (25 s from disk). Those figures include a warm-up pass.

## Build and run

Requirements: Apple Silicon, macOS 15 or newer, and Xcode or its command-line tools (Swift 6).

```bash
make app        # builds "build/MLX Runner.app" (release, ad-hoc signed, with icon)
make run        # builds and opens it
make test       # runs the test suite
make cli        # builds the `mlxr` command-line tool
```

You can also run the app without bundling it: `swift run -c release MLXRunner`.

Models are stored in `~/Library/Application Support/MLX Runner/models/<org>/<repo>`.

## Command line (`mlxr`)

`mlxr` follows Ollama's command line: the same verbs, flags, help layout and `Error:` messages, on the
app's model library. Model names are Hugging Face repos (`mlx-community/Qwen3-4B-4bit`) or the short
Ollama aliases the built-in catalog knows. Results go to stdout; progress, stats and errors go to stderr.

```bash
mlxr                                        # prints help
mlxr search qwen3                           # search MLX models on the Hub
mlxr pull mlx-community/Qwen3-4B-4bit       # download into the app's library (`download` still works)
mlxr list                                   # installed models (alias: ls)
mlxr show mlx-community/Qwen3-4B-4bit       # architecture, context length, quantization, capabilities
mlxr run mlx-community/Qwen3-4B-4bit        # interactive chat (slash commands: /? lists them)
mlxr run mlx-community/Qwen3-4B-4bit "Explain RoPE" --max 300 [--temp 0.7] [--think|--no-think]
mlxr rm mlx-community/Qwen3-4B-4bit         # remove a model; `cp` copies, `ps` and `stop` list and unload
mlxr serve mlx-community/Qwen3-4B-4bit --port 1234     # OpenAI-compatible server (--lan prints an API key)
mlxr run mlx-community/Qwen3-8B-4bit --draft mlx-community/Qwen3-0.6B-4bit   # speculative decoding (or --draft auto)
mlxr sieve mlx-community/Qwen3-0.6B-4bit   # fit Sieve once for this model (--info shows the fit, --remove deletes it)
mlxr run mlx-community/Qwen3-0.6B-4bit "Explain RoPE" --sieve balanced   # faster decode on a fitted model; changes output (also on serve)
mlxr completion zsh                         # shell completions (zsh, bash)
mlxr upgrade                                # update mlxr in place, verified against the signed SHA256SUMS (alias: update; --check only looks; `sudo mlxr upgrade` when installed in /usr/local/bin)
```

Reproducible output (greedy): `mlxr run <model> "Explain RoPE" --temp 0 --repeat-penalty 1 --seed 42 --max 256`. Use these
flags for every benchmark or correctness comparison. `--repeat-penalty 1` matters: 1.x forced a repetition penalty of 1.0, while 2.0 uses the model's or the app's default (1.05) unless you pass it.

Developer commands:

```bash
mlxr bench mlx-community/Qwen3-4B-4bit      # prefill/decode throughput, verification cost at short and 1,900-token contexts, kernel profile (MLXR_BENCH_NOPROFILE=1 skips it)
mlxr tokenize <model> "some text"
MLXR_BENCH_DECODE=1 mlxr bench <model>      # decode only: greedy ("decode") and the default sampler ("sampled")
MLXR_SIEVE=balanced MLXR_BENCH_DECODE=1 mlxr bench <model>   # the same with Sieve, on a fitted model
MLXR_BENCH_CTX=8192,30000 MLXR_BENCH_TEXT=book.txt mlxr bench <model>   # adds dense vs sparse decode after long prompts, with agreement on the text
mlxr run <model> "Explain RoPE" --temp 0 --repeat-penalty 1 --seed 42 --max 256 --sparse off   # sparse decode attention is on from 5,128 tokens of context; off, on or a key budget (N)
```

Differences from Ollama: thinking follows each model's own template default (`--think` and `--no-think`
override it); Ctrl-C during a reply exits with status 130; `create`, `push`, `signin`, `signout` and
`launch` are accepted and answer that MLX Runner doesn't support them. `mlxr run` without a prompt no
longer writes a haiku: it opens the chat.

How the engine works:

- **Decode** (one token per step):
  - q/k/v and gate/up are each one fused quantized matvec over several weight matrices, with bias folded in (plus a low-register 16-weight/lane kernel for wide 4-bit layers).
  - Per-head RMSNorm, RoPE and the KV-cache append run as a single kernel with dynamic per-head threadgroup memory.
  - The residual add is fused with the next RMSNorm, keeping activations in registers for hidden sizes up to 4,096.
  - Attention uses vectorized contiguous-lane online softmax across 16 to 32 simdgroups; long contexts split it across threadgroups.
  - From 5,128 tokens of context, full-attention layers attend sparsely: each KV head scores 4-key blocks by their mean key and attends to the sink, the 2,048 best long-range keys and a 512-key window ([docs/sparse-decode-attention.md](docs/sparse-decode-attention.md)).
  - With Sieve on and the model fitted, the output layer is screened: a 4-bit low-rank sketch scores every vocabulary row, and the layer's own logit is computed for the likeliest rows only, up to 16,384 ([docs/sieve-head.md](docs/sieve-head.md)).
  - The token is selected on the GPU at the end of the same command buffer (repetition penalty, exact top-k, min-p, top-p, one seeded draw) and written to a token-history buffer that the next step's embedding lookup reads. The next step is therefore committed before the current one is read back, and the GPU never waits for sampling or detokenization.
- **Prefill:**
  - Quantized GEMMs on `simdgroup_matrix` tiles (up to `128×64`, with fused `q/k/v` and `gate/up` dispatches); each weight tile is dequantized once and shared by up to 128 tokens.
  - Flash attention on simdgroup matrices: 8×8 tensor ops for Q·Kᵀ and P·V, and threadgroup-staged token tiles for Qwen 3.5 Gated DeltaNet scans.
- **Chat:** prompt tokens shared with the previous request are skipped, so follow-up turns start almost instantly.

## Tests

`make test` runs the suite:

- GPU quantized matmul kernels for every bit width, group size and scale dtype, across all three code paths (decode matvec, small-batch, prefill GEMM), each compared against a CPU reference.
- Fused multi-matrix decode with bias, dense f16 matmul, and the quantized embedding lookup.
- GPU token selection against the CPU sampler: greedy (ties, repetition penalty), the drawn distribution for several top-k / top-p / min-p settings, ties at the top, tiny vocabularies and non-finite logits.
- Tokenizer known ids and Unicode round-trips; chat templates; sampler behavior (greedy, repetition penalty, top-k, top-p, seeding); the safetensors loader, including misaligned tensors.
- On real models:
  - Prefill and token-by-token decode produce the same next-token distribution, for every architecture.
  - Qwen 3.5's Gated DeltaNet kernels: token-by-token decode and batches split at any offset give bit-identical outputs and state, matching a float64 reference, for key/value head ratios 1, 2 and 4. The recurrent state only moves forward (a rewind is refused, a restart at 0 starts clean).
  - Sparse decode attention with a budget covering the whole context is bit-identical to dense decode on every architecture, and each sparse kernel is checked against a CPU reference.
  - Sieve: the screen kernels against a CPU reference; a sidecar that is malformed or belongs to other weights is refused; with Sieve on, `forward` stays bit-identical and the screened path gives the same tokens twice.
  - KV-cache reuse works on follow-up turns.
  - Long conversations are trimmed to fit.
  - Cancelling one request leaves others untouched.

The command line has its own suite (`MLXRCLITests`): parsing, help, errors, chat, pull and upgrade against fixtures, and a check that every `mlxr` command line in this README, [docs/](docs) and the landing page parses against the real command table.

Tests that need a model are skipped when it isn't installed. Download a model with `mlxr pull <repo>`. One Sieve test also needs the model fitted (`mlxr sieve <repo>`), and the Qwen3 14B cases run only with `MLXR_TEST_LARGE=1`.

## Documentation

- [docs/sparse-decode-attention.md](docs/sparse-decode-attention.md): sparse decode attention at long contexts. How it works, speed and quality on every architecture, and how to measure it.
- [docs/sieve-head.md](docs/sieve-head.md): Sieve. Fitting a model, how a step runs, speed and quality on ten models, and what was not measured.
- [CHANGELOG.md](CHANGELOG.md): what changed in each release, with the measurements behind performance changes.
- [SECURITY.md](SECURITY.md): reporting a vulnerability, privacy, and how model files, downloads, the server and updates are checked.
- [AGENTS.md](AGENTS.md): rules for working on the code.

## Releasing

1. Bump `MLXRunnerVersion.current` in `Sources/MLXEngine/Version.swift` and add a `## <version>` section to [CHANGELOG.md](CHANGELOG.md).
2. Commit, then tag and push: `git tag v1.2.3 && git push origin main v1.2.3`.
3. The [release workflow](.github/workflows/release.yml) refuses a tag that doesn't match `Version.swift`, runs the tests, builds the app and CLI on a clean runner, signs `SHA256SUMS` with the `MLXRUNNER_UPDATE_KEY` secret, attests build provenance and publishes the GitHub release. Installed apps pick it up through the updater; the landing page reads it from GitHub's API.

`make release` runs the same packaging locally into `dist/release/` (without the signature). The signing key pair is created once with `swift scripts/release-key.swift`, which stores the private key in the repository secret and writes the public key into `packaging/update-key.pub` and `Sources/MLXEngine/UpdateKey.swift`.

## License

[MIT](LICENSE) © 2026 [21no.de](https://21no.de)
