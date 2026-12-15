# Inkling 2 Mini EXL3 Recipes

Run **Inkling 2 Mini** (Thinking Machines' looped MoE reasoning + vision model) locally on NVIDIA GPUs through an OpenAI-compatible API — including **16 GB and 24 GB consumer cards**, **32 GB workstations**, and **DGX Spark**.

This repository pairs [Maxrio's EXL3 weights](https://huggingface.co/Maxrio/Inkling-2-Mini-exl3) (`3.3bpw` / `4.0bpw`) with [Inco AI's DFlash2 speculative drafter](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) ([FP8 Blackwell package](https://huggingface.co/Maxrio/Inkling-2-Mini-DFlash2-FP8)) on the TensorFold [`inkling2-mini-exl3-v5`](https://github.com/aktor-lab/TensorFold/releases/tag/inkling2-mini-exl3-v5) engine release.

### Highlights in v5

- **Fixes `sm_86`/`sm_89` startup capacity check (`#1`):** `DensePlan.reserveSegments` now gates segment scratch budgeting on `compute_capability >= 120` (`aktor-lab/TensorFold` `inkling2-mini` @ [`84562f32f0`](https://github.com/aktor-lab/TensorFold/commit/84562f32f09d033a60048144c57119fa6a800006)), resolving the `2,491,648`-byte (`19`-page) Mini CUDA startup mismatch on Ampere/Ada GPUs (`7,078,656` B allocated vs `9,570,304` B previously planned) while preserving all `v4` Blackwell (`sm_120`/`sm_121`) kernels and card capacities unchanged.

### Highlights in v4

- **Much faster prompt reading:** cold prefill **+65–70% on DGX Spark** (8K `2,016 → 3,425 tok/s`, 128K `1,542 → 2,541`) and **+49–51% on RTX PRO 4500** (8K `4,630 → 7,013 tok/s`) versus v3.
- **Multi-stream decode up to +74%:** RTX PRO 4500 reaches **~520 tok/s** aggregate at 16 streams (v3 ~300) and **134 / 173 tok/s** single-stream prose / code; DGX Spark **224 tok/s** at 16 streams (v3 166).
- **Up to 64 streams** with `-- --parallel 64` (was 16): DGX Spark serves **~418 tok/s** aggregate at 64 streams.
- **Same card capacities** as v3 on every preset; KL, greedy-parity and long-context needle checks pass.

### Highlights in v3

- **16 GB cards now get long context *and* DFlash2:** Zero-copy host RAM embeddings (`--host-embed`, on by default on discrete GPUs) + LastLoop KV (`--last-loop-kv`, on by default on 16 GB) lift 16 GB headless from **40K → 182K** tokens and unlock **DFlash2 + 76K KV** even on a 16 GB desktop driving a monitor.
- **24 GB and 32 GB cards double concurrency *and* keep large KV pools:** 24 GB moves from 2 → **4 parallel streams** with a **355K** shared KV pool (larger than v2's 2-stream pool); 32 GB moves from 4 → **8 parallel streams** with a **741K** shared KV pool.
- **Much faster prompt reading (prefill) and concurrent decode:** Up to **+79.7% faster 8K cold prefill** on RTX PRO 4500 (`2,663 → 4,785 tok/s`, `4,664 tok/s` with host-embed) and **+32% to +40% faster 8K–128K prefill** on DGX Spark (`1,476 → 2,065 tok/s` at 8K), plus batched multi-stream DFlash2 scaling cleanly to **305–311 tok/s** at 16 concurrent streams (`T=0.7`, thinking on).

---

## Quick Start

Requires Linux (glibc 2.28+), an NVIDIA driver supporting CUDA 13+, Python 3.11+, and `nvidia-smi`.

```sh
git clone https://github.com/Maxrio9/inkling-2-mini-exl3-recipes.git
cd inkling-2-mini-exl3-recipes
./start.sh
```

`./start.sh` detects your GPU, display session, and free VRAM, downloads and SHA-256 verifies the newest TensorFold release (v5), EXL3 model branch, and DFlash2 drafter, sizes the KV pool to your card's current free memory, and serves an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (check `http://127.0.0.1:8080/v1/models`).

Useful launcher options:
- `./start.sh --dry-run` — preview the chosen recipe without downloading anything.
- `./start.sh --vision` — enable image input (24 GB and up).
- `./start.sh --long` — use the 16 GB 246K long-context plain-decode preset.
- `./start.sh -- --port 8081` — pass any TensorFold server flag after `--` (e.g. `-- --last-loop-kv`, `-- --no-host-embed`, `-- --parallel 16`, `-- --kv-cache bf16`).

Re-run `./start.sh` anytime to pull recipe updates and newer engine releases.

---

## Pick Your Card

Choose a **desktop** row if the same GPU drives your display (reserves 1 GiB for the desktop session). Every preset uses **FP8 KV** and a **shared paged KV pool**: all active requests draw from one pool, so a single request can use up to the per-request cap while shorter concurrent requests share the rest. Prefix caching is on by default inside the same pool and is reclaimed automatically (LRU) when live requests need space.

All numbers below come directly from `tensorfold-native plan` against the actual EXL3 checkpoint headers and FP8 DFlash2 bundle ([planner receipts](data/planner)).

<!-- planner-table:start -->
| GPU memory | Model branch | Parallel requests | KV pool, text | KV pool, with vision | Per-request cap (text / vision) | DFlash2 | Host embed / LastLoop KV | Configs |
|---|---|---:|---:|---:|---:|---|---|---|
| 12 GB | No fit | — | — | — | — | — | — | — |
| 16 GB | `3.3bpw` | 1 | 181,504 | — | 181,248 | On | On / On | [Text](configs/16gb.toml) |
| 16 GB, desktop | `3.3bpw` | 1 | 76,032 | — | 75,776 | On | On / On | [Text](configs/16gb-desktop.toml) |
| 16 GB, long context | `3.3bpw` | 1 | 246,016 | — | 245,760 | Off | On / On | [Text](configs/16gb-long.toml) |
| 24 GB | `4.0bpw` | 4 | 354,560 | 275,712 | 353,280 / 274,432 | On | On / Off | [Text](configs/24gb.toml) · [Vision](configs/24gb-vision.toml) |
| 24 GB, desktop | `4.0bpw` | 4 | 296,960 | 216,576 | 294,912 / 215,040 | On | On / Off | [Text](configs/24gb-desktop.toml) · [Vision](configs/24gb-desktop-vision.toml) |
| 32 GB | `4.0bpw` | 8 | 740,608 | 657,152 | 737,280 / 654,336 | On | On / Off | [Text](configs/32gb.toml) · [Vision](configs/32gb-vision.toml) |
| 32 GB, desktop | `4.0bpw` | 8 | 681,472 | 598,016 | 678,912 / 595,968 | On | On / Off | [Text](configs/32gb-desktop.toml) · [Vision](configs/32gb-desktop-vision.toml) |
| DGX Spark | `4.0bpw` | 8 | 5,346,816 | 5,255,936 | 1,048,576 / 1,048,576 | On | Off (unified) / Off | [Text](configs/dgx-spark.toml) · [Vision](configs/dgx-spark-vision.toml) |
| DGX Spark, desktop | `4.0bpw` | 8 | 5,283,328 | 5,192,448 | 1,048,576 / 1,048,576 | On | Off (unified) / Off | [Text](configs/dgx-spark-desktop.toml) · [Vision](configs/dgx-spark-desktop-vision.toml) |
<!-- planner-table:end -->

### Why each card is sized this way

- **16 GB (RTX 4060 Ti 16G / 5060 Ti 16G / 5070 Ti / 4080 / 5080):** Uses `3.3bpw` (`0.5 GiB` engine reserve) with **host RAM embeddings** + **LastLoop KV** so you get real coding/agent context (**181K** headless, **76K** desktop) without giving up DFlash2 speculative decoding. Need maximum context? `./start.sh --long` reaches **246K** tokens on 16 GB.
- **24 GB (RTX 3090 / 4090 / A5000 / L4):** Uses the higher-fidelity `4.0bpw` branch with host RAM embeddings freeing 883 MiB of VRAM, doubling default concurrency from 2 → **4 parallel streams** while still giving a **355K** shared KV pool (297K on desktop; ~75–89K average per stream at full 4-way load, or up to 353K on a single request). Adding `-- --last-loop-kv` stretches 24 GB to **707K** headless / **598K** desktop.
- **32 GB (RTX 5090 / RTX PRO 4500):** Uses `4.0bpw` with **8 parallel streams** and a **741K** shared KV pool (681K desktop), matching v3's 8-stream batched DFlash2 sweet spot. Adding `-- --last-loop-kv` unlocks the full **1,048,576** per-request window with a **1.55M** KV pool.
- **DGX Spark (GB10, 128 GB unified):** Runs `4.0bpw` with a **5.35M-token** shared KV pool (full **1M** context per request, enough for 5 concurrent 1M windows or massive prefix caching) at 8 default streams; pass `-- --parallel 16` for 16 concurrent streams (`5.19M` pool), or add `-- --last-loop-kv --parallel 16` for a **10.6M-token** (`10,626,048`) shared KV pool.

*(On **RTX 30 / 40 series** (`sm_86`/`sm_89`), `start.sh` automatically selects the pinned BF16 DFlash2 drafter and plain output head (`TF_INKLING2_LAZY_HEAD=0`) and replans at startup. Because omitting the lazy-head proxy offsets the larger BF16 drafter weights, planner-verified capacities are nearly identical: **16 GB** fits `180,480` headless / `71,936` desktop with DFlash2 ON (`294,400` plain `--long`); **24 GB `c=4`** fits `352,512` text / `273,408` vision headless and `294,912` / `214,528` desktop.)*

---

## Performance (v4)

Every number is from release builds on the same machine with the same harness: v3 is the mean of two v3 control runs (29 Nov), v4 is the `inkling2-mini-exl3-v4` release build (30 Nov, itself bracketed by control runs). Decode: `T=0.7, top_k=20`, thinking on, 400 tokens, 2 runs per arm, aggregate tok/s. Prefill: cold, prompt cache off; RTX PRO 4500 with `--parallel 1`, DGX Spark with `--parallel 8` and a 1M window.

| Sampled decode | Prose c=1 | c=4 | c=8 | c=16 | Code c=1 | c=4 | c=8 | c=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 4500 · `3.3bpw` v3 | 115.4 | 203.8 | 261.8 | 301.5 | 150.2 | 251.4 | 271.1 | 299.3 |
| RTX PRO 4500 · `3.3bpw` **v4** | **133.6** | **274.5** | **416.8** | **517.1** | **173.3** | **295.7** | **418.3** | **519.7** |
| DGX Spark · `4.0bpw` v3 | 51.3 | 91.4 | 125.0 | 165.7 | 61.1 | 99.4 | 137.4 | 163.2 |
| DGX Spark · `4.0bpw` **v4** | **55.4** | **110.7** | **160.8** | **224.0** | **66.5** | **112.6** | **165.9** | **220.3** |

DGX Spark with `-- --parallel 64`: c=32 ~306–312, c=64 ~417–418 tok/s prose (~401 code) aggregate — total throughput across streams, not per-user speed.

| Cold prefill | 8K | 32K | 128K |
|---|---:|---:|---:|
| RTX PRO 4500 · `3.3bpw` (v3 → **v4**) | 4,630 → **7,013** (+51%) | 4,374 → **6,498** (+49%) | — |
| DGX Spark · `4.0bpw` (v3 → **v4**) | 2,016 → **3,425** (+70%) | 1,900 → **3,233** (+70%) | 1,542 → **2,541** (+65%) |

Quality checks on the release: 8-prompt logits oracle vs v3 top-1 8/8 (max KL 1.6e-8 Spark, 2.6e-9 RTX PRO 4500); plain greedy decode identical to a single stream at every concurrency (DGX Spark c=8/16/64 identical incl. DFlash2, 8,192/8,192 tokens at c=64); 3 needles found at 120K and 230K tokens; `tensorfold-native plan` identical to v3 on all presets. Where it came from: the EXL3 expert kernels were limited by instruction issue (on-the-fly trellis decode and FP8 re-quantisation), not memory bandwidth; v4 removes that work, batches attention and convolutions across streams, and computes the relative bias inside prompt attention. Engine source: branch [`inkling2-mini`](https://github.com/Maxrio9/TensorFold/tree/inkling2-mini) at `0d3eea0dd7`; patch series in [`patches/tensorfold-v4/`](patches/tensorfold-v4) (v3 → v4 kernels) and [`patches/tensorfold-v4-spark/`](patches/tensorfold-v4-spark) (DGX Spark hill-climb).

## Performance (v3)

### Sampled decode at `T=0.7, top_k=20` (thinking on)

Measured on **RTX PRO 4500 Blackwell (32 GB)** with `3.3bpw`, FP8 KV, FP8 DFlash2, diverse code & prose prompts, `max_tokens=400`, `--context 65536`, prompt cache off. Aggregate tok/s (per-stream median in parentheses):

| Concurrency | Code (v2 base → **v3**) | Code (v3 default host-embed) | Prose (v2 base → **v3**) | Prose (v3 default host-embed) |
|---:|---:|---:|---:|---:|
| **`c=1`** | `140.4` → **`155.3 tok/s`** (+10.6%) | `153.5 tok/s` | `117.5` → **`117.9 tok/s`** | `115.8 tok/s` |
| **`c=4`** | `189.3` → **`196.5 tok/s`** (`49.8/s`) | **`209.2 tok/s`** (`52.8/s`) | `179.0` → **`198.2 tok/s`** (`50.1/s`, +10.7%) | `191.4 tok/s` (`48.8/s`) |
| **`c=8`** | `232.4` → **`258.8 tok/s`** (`33.0/s`, +11.4%) | — | `234.9` → **`266.9 tok/s`** (`33.8/s`, +13.6%) | — |
| **`c=16`** | *(capped at 8 in v2)* → **`304.9 tok/s`** (`19.4/s`) | **`296.1 tok/s`** (`18.8/s`) | *(capped at 8 in v2)* → **`310.9 tok/s`** (`19.6/s`) | **`300.7 tok/s`** (`19.0/s`) |

### Cold prefill (prompt reading)

Bracket-verified cold prefill (prompt cache disabled):

| Hardware & branch | Prompt length | Baseline (`96b9a4b`) | **v3** | Gain |
|---|---:|---:|---:|---:|
| **RTX PRO 4500 · `3.3bpw`** | 8K | `2,663.0 tok/s` | **`4,785.4 tok/s`** (`4,664.1` w/ host-embed) | **+79.7%** (+75.1% host-embed) |
| **DGX Spark · `4.0bpw`** | 8K | `1,476.3 tok/s` | **`2,064.5 tok/s`** | **+39.8%** |
| **DGX Spark · `4.0bpw`** | 32K | `1,411.1 tok/s` | **`1,934.0 tok/s`** | **+37.1%** |
| **DGX Spark · `4.0bpw`** | 128K | `1,189.2 tok/s` | **`1,567.1 tok/s`** | **+31.8%** |

### Quality & precision checks

- **v3 kernel accuracy:** 8-prompt KL oracle against baseline passed **8/8** with 100% top-1 agreement (`max KL 1.55e-9` on DGX Spark, `1.01e-7` on RTX PRO 4500). `c=1..8` greedy completions matched solo **1,536/1,536** tokens identically.
- **FP8 KV vs BF16 KV:** A 300-item paired IFBench run scored **73.00%** (FP8) vs **72.33%** (BF16) on the loose measure (+0.67 pp, 95% CI −3.67 to +5.00 — no detectable loss). Pass `-- --kv-cache bf16` if you want unquantized KV (~half the KV capacity).
- **Host-embed parity:** **1,024/1,024** bit-identical greedy tokens against in-VRAM embeddings while freeing **884 MiB** of real `nvidia-smi` GPU memory.


---

## Memory-Saving & Experimental Features

| Feature | Flag / Env | Default | What it does & trade-offs |
|---|---|---|---|
| **Host RAM embeddings** | `--host-embed` / `--no-host-embed` (`TF_INKLING2_HOST_EMBED=0\|1`) | **On** (discrete GPUs) · **Off** (unified memory) | Keeps `model.llm.embed.weight` (`883.4 MiB`) in zero-copy pinned system RAM instead of GPU VRAM. Bit-identical greedy output; ~1–3% throughput delta. Pass `-- --no-host-embed` to pin embeddings in VRAM. Requires enough locked host memory (`mlock` / `cuMemHostAlloc`) for the `883.4 MiB` (`926,318,592` B) table — under `systemd` (default `LimitMEMLOCK=64MiB`) or shells with a low `ulimit -l`, set `LimitMEMLOCK=infinity` (or `>= 1G`), or pass `-- --no-host-embed` where VRAM allows. |
| **LastLoop KV** | `--last-loop-kv` (`TF_INKLING2_LAST_LOOP_KV=1`) | **On** in 16 GB presets · **Off** elsewhere | Shares physical KV slots across the 3 recurrent loop passes (halving global KV: `16,896 → 8,448 B/tok` FP8) while keeping all 48 conv states pass-local. Stretches 24 GB to **707K**, 32 GB to **1.55M** (full 1M cap), and DGX Spark (`c=16`) to a **10.6M-token** KV pool. **Trade-off:** can change generated text (plain 1-row decode and 8-row drafted verification can diverge slightly at chunk boundaries because later loop passes overwrite earlier-pass KV). |
| **More streams** | `--parallel N` (up to 64; v3 stopped at 16) | 1–8 per card | Serves more concurrent batched-DFlash2 streams from the same shared KV pool. Aggregate throughput rises while each stream gets slower: RTX PRO 4500 `~517 tok/s` at 16 streams, DGX Spark `~224` at 16 and `~418` at 64 (about 6.5 tok/s per stream). Plain greedy decode is identical to a single stream at every tested concurrency. |

---

## Manual Install & Build From Source

### Manual install (without `start.sh`)

1. **Download and verify the engine archive** from [`inkling2-mini-exl3-v5`](https://github.com/aktor-lab/TensorFold/releases/tag/inkling2-mini-exl3-v5):
   - `tensorfold-1.3.4-linux-x86_64.tar.gz` for RTX 30 (`sm_86`), RTX 40 (`sm_89`), RTX 50 & RTX PRO Blackwell (`sm_120`).
   - `tensorfold-1.3.4-linux-aarch64.tar.gz` for DGX Spark (`sm_121`).
   Verify against `SHA256SUMS`, extract, and enter the extracted directory.
2. **Download the model branch for your GPU** (`3.3bpw` for 16 GB, `4.0bpw` for 24 GB+):
   ```sh
   hf download Maxrio/Inkling-2-Mini-exl3 --revision 4.0bpw --local-dir ./inkling-mini
   (cd inkling-mini && sha256sum --check --strict SHA256SUMS)
   ```
   Place the verified DFlash2 bundle ([FP8 on Blackwell](https://huggingface.co/Maxrio/Inkling-2-Mini-DFlash2-FP8) or [BF16 on RTX 30/40](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) under `./inkling-mini/dflash2`.
3. **Start TensorFold** with a config from [`configs/`](configs):
   ```sh
   ./bin/tensorfold-native serve ./inkling-mini --config ./configs/24gb.toml
   ```
   For **16 GB** configs, prefix with `TENSORFOLD_MEMORY_RESERVE_GIB=0.5`.

Vision presets require the CUDA 13 cuBLAS runtime (`libcublasLt.so.13`). PNG decoding is built in; JPEG/WebP libraries are listed in the archive's `RUNTIME.md`.

### Build from source

Requires Zig 0.17.0 and CUDA `nvcc` 13.2+ (`13.4` recommended for Blackwell MXFP8 MMA). From [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold) branch `inkling2-mini` @ [`84562f32f0`](https://github.com/aktor-lab/TensorFold/commit/84562f32f09d033a60048144c57119fa6a800006) (release `inkling2-mini-exl3-v5`):

```sh
zig build native -Dsm=120 -Dnvcc="$(command -v nvcc)" -Doptimize=safe
```

Use `-Dsm=86,89,120` for multi-GPU x86_64 or `-Dsm=121` for DGX Spark. The standalone patch series over the `v2` base (`353717987a`) is also checked into [`patches/tensorfold-v3/`](patches/tensorfold-v3).

---

## For Agents & Advanced Reference

### Serve flags (CLI & TOML)

| Flag | TOML key | What it does |
|---|---|---|
| `--config FILE` | — | Reads a TOML config file; CLI flags override file entries. |
| `--context N` | `context` | Prompt + output cap per request. Omit for automatic sizing; `0` requires the full 1,048,576-token window. |
| `--parallel N` | `parallel` | Concurrent request slots sharing the KV pool (1..16). |
| `--kv-cache fp8\|bf16` | `kv-cache` | Target KV cache format (default `fp8`). |
| `--no-drafts` | `no-drafts` | Disables DFlash2 speculative decoding. |
| `--drafter DIR` | `drafter` | Explicit path to a DFlash2 bundle (default: `<model>/dflash2`). |
| `--host-embed` / `--no-host-embed` | `host-embed` / `no-host-embed` | Zero-copy pinned host RAM embedding table (default **on** on discrete GPUs, **off** on unified memory). |
| `--last-loop-kv` | `last-loop-kv` | Shares physical KV slots across the 3 core loop passes (2× KV capacity; default **on** in 16 GB presets). |
| `--prompt-cache-gib N` | `prompt-cache-gib` | Caps pool pages retained for prefix reuse (`0` or `TF_KV_SHARE=0` disables caching). |
| `--vision` | `vision` | Enables multimodal image input and reserves vision encoder/row memory. |
| `--host HOST`, `--port PORT`, `--name NAME` | `host`, `port`, `name` | Bind address, port, and OpenAI model ID. |

Structured output (`response_format: {"type": "json_schema", ...}`) and automatic/required/named tool calls are supported via the bundled `lib/libtfgrammar.so`.

### Custom config generator (`tools/recipes.py`)

`tools/recipes.py` wraps `tensorfold-native plan` (runs without a GPU by inspecting checkpoint headers) and outputs exact TOML:

```sh
python3 tools/recipes.py --card 24 --model ./inkling-mini --drafter ./inkling-mini/dflash2 > recipe.toml
```

| Flag | What it does |
|---|---|
| `--card 16\|24\|32\|spark` | Selects card memory class, branch, default streams, reserve, and 16 GB LastLoop default. |
| `--model DIR` | Downloaded EXL3 checkpoint directory. |
| `--desktop` | Reserves 1 GiB for a display session on the same GPU. |
| `--parallel N` | Overrides concurrent request count (1..16). |
| `--drafter DIR`, `--no-drafts`, `--draft-min-context N` | Plans with DFlash2, plain decode, or automatic fallback below a minimum context. |
| `--host-embed` / `--no-host-embed` | Overrides zero-copy host embedding placement. |
| `--last-loop-kv` / `--no-last-loop-kv` | Enables or disables 2× LastLoop KV sharing. |
| `--vision`, `--no-vision` | Includes or excludes vision memory (24 GB+). |
| `--prompt-cache`, `--no-prompt-cache`, `--prompt-cache-gib N` | Controls shared-pool prefix retention. |
| `--kv fp8\|bf16`, `--reserve-gib R`, `--plain-head` | KV precision, engine reserve, or plain head budgeting. |
| `--binary PATH`, `--json`, `--record FILE` | Engine binary path, raw planner JSON output, or receipt recording. |

Direct planner check without the wrapper:

```sh
./bin/tensorfold-native plan ./inkling-mini --device-mib 24564 --free-mib 24229 \
  --parallel 4 --context 65536 --kv-cache fp8 --vision --drafter ./inkling-mini/dflash2
```

### Patch series (`patches/tensorfold-v3/`)

Applied cleanly on top of `Maxrio9/TensorFold` `353717987a`:

1. `0001`–`0004` — Faster Mini prefill on GB10 (`sm_121`), resident EXL3 expert prefill, tiled loop gates and lighter expert combine
2. `0005` — P1 fused native `mxf8f6f4` MXFP8 EXL3 experts, P2 `pfdense`/BF16-MMA/FP8-attn, D1 batched DFlash2
3. `0006` — D2 `x3seg`/`x3ld`/fused `gate_up`+RMSNorm/BF16-unembed/`B=1` fast path + P3 lazy dense-MXFP8/8-warp `cp.async` FP8 prompt attn
4. `0007` — Optional `--host-embed` (zero-copy RAM embedding), `--last-loop-kv` (2× KV), and `c=16` concurrent drafting
5. `0008` — Default `--host-embed` ON for discrete GPUs (auto-off on unified memory), add `--no-host-embed`
6. `0009` — Remove experimental `--loopcd-hidden` flag (disabled after evals found no benefit)

Full historical measurements, ablations, and memory validation live in [data/MEASUREMENTS.md](data/MEASUREMENTS.md) and [data/planner/](data/planner).

---

## Credits

Inkling 2 Mini is by [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini). EXL3 weights, v3/v4 kernel optimizations, and recipes are by [Maxrio9](https://github.com/Maxrio9). TensorFold is by [@ashhart](https://github.com/ashhart) and contributors.

Upstream work used in this port:
- Inco AI — DFlash2 design and Mini checkpoint ([blog](https://inco.ai/blog/dflash2/) · [checkpoint](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
- z-lab, Jian Chen, Yesheng Liang, and Zhijian Liu — original [DFlash](https://github.com/z-lab/dflash) implementation
- [MiaAI-Lab](https://github.com/MiaAI-Lab) — structured-output, draft storage, lazy head, router, attention prefetch, CUDA graph, prefill, and vision patches adapted for these recipes
- v4 branch: [MiaAI-Lab](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) patches 0020/0023/0024/0027/0028/0029/0030 (Apache-2.0; 0029/0030 by [@plotarmordev](https://github.com/plotarmordev)); [knapcio](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (Zbigniew Majewski, MIT) — in-kernel relative bias, hot-vocabulary draft head and its ranked token list, sentinel experts and verify cap; [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (Turboderp, MIT) — two-launch MoE and FP16-accumulator MMA ideas
- TensorFold contributors: @francip ([#3612](https://github.com/ashhart/TensorFold/pull/3612)), @ajensenwaud ([#4124](https://github.com/ashhart/TensorFold/pull/4124), [#4127](https://github.com/ashhart/TensorFold/pull/4127), [#4128](https://github.com/ashhart/TensorFold/pull/4128), [#4746](https://github.com/ashhart/TensorFold/pull/4746), [#4841](https://github.com/ashhart/TensorFold/pull/4841)), @jschmied ([#4697](https://github.com/ashhart/TensorFold/pull/4697), [#4786](https://github.com/ashhart/TensorFold/pull/4786)), @BlivionIaG ([#4337](https://github.com/ashhart/TensorFold/pull/4337), [#4704](https://github.com/ashhart/TensorFold/pull/4704)), @grantoverton ([#4471](https://github.com/ashhart/TensorFold/pull/4471)), @cwschroeder ([#4784](https://github.com/ashhart/TensorFold/pull/4784))

---

## License

The recipes, launcher, calculator, patch series, and documentation in this repository are licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)). Third-party components retain their respective licenses; see [NOTICE](NOTICE) for full attributions:

- **Inkling 2 Mini** (Thinking Machines): Apache-2.0 with the [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) (EXL3 weights are a quantized derivative under the same terms).
- **TensorFold & Maxrio9 fork**: Apache-2.0 (pre-0.6.0 code retains its MIT notice); MiaAI-Lab patches: Apache-2.0.
- **Inco AI DFlash2 & FP8 conversion**: Apache-2.0; z-lab DFlash: MIT.
- **xgrammar & dlpack** (bundled `libtfgrammar.so`): Apache-2.0.
