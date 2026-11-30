# Changes

## v4 (`inkling2-mini-exl3-v4`, engine branch `inkling2-mini` @ `0d3eea0dd7`)

- **Prefill:** DGX Spark cold prefill +65–70% vs v3 (8K 2,016 → 3,425, 32K 1,900 → 3,233, 128K 1,542 → 2,541 tok/s); RTX PRO 4500 +49–51% (8K 4,630 → 7,013, 32K 4,374 → 6,498). The EXL3 expert kernels were instruction-issue bound (trellis decode + FP8 re-quantisation); v4 removes that work, widens expert tiles, computes relative bias inside prompt attention, adds a far-tile path for global attention and trims the last prompt visit.
- **Decode:** cross-stream batched attention/bias/convolutions; RTX PRO 4500 c=16 ~300 → ~518 tok/s, c=1 prose 115 → 134, code 150 → 173; DGX Spark c=16 166 → 224, c=1 51 → 55 / 61 → 67.
- **Up to 64 streams** with an explicit `--parallel` (was 16); DGX Spark c=64 ~418 tok/s aggregate.
- **Opt-in:** deterministic arithmetic, hot-vocabulary draft head, fused decode MoE, FP16-accumulator prefill for RTX 30/40 (unmeasured there), lossy FP8 target head / FP8 QK.
- Card presets and capacities unchanged; `./start.sh` installs v4 automatically. Patch series: `patches/tensorfold-v4/` (v3 → v4 kernels) and `patches/tensorfold-v4-spark/` (DGX Spark hill-climb on the fork line). Sources and licenses in NOTICE.

## v3 (`inkling2-mini-exl3-v3`)

- **Blackwell MXFP8 EXL3 prefill & fused decode engine:** Single-pass zero-scratch `mxf8f6f4` EXL3 grouped experts, full-M `pfdense` + lazy 8 MiB dense MXFP8 scratch (`>=20 GiB` GPUs), BF16 tensor-core loop gates & router, 8-warp 2-stage `cp.async` FP8 KV prompt attention, batched concurrent DFlash2 (`c=1..16`), 4-segment `x3seg` Q/K/V/gate + PDL, coalesced `x3ld` decode experts, fused `gate_up + RMSNorm`, and BF16 tensor-core sampled unembed.
  - RTX PRO 4500 (`3.3bpw`): 8K cold prefill `2,663 → 4,785 tok/s` (+79.7%; `4,664 tok/s` with host-embed); `T=0.7, top_k=20` decode up to `155 tok/s` (`c=1` code), `197–209 tok/s` (`c=4`), `259–267 tok/s` (`c=8`), and `305–311 tok/s` (`c=16`).
  - DGX Spark (`4.0bpw`): 8K cold prefill `1,476 → 2,065 tok/s` (+39.8%), 32K `1,411 → 1,934 tok/s` (+37.1%), 128K `1,189 → 1,567 tok/s` (+31.8%).
- **Zero-copy host RAM embeddings (`--host-embed`, default ON on discrete GPUs):** Frees 883.4 MiB of VRAM on 16/24/32 GB cards (auto-off on unified memory) with 1,024/1,024 bit-identical greedy parity; opt out with `--no-host-embed`.
- **LastLoop KV (`--last-loop-kv`, default ON in 16 GB presets, opt-in on 24 GB+):** Doubles KV capacity by sharing physical KV slots across core loop passes while keeping conv states pass-local.
- **Re-sized card presets:**
  - 16 GB headless: `40K → 182K` KV pool (DFlash2 ON).
  - 16 GB desktop: now runs **DFlash2 ON** with a `76K` KV pool (previously 40K plain-decode-only).
  - 16 GB long context: `77K → 246K` KV pool.
  - 24 GB: upgraded from 2 → **4 parallel streams** with a larger KV pool (`355K` text / `276K` vision; `297K` / `217K` desktop).
  - 32 GB: upgraded from 4 → **8 parallel streams** with a `741K` KV pool (`657K` vision; `681K` / `598K` desktop).
- **Standalone patch series** checked into `patches/tensorfold-v3/`.
- **DGX Spark `--last-loop-kv` pool:** up to `10,626,048` shared KV tokens at `--parallel 16` (`8,390,656` at `--parallel 8`).

## v2 (`inkling2-mini-exl3-v2`)

- Prepared the rc1 and v2 recipes with shared paged KV pool, DFlash2, text-only defaults, optional vision presets from 24 GB, and planner-sized prompt caches.
- Added checksum-verified DFlash2 installation under the model directory, with the pinned Inco AI BF16 checkpoint as fallback.
- Selected FP8 KV across the presets and kept the BF16 KV override.
- Added prebuilt Linux TensorFold archives and `./start.sh` auto-sizing launcher.
- Sized every config with TensorFold's planner (`tensorfold-native plan`), checked against real servers at the edge.
