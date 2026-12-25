<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata-890M

English | [日本語](README.ja.md)

**XeStrata-890M is a fork of [XeStrata](https://github.com/MistVVK/XeStrata) heavily optimized for the AMD Radeon 890M
(the integrated GPU of the Ryzen AI 9 HX 370, gfx1150, RDNA3.5).**
It runs the 125-billion-parameter **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** and the
35-billion-parameter **Qwen4-35B-A3B** locally at practical speeds on a single laptop with 64 GB of unified memory.

> [!NOTE]
> This fork targets **AMD Radeon 890M (gfx1150) + 64 GB RAM + Fedora 44 / 45** only. For other GPUs (Intel Arc,
> NVIDIA, discrete AMD, etc.) or other distributions, use the original [XeStrata](https://github.com/MistVVK/XeStrata).

## Speed on the 890M

Hardware: Ryzen AI 9 HX 370 / Radeon 890M / 64 GB RAM / Fedora 45 (ROCm 7.2.2) / 28 W APU power limit (default).
Runs were interleaved after cooling the GPU below 50 °C (measured 2026-12-10 to 2026-12-12; the Qwen4-35B-A3B table
on 2026-12-22).

### Qwen3.8-Flash-Next (IQ2_XS, all 24,576 experts resident in RAM)

| Benchmark | Original XeStrata (`xe0.2.23-3`) | XeStrata-890M (`xe0.2.29-3`) |
| --- | ---: | ---: |
| decode (6 short chats, 200 tokens, greedy, mean of 3 rounds) | 25.5 tok/s | **43.9 tok/s** |
| decode (6 short chats, 400 tokens, temp 0.7, mean of 2 rounds) | — | **40.6 tok/s** |
| prefill 3,378 tokens (mean of 2) | 12.3 s (275 tok/s) | **10.0 s (338 tok/s)** |
| startup time (until all experts resident) | — | **30 s** |

The original XeStrata column is `xe0.2.23-3` (`4fab388cd`), built on this machine and run with setup's arguments
minus the Loop adapter and control vector (its expert cache sized itself to ~9,000 slots). XeStrata-890M keeps
all 24,576 experts resident in RAM (host USM).

### Qwen4-35B-A3B (`q4_lite`, all 10,240 experts resident in RAM)

Measured with SC117 abliterated GSQ-RCO IQ3_XXS plus Enpitsu-JA v2's `Q8_0` output head (540 MB) and MTP block.

| Benchmark | `xe0.2.37-1` | `xe0.2.42-1` |
| --- | ---: | ---: |
| decode (6 short chats, 200 tokens, greedy, mean of 3 rounds) | 64.3 tok/s | 64.2 tok/s (about the same, within noise) |
| decode (6 short chats, 400 tokens, temp 0.7, mean of 3 rounds) | 62.7 tok/s | 62.1 tok/s (about the same, within noise) |
| prefill 3,389 tokens (mean of 3) | 4.10 s (827 tok/s) | **3.91 s (867 tok/s, +4.8%)** |
| prefill 14,468 tokens (mean of 3) | 18.1 s (798 tok/s) | **16.8 s (862 tok/s, +8.0%)** |
| prefill of a long conversation (tokens 124,625 to 175,900, one run) | 82.7 s (620 tok/s) | **66.5 s (771 tok/s, +24%)** |

> **Contents:** [About XeStrata-890M](#about-xestrata-890m) · [What you need](#what-you-need) ·
> [The model](#the-model) · [Install](#install) ([Releases](https://github.com/ruc1j/XeStrata-890M/releases)) ·
> [Using it](#using-it) · [When something goes wrong](#when-something-goes-wrong) ·
> [How it works](#how-it-works) · [For developers](#for-developers) · [All the details](docs/DETAILS.md) ·
> [Models](docs/MODELS.md) · [Image generation](docs/IMAGE.md) · [Translation](docs/TRANSLATE.md)

## About XeStrata-890M

XeStrata is [Strata](https://github.com/Niko1221/Strata) with its GPU compute rewritten in the open standard SYCL.
On AMD GPUs, SYCL code is compiled via intel/llvm (DPC++) targeting HIP and executed on ROCm.

This fork builds strictly in the free-software **free** mode (no oneMKL or CUDA; ROCm is free software) and
redesigns both compute kernels and memory management for the Radeon 890M. It integrates original XeStrata up to
`xe0.2.23-3` (2026-12-10), parts of `xe0.2.23-4`, and upstream Strata 0.2.42 (engine 0.1.94) engine, serve, and
setup updates ([docs/XE.md](docs/XE.md)), keeping image generation, SVG vectorization, video upscaling,
translation, LoRA training, and other text models intact.

### 890M Hardware Characteristics and Core Optimizations

Every optimization targets the 890M's architectural characteristics and is selected automatically from reported
device capabilities (`integrated_gpu`, HIP backend, WMMA support) rather than device name strings.

1. **Unified Memory (64 GB LPDDR5X)**
   - Keeps all MoE experts (~34 GiB for Qwen3.8 IQ2_XS, exceeding the kernel's ~31 GiB default GTT pool) resident
     in GPU-cacheable host USM (`hipHostMalloc` NonCoherent, `XESTRATA_CACHE_HOST=1`), so decode runs entirely on
     the GPU with zero CPU expert fallback.
   - Returns file pages to the OS after cache fill and disables CPU busy-waiting so the APU power budget stays
     available for the GPU.
1. **Decode Bandwidth and Launch-Count Reduction**
   - **2-Stage Global Histogram Top-K Output Head (`XESTRATA_HEAD_SKETCH`)**: builds a 1-bit sign sketch on GPU at
     load time from the original quantized head (`Q8_0`, `Q6_K`, `IQ4_XS`, etc.), selects the top `12288` candidates
     (`XESTRATA_HEAD_SKETCH_CAND`) in a graph-capturable 5-substep global histogram pass, and evaluates only those
     candidate rows exactly via SLM-staged `native_mmvq_indexed`.
   - **MTP Drafter Acceleration (`XESTRATA_MTP_Q4`, 1-bit sketch, `XESTRATA_DRAFT_PENALTY`)**: quantizes the 9
     `Q8_0` MTP dense projections to `Q4_1` on GPU and enables the 1-bit draft head sketch + penalty scoring across
     all head layouts (including `kNativeQ8Rows` and `kNativeQ6KRows`), paired with probabilistic acceptance
     (`XESTRATA_SPEC_PROB`) and cost-based window sizing (`XESTRATA_SPEC_COST`).
   - **Dense Projections, Hyper-Connections, and MMVQ**: quantizes remaining BF16 decode projections (router,
     indexer, GDN alpha/beta, PLE) to Q8_0 on GPU (`XESTRATA_BF16_Q8`, preserving BF16 for prefill); runs
     GPU-quantized Hyper-Connections (`XESTRATA_HC_Q8`, with optional `XESTRATA_HC_FMT=q6_0` etc.) through a
     single-launch fused kernel (`XESTRATA_HC_FUSE`); pairs `Q4_K`/`Q5_K`/`IQ4_XS`/`Q8_0` projections into single
     SLM-staged MMVQ launches; batches deferred GDN state write-backs (`XESTRATA_GDN_ACC=6`); overlaps shared
     experts on a graph side branch; and runs LDS-staged routed-expert kernels (mode 8).
1. **RDNA3.5 WMMA Prefill**
   - Because distribution hipBLASLt lacks gfx1150 kernels and rocBLAS falls back to generic kernels, dense matrix
     products benchmark and select XeStrata's own WMMA (16×16×16 f16 / int8) kernels automatically (~3× faster than
     rocBLAS).
   - Combines in-place expert MMQ, dense int8 MMQ, 16-token chunked WMMA DeltaNet, fast FP16 prompt attention and
     down-projections, and required work-group size annotations (`reqd_work_group_size` with intel/llvm's
     `hip-reqd-work-group-size` patch) to eliminate VGPR spills.
1. **28 W Power and Thermal Discipline**
   - Stays within the default 28 W APU limit with Zen5c host-thread pinning to sustain clocks without hitting the
     95 °C thermal throttle; host-side compute uses Ryzen AI 9 HX 370's AVX-512 paths.

See [docs/XE.md](docs/XE.md) for technical details and environment toggles.

## What you need

| Component | Requirement |
| --- | --- |
| GPU | AMD Radeon 890M (Ryzen AI 9 HX 370 integrated GPU, gfx1150). See [AMD GPUs](#amd-gpus). |
| CPU | Ryzen AI 9 HX 370 (12 cores / 24 threads, AVX-512). |
| RAM | 64 GB (holds all ~34 GiB of Qwen3.8 IQ2_XS experts in RAM). |
| Disk | NVMe SSD (68 GB for Qwen3.8 IQ2_XS + ~6 GB for MTP). |
| OS | Fedora 44 (ROCm 7.1.1) or Fedora 45 (ROCm 7.2.2). The rpm targets Fedora 44. |
| BIOS | Keep the default VRAM carve-out (512 MB). No kernel boot arguments (`ttm.pages_limit`, etc.) are needed. |

### AMD GPUs

This fork targets Radeon 890M (gfx1150) alone.

- Fedora 44 / 45 rocBLAS ships gfx1150 code. hipBLASLt does not, which is harmless because dense products run on
  XeStrata's own WMMA kernels (`rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` in the startup
  log can be ignored).
- Ubuntu 26.04's rocBLAS lacks gfx1150 code. Use Fedora 44 / 45 (or the Podman container below).
- Run `./setup.sh --check` to inspect your GPU's gfx target.

## The model

The primary tested model is **Qwen3.8-Flash-Next IQ2_XS**
([ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), 68 GB), keeping all
24,576 experts (~34 GiB) resident in RAM via `--expert-cache 24576`.

> [!NOTE]
> Qwen3.8-Flash-Next is frozen as of xe0.2.34-1 (the intake of upstream Strata 0.2.34): it is kept working, but it
> gets no more speed work. Improvements go to Qwen4-35B-A3B only.

Other text models supported by original XeStrata (SC117 Swift, Signal-2, Sync, Qwen3.8-27B YASAKANI,
Inkling-2-Mini, SenseNova-Loop-9B, ERNIE-5.5, GigaChat 4 37B-A4B, etc.) and `image-only` mode remain selectable
in `setup` (full list: [docs/MODELS.md](docs/MODELS.md)).

### Qwen4-35B-A3B

**Qwen4-35B-A3B** (35B total, 3B active) also runs fast on the 890M. It is not yet selectable in `setup`; build
the engine from source with `-DSTRATA_GEOMETRY=q4_lite` (a `q4_lite` binary runs Qwen4-35B-A3B only, not
Qwen3.8-Flash-Next). See [docs/MODELS.md](docs/MODELS.md#qwen4-35b-a3b) for full setup and head-transplant
instructions.

- **Recommended combination**:
  [SC117 abliterated GSQ-RCO IQ3_XXS](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) (or
  [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) +
  [Enpitsu-JA v2](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-v2)'s `Q8_0` output head
  (transplanted across quantization types via `tools/qwen4_output_head.py --out`) + PLE table (Unsloth shard 2,
  11.5 GB) + MTP block.
- Using the Enpitsu-JA v2 head eliminates Japanese script leakage (0/30 leaks even with `script_guard` off) while
  preserving clean translation into Korean and Simplified Chinese.
- Measured on 890M (all 10,240 experts resident, xe0.2.42-1): greedy **64.2 tok/s**, temp 0.7 **62.1 tok/s**,
  3.4K prefill **867 tok/s**.

### Image generation (optional)

Install Qwen-Image-2.1, Mage-Flow, MageTrail, HunyuanImage 3.0, MOSS-Image, Anima, P-H3-Image, or
Nemotron-Labs-Image-30B-A3B through `xestrata --setup`. Browser-based LoRA training
([LORA_TRAIN](docs/LORA_TRAIN.md#browser-workflow-and-api)) and SVG vectorization via Unlimited-SVG
(`POST /v1/images/vectorize`) are also included. See [docs/IMAGE.md](docs/IMAGE.md).

### Translation (optional)

Install PLaMo 3 Translate (2B / 0.8B / 8B) for local DeepL, LibreTranslate, and OpenAI-compatible translation
APIs plus the web Translate tab ([docs/TRANSLATE.md](docs/TRANSLATE.md)).

## Install

On Fedora 44, the rpm is the quickest route. Across rpm, Podman, and source builds, `setup` inspects the GPU and
writes [the settings for the 890M](#the-settings-for-the-890m) automatically.

### 1. rpm (Fedora 44)

1. Download `xestrata-free-0.2.42-1.fc44.x86_64.rpm` and `SHA256SUMS` from
   [Releases](https://github.com/ruc1j/XeStrata-890M/releases/latest) and verify the checksum:

   ```bash
   sha256sum -c SHA256SUMS --ignore-missing
   ```

1. Install the package and add your user to the `render` and `video` groups, then log out and back in. ROCm
   libraries (HIP, rocBLAS, hipBLASLt) come in as recommended dependencies:

   ```bash
   sudo dnf install ./xestrata-free-0.2.42-1.fc44.x86_64.rpm
   sudo usermod -aG render,video $USER
   ```

1. Run `xestrata --setup` in a terminal and answer the prompts (Enter selects the recommended default). It checks
   GPU/RAM/CPU, downloads the model (68 GB), starts the server, and opens `http://127.0.0.1:8095`.
1. Next time, just run `xestrata`.

- **Paths**: models live in `~/.local/share/xestrata`, config in `~/.config/xestrata`, logs in
  `~/.local/state/xestrata` (nothing is written under `/usr`).
- **Update**: install the new rpm with `sudo dnf install ./<file>.rpm` (`xestrata --check-update` checks for new
  releases).
- **Remove**: run `xestrata --remove-data`, then `sudo dnf remove xestrata-free`.

### 2. Podman

Only Podman and `podman-compose` go on the host. The rootless Fedora 44 container bundles the latest release rpm
and ROCm, independent of the host's ROCm version.

```bash
git clone https://github.com/ruc1j/XeStrata-890M.git && cd XeStrata-890M/container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # image with latest release rpm and ROCm libraries
podman compose run --rm xestrata --setup     # initial setup and model download
podman compose up -d                         # http://127.0.0.1:8095 (stop with podman compose down)
```

The host needs the `amdgpu` kernel driver and your user in the `render` and `video` groups. Config and models are
shared with the rpm install under `~/.config/xestrata`, `~/.local/share/xestrata`, and `~/.local/state/xestrata`
(details: [docs/BUILD.md](docs/BUILD.md#podman)).

### 3. From the source

1. Install the build dependencies and ROCm (`./setup.sh --packages fedora44/amd --license free` prints the same
   command):

   ```bash
   sudo dnf install python3 git cmake ninja-build gcc-c++ lld hwloc-devel libzstd-devel libzstd-static \
     vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers blosc2-devel \
     rocm-hip-devel rocm-device-libs rocm-clang rocm-clang-runtime-devel rocblas-devel hipblaslt-devel hipblas-common-devel
   sudo usermod -aG render,video $USER
   ```

1. Clone the repository and run `setup.sh` in free mode:

   ```bash
   git clone https://github.com/ruc1j/XeStrata-890M.git
   cd XeStrata-890M
   ./setup.sh --license free
   ```

   This interactively builds intel/llvm (v7.2.1 with HIP target) and the engine, downloads the model, and starts
   the app. Interrupted runs resume cleanly.

- Next time run `./setup.sh`; terminal chat is `.venv/bin/python chat.py`; update with `git pull && ./update.sh`;
  remove data with `./setup.sh --remove-data`.
- Full build details are in [docs/BUILD.md](docs/BUILD.md).

### The settings for the 890M

`setup` detects an integrated AMD GPU with 64 GB RAM and writes the following into
`~/.config/xestrata/xestrata-iq2_xs.json`:

```json
"args": [ ..., "--expert-cache", "24576", ..., "--mmap-experts", "--no-prefill-borrow" ],
"env": { "XESTRATA_CACHE_HOST": "1" }
```

- **KV cache**: contexts above 8K default to `--kv int8` (`--kv i6r` selects rotated 6-bit).
- **Looped inference**: off by default on 890M (enable with `xestrata --setup --loop on`).
- **Japanese/English draft vocabulary**: run `xestrata --setup --draft-vocab ja` to use `data/draft_vocab_ja.bin`
  (56,554 tokens).
- **RAM headroom**: default system headroom is 6 GiB; adding `"XESTRATA_UMA_HEADROOM_GIB": "3"` to `"env"` frees
  extra room for context or cache when few other apps are open.
- **Service, calibration, and benchmarking**: `systemctl --user enable --now xestrata` runs it as a background
  service; `xestrata --calibrate` tunes local settings; `xestrata --bench` records local speeds
  ([docs/BENCH.md](docs/BENCH.md)).
- **Disabling individual integrated-GPU defaults**: `XESTRATA_HEAD_SKETCH=0` (candidate count:
  `XESTRATA_HEAD_SKETCH_CAND`), `XESTRATA_MTP_Q4=0`, `XESTRATA_BF16_Q8=0`, or
  `xestrata --setup --host-cache off` for the standard expert cache path.

## Using it

- **Web UI**: `http://127.0.0.1:8095` (**Chat**, **Images**, **Tools**, **Video**, **Translate**, **Monitor**, and
  **About** tabs).
- **Terminal chat**: `xestrata chat` (or `.venv/bin/python chat.py` from source).
- **Apps and coding agents**:
   - OpenAI-compatible API: `http://127.0.0.1:8095/v1` (any API key and model name)
   - Anthropic Messages API: `http://127.0.0.1:8095/v1/messages`
   - Responses API: `http://127.0.0.1:8095/v1/responses`
- **Reasoning effort**: **Off / Low / Medium / High** (Web UI, `/think low` in `chat.py`, or `reasoning_effort` in
  API requests).
- **Vision, images, translation, LoRA, and MCP**: available in the Web UI and via `/v1/images/generations`,
  `/v1/images/vectorize`, `/v1/videos`, `/v2/translate`, `/v1/lora/jobs`, and `/v1/skills`. For remote LAN access,
  run `./setup.sh --host 0.0.0.0 --api-key <secret>` (details: [docs/DETAILS.md](docs/DETAILS.md)).
- **Batching, web search, and llama-swap**: see [BATCHING](docs/BATCHING.md),
  [web search](docs/DETAILS.md#web-search), and [LLAMA_SWAP](docs/LLAMA_SWAP.md).

## When something goes wrong

- **PC feels sluggish during first startup**: all experts (~34 GiB) are being loaded into RAM. Wait a few minutes
  without closing the window; if needed, close heavy apps or reduce `--expert-cache`.
- **GPU not detected**: confirm ROCm packages are installed and log out/in after adding your user to `render` and
  `video`.
- **`rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` in logs**: harmless; dense matrix products
  use XeStrata's own WMMA kernels.
- **`the engine stopped unexpectedly`**: usually out-of-memory (Linux OOM killer). Resending restarts the engine
  automatically; close other apps or lower `--expert-cache` if it recurs.
- **`gpu-failsafe` prevents restart**: after a GPU hang, the engine writes
  `~/.config/xestrata/gpu_hang_<PCI>.txt` to avoid freezing the display. Reboot to clear it (or pass `--clear-hang`
  / `XESTRATA_IGNORE_HANG=1` once verified healthy).
- **Decode slows down on long generations**: the GPU throttles at 95 °C. Keep laptop vents clear and stick to the
  default 28 W APU limit.
- **Still stuck**: check [docs/DETAILS.md](docs/DETAILS.md#troubleshooting) and [docs/DIAGNOSE.md](docs/DIAGNOSE.md),
  or open an [issue](https://github.com/ruc1j/XeStrata-890M/issues) with
  `~/.local/state/xestrata/xestrata-<model>.log`.

## How it works

Large MoE models normally require server-class VRAM; XeStrata-890M takes advantage of the 890M's unified memory
to run them on a single laptop.

- **RAM (host USM)**: stores every MoE expert (24,576 experts / ~34 GiB for Qwen3.8; 10,240 experts / ~11 GiB for
  Qwen4) in GPU-cacheable host memory so the GPU reads them directly; only the few experts routed per token are
  evaluated.
- **GTT (GPU pool)**: holds shared dense layers, KV cache, output head, MTP drafter, and scratch buffers.
- **SSD**: holds large PLE embedding tables, reading only the rows needed per token.
- **Speculative decoding (MTP)**: a lightweight MTP layer proposes several next tokens and the main model verifies
  them in one window, preserving main-model quality while accelerating decode.
- **Shared compute engine**: text engines (Qwen3.8, Qwen4, `PlainModel`) and image engines (DiT, VAE) share the
  same GEMM, attention (XeFlash), Walsh-Hadamard transform, and MMVQ kernels (details:
  [docs/DETAILS.md](docs/DETAILS.md#how-it-works)).

## For developers

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before opening pull requests.

- **Build**: compile with intel/llvm v7.2.1 (with HIP target, `tools/intel_llvm_build.py`) in `free`
  (`-DSTRATA_LICENSE=free`) and `contrib-llvm` (`-DSTRATA_LICENSE=contrib`) modes; add `-DSTRATA_GEOMETRY=q4_lite`
  for Qwen4-35B-A3B ([docs/BUILD.md](docs/BUILD.md)). Machine-specific paths and facts belong in git-ignored
  `LOCAL.md`.
- **Tests and lints**:
   - Always run CTest with **`ctest -j1`** on the 890M (parallel GPU tests hang the GPU) with
     `LD_LIBRARY_PATH=.tools/intel-llvm/install/lib`.
   - Microbenchmarks and parity tests: `gemm_bench`, `iq_mmq_parity --bench`, `gr_parity`, `mmvq_parity`,
     `bf16_gemv_parity`, `mtp_glue_parity`.
   - Run `tools/lint/run.sh`, `tools/settings_register.py --check`, `tools/license_class.py`, and `reuse lint`
     before committing.
- **Benchmarking discipline**: cool the GPU below 50 °C and interleave A/B runs to avoid 95 °C throttling bias.
  Keep measurement records outside git under `<data>/records/`.
- **ISA inspection**: compile with `-fsycl-device-only` and disassemble via
  `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1150` to inspect `.vgpr_count` and `.vgpr_spill_count`; annotate
  kernels with `reqd_work_group_size` so AMDGPU sizes the register budget accurately.
- **Documentation**: `README.ja.md` and `docs/*.ja.md` are the originals; keep `README.md` and `docs/*.md`
  synchronized in the same commit.

## Credits

- Upstream projects: [XeStrata](https://github.com/MistVVK/XeStrata) by MistVVK and the XeStrata contributors,
  based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors.
- Models:
   - [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and Qwen4-35B-A3B by the Qwen team.
   - [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (GSQ-RCO quantizations,
     [Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF), and
     [Qwen4-35B-A3B-GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)).
   - [yasono-enpitsu](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-v2) (Enpitsu-JA v2),
     [SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF),
     [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), UkisAI, agentionai, huihui-ai, Ornith AI,
     LLM-jp, Z.ai, Thinking Machines, Preferred Networks, and other model authors (full list:
     [docs/MODELS.md](docs/MODELS.md) and [docs/DETAILS.md](docs/DETAILS.md#credits-and-licenses)).
   - Image models: Qwen-Image-2.1, Mage-Flow, MageTrail, Flux2 VAE, HunyuanImage 3.0, MOSS-Image, P-H3-Image,
     Nemotron-Labs-Image-30B-A3B ([docs/IMAGE.md](docs/IMAGE.md#licenses)).
- Key components and design references:
   - [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT),
     [Project Maya](https://github.com/mw00/project-maya) (MIT),
     [oneMath](https://github.com/uxlfoundation/oneMath) (Apache-2.0,
     [MistVVK/oneMath](https://github.com/MistVVK/oneMath)), [intel/llvm](https://github.com/intel/llvm) DPC++
     (Apache-2.0 WITH LLVM-exception), ROCm device-libs (NCSA),
     [oneDNN](https://github.com/uxlfoundation/oneDNN) (Apache-2.0),
     [AOTriton](https://github.com/ROCm/aotriton) (MIT),
     [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Apache-2.0),
     [stb_image](https://github.com/nothings/stb), [py3langid](https://github.com/adbar/py3langid) (BSD-3-Clause),
     [mermaid](https://mermaid.js.org/) (MIT), [quantscope](https://github.com/1872183316/quantscope),
     [Outfit](https://github.com/Outfitio/Outfit-Fonts) (OFL-1.1), [KaTeX](https://katex.org/) (MIT).
   - Design references: [Splash](https://github.com/incoai/splash), [ninfer](https://github.com/Neroued/ninfer),
     [HyperQwen](https://github.com/syv-ai/HyperQwen), [nextsycl](https://github.com/maxfridbe/nextsycl),
     [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3).
   - See [third_party/main/README.md](third_party/main/README.md) and
     [docs/DETAILS.md](docs/DETAILS.md#credits-and-licenses) for full attribution.

## License

XeStrata is free software. Code written for XeStrata by MistVVK and the XeStrata contributors, and the combined
work as a whole, is distributed under the [GNU Lesser General Public License v3.0 or later](COPYING.LESSER)
(`COPYING.LESSER` and `COPYING`), as is this fork. Code originating from Strata and ggml / llama.cpp (MIT) and
third-party components under `third_party/` retain their respective licenses (notices and GPLv3 Section 7
additional permission: [NOTICE](NOTICE); component inventory:
[third_party/main/README.md](third_party/main/README.md)). XeStrata builds and runs without
`third_party/nonfree/`, and packages contain only free software. Model files carry their own licenses.
