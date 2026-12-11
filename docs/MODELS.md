<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Models and How to Choose

English | [日本語](MODELS.ja.md)

A catalog of all models managed by `xestrata --setup`, their automatic recommendation order, and memory guidelines.
**If unsure, press Enter at `xestrata --setup`'s prompts.**

## Recommendation order and prompts

1. **Multi-GPU systems (2+ GPUs where it fits):** **SC117 Swift** (`IQ3_S`, else `IQ3_XXS`) is offered first.
1. **Standard systems:** setup recommends the first family that fits your PC in this order (families whose Hugging Face
   repository returns 401 are skipped automatically):
   1. **Sync** (XS / S / M)
   1. **Qwen3.8-27B YASAKANI Loop QSA** (`qwen38-yasakani-loop-qsa`)
   1. **SenseNova-Loop-9B (QSA)**
   1. **Qwen3.5-2B** (also runs CPU-only)
1. **Manual-selection only (not offered by default):** Signal-2-Flash-Next, ERNIE-5.5, GigaChat 4 37B-A4B, Edge0,
   Usuzumi-Inkling-2-Mini-A2.5B (v2), and Suzume-1Bv0 (Original / SFT).

- **Three badges:** setup labels entries with **`[Vision]`**, **`[Text only]`**, or **`[Image only / No LLM]`**. The
  **`image-only`** mode runs image generation, tools, and video without installing a text model.
- **Add-ons ON by default:** where supported, QSA, Loop, LLKV, refusal-direction removal (`--refusal-removal`), and
  Twindex (`.twx`) auto-tuning are enabled automatically; on an integrated AMD GPU (the 890M and the like), Loop is
  added to the Qwen3.8-Flash-Next families only with `--loop on`. A 4-layer guard prevents double application of `cvec`
  on already-uncensored models.
- **Size selection:** setup prompts in the order model -> variant -> source -> size. For GSQ-RCO builds, it prefers
  `IQ3_S`, then `IQ3_XXS`, else the highest quality that fits (`UD-IQ4_XS` on Ryzen AI Max with 80 GB+ RAM).
- **Adding models and local GGUFs:** run `xestrata --setup` again to add another model, or
  `xestrata --setup --gguf <file> --name <name>` for local GGUFs
  ([DETAILS](DETAILS.md#installing-from-your-own-gguf-files---gguf)).

## Qwen3.8-Flash-Next (125B MoE)

Experts live in RAM and compute is split across GPU, CPU, and SSD ([how it works](../README.md#how-it-works)). Sizes
are in GB (GiB for Sync).

| Variant | Size | Download | RAM guideline | Notes |
| --- | --- | ---: | ---: | --- |
| Original / Swift 1.5 | **Q2_0** | 66 GB | 48 GB | Fastest, good quality |
| Original / Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | Near Q2_0 speed, slightly better quality |
| Original / Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | Strong balance, very good quality |
| Original / Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | Matches original model quality |
| Coder | **IQ1_M** | 58 GB | 32 GB | Fast for code, weaker outside code |
| Signal-2 (Gyro) | **S** | 59.5 GB | 36 GB (38 GB total) | Manual-only, vision support (TQK6/7) |
| Sync | **Sync-XS / S / M** | 58 / 62 / 68 GB | 24 / 32 / 48 GiB | Mixed-bit `bih3` packs; #1 default recommendation |
| Gyro | **Gyro-S / M / L** | 58 / 92 / 108 GB | 36 / 43 / 59 GB | Uses VRAM to cover RAM shortfall |
| Gyro-Coder | **Coder / Coder-L** | 76 / 84 GB | 26 / 35 GB | Code-focused Gyro quantizations |
| Unsloth | **UD-Q2_0 to UD-Q3_K_XL** | 71-90 GB | 48 GB | Dynamic v3.1; slower below 61-80 GB RAM |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | Slower below 84 GB RAM; higher quality than IQ3_S |
| Unsloth (experimental) | **UD-Q4_K_XL to Q8_0** | 111-188 GB | 48-136 GB | For high-RAM systems |
| AtomicChat | **AD-4.27bpw / AD-5.00bpw** | 94 / 110 GB | 61 GB | Similar speed/quality to IQ3_S (AD-3.84bpw unsupported) |

- **Main sources:** [ISTA-DASLab (Original / Coder)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
  [UkisAI (Swift 1.5)](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
  [hiruhiru2005 / sync-strata (Sync)](https://huggingface.co/sync-strata/Sync-M),
  [agentionai (Signal-2 / Gyro)](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF),
  [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF),
  [AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF).
- **Pre-abliterated variants:** [SC117 (Swift 1.5 / Original)](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)
  and [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF) have refusal removal
  baked into weights, so `cvec` is automatically suppressed.
- **Auto-fetched auxiliary files:** non-abliterated families automatically fetch
  [MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)
  (`cvec`) and [MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)
  (`.twx`) with SHA-256 verification.

## Qwen3.8-27B (Original, QSA, Looped, Looped + QSA)

Qwen's 27B dense model (64 layers: 48 GatedDeltaNet + 16 full attention, 256K context, **`[Vision]`**, Apache-2.0).
Under `qwen3.8-27b` in `xestrata --setup`, choose from **4 sources** (YASAKANI `.yskn`, IQR-V4 `.rad` v2, Unsloth GGUF,
ConceptCountry GGUF) x **4 variants** (`original`, `qsa`, `loop`, `loop-qsa`), sharing the same base weights without
duplicate downloads. **YASAKANI Loop QSA** is the #2 default recommendation.

| Variant | Layout | Extra files | Notes |
| --- | --- | --- | --- |
| **original** | Standard 64-layer dense | none | Baseline (supports MTP / DFlash 2 drafters) |
| **qsa** | QSA on all 16 full-attention layers | `qsa-indexers.safetensors` (~210 MB) | Accelerates long-context prefill and decode |
| **loop** | 3 passes over core 16 layers (24..39) | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B adapter + calibrated MTP |
| **loop-qsa** | Looped (3 passes) + QSA (default) | Both above | Per-pass KV / GDN / QSA state + Twindex `.twx` |

- MTP, Twindex `.twx` ([MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)), and
  refusal-removal `cvec` ([MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal),
  default scale `:1.3`) are ON by default.
- Direct engine flags: `--qsa-indexer`, `--loop-ckpt`, `--loop-passes <1|2|3>`, `--mtp-safetensors`, and
  `XESTRATA_QSA_MODE=all|pre_loop|off`. Looped mode increases KV by ~50%; long contexts stream KV automatically with
  `--kv-resident auto`.

## Inkling-2-Mini

Thinking Machines' 1.8B-active model (128 experts, 3-pass loop, hybrid attention, **`[Vision]`**). Five sources are
supported, all with **QSA**, **Twindex `.twx`**
([MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)), and refusal-removal
`cvec` ([MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)) ON by
default.

| Source | Format / size | Notes |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2 (14.43 GiB) | Single file bundling tokenizer, template, and vision |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | Trellis quantization + vision + `mtp_d4` drafting + QSA |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF (`UD-Q4_K_XL`, etc.) | `dspark` drafting + `mmproj` vision |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | `dspark` drafting + `mmproj` vision |
| **[Official `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20` (22.5 GiB+), `SQ-15` (17.9 GiB+), `SQ-10` (14.3 GiB+) | NVFP4/MXFP8, 4-5 bit, and 2-3 bit packs |

## Other text models

| Model | Parameters | RAM / VRAM guideline | Notes |
| --- | --- | --- | --- |
| **SenseNova-Loop-9B (QSA)** | 9B (dense, 32L x 56 passes) | Q5_K_M on 20 GB VRAM | **`[Vision]`**, 512K context, Apache-2.0; #3 default recommendation; official QSA GGUF + Twindex `.twx` |
| **Qwen4-35B-A3B** | 35B (3B active, 40L, 256 experts) | 16-48 GB RAM (MIX1 `.mix`: 4-16 GB VRAM hybrid up to 32 GB all-resident; 30 GB for `UD-Q4_K_XL`) | **`[Vision]`**, 256K context, Apache-2.0 (`qwen4exp`: PLE + GDN + QSA + HC); [MIX1 `.mix`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-MIX1) (`mix-xs` 10.4 GiB / `mix-s` 12.4 GiB / `mix-m` 15.2 GiB auto-paired with `PLE-IQ4_NL`, `mix-l` 18.9 GiB / `mix-xl` 27.0 GiB auto-paired with `PLE-Q8_0`), [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and [AtomicChat AD GGUFs](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) (including `Quality` / `v2`) + dedicated MTP / DFly2-KV + [Twindex `.twx`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Twindex) + refusal-removal `cvec` ([MistVVK/Qwen4-35B-A3B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Refusal-Removal), SC117 `P3` rank-2 split, L8–L33, default scale `:1.0`) + [Loop adapter](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) (`--loop`; MTP on/off is auto-tuned by startup probe and online Solo guard) |
| **Usuzumi-Inkling-2-Mini-A2.5B (v2)** | MoE (CED-MoE) | 8 GB RAM + VRAM | Manual-only, Apache-2.0, **`[Vision]`**; `CED theta=0.22` + Coda-Preserving LLKV + QSA v3 ON (pre-abliterated, `cvec` skipped) |
| **ERNIE-5.5** | MoE | 3-tier NVMe streaming | Manual-only; Maya-XS/S/M (Maya-GGUF + DSpark), IndrasMirror (10-shard abliterated GGUF), official MXFP4 safetensors |
| **Edge0** | 145B / 120B (Latent MoE) | 86-105 GB disk | Manual-only (`--family edge0 --agree-edge0`); **`[Vision]`** + refusal-removal `cvec` ON |
| **GigaChat 4 37B-A4B** | 37B (4B active) | 24-77 GB RAM | Manual-only; hybrid GDN + MLA/DSA, 1M context, MTP (personal non-commercial license) |
| **Ornith-1.5** | 35B (3B active) | 21-80 GB RAM | **`[Vision]`**; suited to smaller-RAM PCs |
| **llm-jp-4.1** | 32B (3B active) | 30-73 GB RAM | Japanese/English thinking model |
| **Qwen3.6-35B-A3B** | 35B (3B active) | 31-46 GB RAM | **`[Vision]`**; thinking model for smaller-RAM PCs |
| **Qwen3.5-9B** | 9B (dense) | 8 GB RAM + 8-20 GB VRAM | **`[Vision]`**; full weights resident in GPU |
| **Qwen3.5-2B / 0.8B** | 2B / 0.8B (dense) | 4-8 GB RAM / 2-6 GB VRAM | **`[Vision]`** (text-only on CPU); #4 default recommendation |
| **Suzume-1Bv0 / Suzume-1Bv0-SFT** | 1.2B (dense, 18L) | ~3 GB VRAM | Manual-only, **`[Text only]`**, MIT; loads official BF16 safetensors from [Suzume-1Bv0](https://huggingface.co/summerAIO/Suzume-1Bv0) or [Suzume-1Bv0-SFT](https://huggingface.co/summerAIO/Suzume-1Bv0-SFT) directly (12 Reservoir + 6 SWA-512 layers + CausalSDAMemory + TokenBinding, Japanese/English bilingual, model-card sampling with `no_repeat_ngram_size=3` by default) |
| **GLM-5.3-Flash** | 320B (18B active) | 101-165 GB RAM + VRAM | Large thinking model for high-RAM PCs |

## Qwen4-35B-A3B

A model of `qwen4exp`'s q4_lite shape (35B, 3B active, 256 experts).  setup does not offer it yet; run it by these
steps.

The recommended combination is
[yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF)
(UD-Q4_K_XL) with the MTP block Unsloth replaced on 2026-12-07.
The original Qwen4-35B-A3B sometimes mixes Simplified Chinese characters, Hangul and English words into a Japanese
answer (the measurement below).
Enpitsu-JA is an unofficial derivative by an individual that changes the output weights to reduce this mixing.  It is
built on a version made to refuse less, so read its model card before using it.
To use the original weights, pick a quantization from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF); the steps are the same.
Enpitsu-JA's change for Japanese is in the output head alone, so it carries over to another build
([Enpitsu-JA's output head in another build](#enpitsu-jas-output-head-in-another-build)).

1. Build the engine at the q4_lite shape (`-DSTRATA_GEOMETRY=q4_lite`, for example the target `xestrata-engine`
   in `build/free-q4lite`).  The shape is fixed when the engine is compiled, so this engine cannot run
   Qwen3.8-Flash-Next.
1. Download the model's two shards.  Enpitsu-JA's UD-Q4_K_XL is 24.7 GB and 11.5 GB, Unsloth's UD-IQ4_XS 20.5 GB and
   11.5 GB.  Shard 2 is the PLE table, the same file in Enpitsu-JA and Unsloth.
1. The published files are in llama.cpp's layout (the 40 trunk layers and the in-file MTP block, merged tensors).
   `python3 tools/qwen4_split_gguf.py --gguf <shard 1> --out <trunk file>` writes the trunk-only file the engine reads
   (24.1 GB for UD-Q4_K_XL, 19.9 GB for UD-IQ4_XS).  The PLE table stays in shard 2, which the engine reads with
   `--ple-gguf`.
1. `python3 tools/qwen4_mtp_rt.py --gguf <a file with the MTP block> --out <MTP folder>` writes the files the draft
   layer reads from the MTP block (about 290 MB).
   Give `--gguf` the file `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf` (1.7 GB) of Unsloth's repository: it holds the MTP block
   replaced on 2026-12-07, and more of its drafts are accepted than of the old block's.
   Enpitsu-JA's shard 1, and an Unsloth shard 1 downloaded before 2026-12-07, hold the old MTP block.  Given a shard 1,
   `--gguf` writes from the MTP block in it.
   The trunk file leaves the MTP block out.  Once the trunk file and the MTP folder are written, shard 1 is no longer
   needed.
1. Make the pack and the expert profile:
   `python3 tools/iq_pack.py --gguf <trunk file> --out <pack> --compat-bf16` and
   `python3 tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out <pack>/expert-profile.bin`.
1. Give the engine `--pack <pack> --native <trunk file> --native-dense-gguf <trunk file> --ple-gguf <shard 2>
   --expert-profile <pack>/expert-profile.bin --expert-cache 10240 --mtp <MTP folder> --spec 4 --spec-min-p 0.5
   --mtp-hnorm pooled --prefill auto --kv int8`.
   On an integrated GPU `--mtp-hnorm` defaults to stream, the value for Flash-Next.  These steps give pooled (with the
   new MTP block the speed was the same with either).
   Without MTP, leave out `--mtp`, `--spec-min-p` and `--mtp-hnorm` and give `--spec 2`.  A native pack needs `--spec` 2
   or more.
   Without `--native-dense-gguf`, the `--ple-gguf` file is read as dense tensors as well, and the tensors it then holds
   twice are refused.

The speeds on the Radeon 890M (all 10,240 expert slots in RAM; decode over 6 chats, greedy, 200 tokens):

| Model | decode (new MTP) | decode (old MTP) | decode (no MTP) | prefill (3,389 tokens) | prefill (14,468 tokens) |
| --- | --- | --- | --- | --- | --- |
| Enpitsu-JA's UD-Q4_K_XL | 42.1 tok/s | 38.2 tok/s | 26.9 tok/s | 608 tok/s | 598 tok/s |
| Unsloth's UD-IQ4_XS | 47.2 tok/s | 43.7 tok/s | 30.1 tok/s | 589 tok/s | 592 tok/s |

With the new MTP block about 60% of the tokens come from accepted drafts.  The greedy answers are the same with the
new block, the old one and none.

How often a Japanese answer holds another language was measured too: 20 Japanese questions and 10 English passages to
translate, not thinking, no sampling named, up to 500 tokens, sent twice, counting the answers with a mix.

| Model | Answers with Simplified Chinese characters or Hangul (of 30) | Answers with English words in a Japanese sentence (of 30) |
| --- | --- | --- |
| Unsloth's UD-IQ4_XS | 15, 14 | 11, 8 |
| Unsloth's UD-IQ4_XS, `script_guard` `ja` | 0, 0 | 12, 9 |
| Enpitsu-JA's UD-Q4_K_XL | 0, 0 | 0, 2 |

To stop the Simplified Chinese characters and Hangul with the original weights, give a request's `script_guard` the
value `ja` ([DETAILS.md](DETAILS.md), "Other languages' characters kept out of the answer").  It does not stop the
English words.

serve recognises Qwen4-35B-A3B from the pack's chat template.  That template takes only the efforts off, low, high and
xhigh, so a request's `medium` is read as `high` and `max` as `xhigh`.
The levels shown in the web page and `/health` are none, low, high and max, with high the default.
A request that names no sampling gets the model card's values (thinking: temperature 1.0, top_p 0.95, top_k 20; not
thinking: 0.7, 0.8, 20 with presence_penalty 1.5).
Enpitsu-JA's author recommends a presence_penalty of 0 or 0.5; a request's `presence_penalty` sets it.  In the
measurement above 0 to 2 of 30 answers held a mix at 0, at 0.5 and at 1.5.
The config's `"effort_position": "end"` is not used for this model.

### ISTA-DASLab's GSQ-RCO builds

The four builds of
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (IQ2_S,
Q2_K_XL, IQ3_XXS, IQ3_S) run on the same engine.
They are GGUFs with a quantization type chosen per tensor, and the experts' types differ from layer to layer (gate
and up IQ1_S to IQ3_S, down IQ1_S and IQ2_XXS to IQ3_S).
The engine computes every type on the GPU in the file's own quantization.
They quantize the original weights, so Simplified Chinese characters and Hangul get into Japanese answers as
with Unsloth's builds: of the 30 prompts of the measurement above, sent once, 12 answers of IQ2_S and 11 of IQ3_XXS
held such characters.

The steps are the ones above, with two differences.

- The n-gram table (the PLE table) is published as a file apart from the builds, the same one for every build.
  Download `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB) or `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (41.0 GB) and give
  it to the engine as `--ple-gguf`.
  Unsloth's shard 2 (the same table in IQ4_NL, 11.5 GB) works too; the table below was measured with it.
  On a PC with 64 GB of RAM the BF16 table does not fit in RAM beside the experts, so the engine reads its rows from
  the SSD.
  IQ3_XXS's decode (with MTP, without) and its prefill of 3,389 tokens were 53.7, 34.5 and 610 tok/s with shard 2,
  53.1, 34.3 and 610 tok/s with the Q8_0 table, and 52.8, 32.9 and 548 tok/s with the BF16 table.
  `tools/qwen4_split_gguf.py` and `tools/qwen4_mtp_rt.py` run without the table beside shard 1 under shard 2's name.
- The MTP block is in shard 1 (the new one of 2026-12-07, the same in the four builds).
  `tools/qwen4_mtp_rt.py --gguf <shard 1>` writes it.

Speed on the Radeon 890M (the conditions of the table above; MTP with `--spec 4`).

| Build | Shard 1 | decode (MTP) | decode (no MTP) | prefill (3,389 tokens) | prefill (14,468 tokens) |
| --- | --- | --- | --- | --- | --- |
| IQ2_S | 13.4 GB | 62.7 tok/s | 36.6 tok/s | 622 tok/s | 609 tok/s |
| Q2_K_XL | 14.5 GB | 55.6 tok/s | 35.4 tok/s | 621 tok/s | 612 tok/s |
| IQ3_XXS | 15.5 GB | 53.7 tok/s | 34.5 tok/s | 610 tok/s | 605 tok/s |
| IQ3_S | 16.6 GB | 53.4 tok/s | 33.0 tok/s | 607 tok/s | 604 tok/s |

The greedy answers were the same with and without MTP in every build.

The decode speed follows from the weight bytes a token reads.
`python3 tools/decode_bytes.py --gguf <shard 1 or the trunk file>` counts them by role (of the routed experts only
the ones the router picks, of the dense tensors all).
IQ2_S reads 2.1 GB a token, Unsloth's UD-IQ4_XS 2.7 GB and Enpitsu-JA's UD-Q4_K_XL 3.1 GB.
Set against the decode without MTP (36.6, 30.1 and 26.9 tok/s), each reads at 77 to 84 GB/s.
The routed experts are 15 to 22% of those bytes; the rest is the projections of the attention and recurrent layers
(about four tenths), the hyper-connections and the output head.
The GSQ-RCO builds are fast because these dense tensors are smaller too, not the experts alone.

#### Enpitsu-JA's output head in another build

Enpitsu-JA's change for Japanese is in the four tensors of the output head alone (`output.weight`,
`output_hc_norm.weight`, `output_hc_down.weight`, `output_hc_up.weight`).
A build that holds `output.weight` in Enpitsu-JA's type (Q6_K) takes the four into its trunk file in place:
GSQ-RCO's Q2_K_XL, IQ3_XXS and IQ3_S, and Unsloth's UD-IQ4_XS.
When the two builds hold `output.weight` in different types (such as Enpitsu-JA v2's Q8_0 head, or writing into
GSQ-RCO's Q5_K IQ2_S), pass `--out <new trunk file>` to write a new GGUF keeping the base file's metadata and trunk
tensors byte for byte while taking the four head tensors in the donor's own types and sizes.
The rest of the model stays the build's own: the change that makes the version under Enpitsu-JA refuse less, which
is in the middle layers, does not come with the head.

1. For an in-place same-type copy, copy the trunk file (`cp --reflink=auto <trunk file> <copy>`) and run
   `python3 tools/qwen4_output_head.py --donor <Enpitsu-JA's shard 1> --gguf <copy>`.
   Each tensor keeps the copy's type and place: a tensor of the same type gets the bytes, a small tensor of another
   type the values. It takes a few seconds.
   When the head types differ, skip copying and run
   `python3 tools/qwen4_output_head.py --donor <donor shard 1> --gguf <trunk file> --out <new trunk file>`.
1. Build the pack from the copy (or new trunk file) with `tools/iq_pack.py`, as in the steps above. The pack keeps the
   three small tensors itself, so it is built after the head is written.
   The MTP folder and the n-gram table are the original build's.

Measured on the Radeon 890M with GSQ-RCO's IQ3_XXS (the answers with another language are out of 30, two rounds
with the head and one for the build as published; the speed's conditions are the table's above).

| | Answers with Simplified Chinese characters or Hangul | Answers with English words in a Japanese sentence | decode (MTP) | decode (no MTP) |
| --- | --- | --- | --- | --- |
| GSQ-RCO's IQ3_XXS | 11 | 7 | 53.7 tok/s | 34.6 tok/s |
| The same build with Enpitsu-JA's head | 0, 0 | 0, 0 | 53.6 tok/s | 34.6 tok/s |

The head's size does not change, and neither does the speed; the MTP's drafts are accepted as often.
Three of the 60 answers with the head held a short fragment out of context, one each ("荊州・益州を;base=得て" and
the like). Enpitsu-JA's own answers to the same prompts sometimes hold a fragment of the same form
("益州（蜀）を;base>として").

A build with the head no longer translates into Korean or into Simplified Chinese, and neither does Enpitsu-JA.
Asked for three sentences each, it returned the three Korean ones in Japanese, and of the Chinese ones two in English
and one in Traditional characters. The build as published translated all six.
The other answers were compared over 163 requests (answers in Japanese and in English, Python code, word problems,
tool calls, output that follows a JSON schema, thinking, a context of 38,000 tokens), and as many of them were right
as with the build as published.
Of the 84 Japanese answers among them, those with Simplified Chinese characters or Hangul were 33 for the build as
published and 1 for the build with the head (a dish's name in an answer on Korean food).

### Upstream's `.strata` builds

The Compact, Balanced and Ultra builds upstream publishes at
[strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) (format strata_v1.2)
run on the same engine.  The experts' weights are computed on the GPU in the file's own quantization.  Each expert has
its own, so the pack holds experts of different sizes one after another.

1. Fetch one `.strata` file (Balanced is 22.6 GB).  The PLE table is Unsloth's shard 2, or
   `Qwen4-35B-A3B-PLE-Q4.gguf` of the same repository.
1. Turn the dense tensors into a GGUF with `terminal/tools/qwen4_strata_to_gguf.py` of upstream's source:
   `python3 qwen4_strata_to_gguf.py --strata <.strata> --hf-dir <tokenizer folder> --ple-gguf <a GGUF with the PLE constants> --out <dense GGUF>`
   (3.6 GB for Balanced).  `--hf-dir` is a folder with the three files of the repository's `tokenizer/` in
   `tokenizer-compat/` and `generation_config.json` above it.  `--ple-gguf` only reads the header's `qwen4exp.ple.*`
   keys, so the trunk-only file of step 3 above serves.
1. Make the pack: `python3 tools/iq_pack.py --gguf <dense GGUF> --out <pack> --compat-bf16`, then
   `python3 tools/qwen4_strata_pack.py --strata <.strata> --out <pack>` repacks the experts (an `experts.v2.bin` of
   19.5 GB for Balanced), and the profile is
   `python3 tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out <pack>/expert-profile.bin`.
   Once the pack is made the `.strata` file is not needed.
1. Give the engine `--pack <pack> --native <dense GGUF> --native-dense-gguf <dense GGUF> --ple-gguf <the PLE table's GGUF>
   --expert-profile <pack>/expert-profile.bin --expert-cache 10240 --prefill auto --kv int8 --spec 2`.
   Every expert is computed on the GPU, so `--expert-cache` is 10240 (all of them).  The MTP folder written from
   Unsloth's file in step 4 above serves as it is
   (`--mtp <MTP folder> --spec 4 --spec-min-p 0.5 --mtp-hnorm pooled`).

On a Radeon 890M (Balanced), decode ran at 38.0 tok/s with the MTP and 26.2 tok/s without (six chats, greedy, 200
tokens), prefill at 612 tok/s for 3,389 tokens and 597 tok/s for 14,468.  The greedy answers are the same with and
without the MTP.  The same file on upstream's standalone engine (HIP) gave 27.3 and 23.9 tok/s of decode and 285 and
280 tok/s of prefill.

## Image, video, and translation models

- **Image generation, editing, and SVG:** Qwen-Image-2.1, Mage-Flow, MageTrail, HunyuanImage 3.0, MOSS-Image, Anima,
  P-H3-Image (Mode C ON by default), Nemotron-Labs-Image-30B-A3B (English-only, NVIDIA non-commercial), and
  **Unlimited-SVG** (MIT) in Tools. See [IMAGE.md](IMAGE.md).
- **Translation:** PLaMo 3 Translate (2B / 0.8B / 8B). See [TRANSLATE.md](TRANSLATE.md).
- **Licenses:** each model carries its own upstream license ([credits and licenses](DETAILS.md#credits-and-licenses),
  [NOTICE](../NOTICE)).
