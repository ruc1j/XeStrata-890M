<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeStrata on Intel GPUs

English | [日本語](XE.ja.md)

This document records how XeStrata's engine runs on Intel GPUs and how that was checked: what the engine requires of the GPU, and the ported arithmetic and its validation.
How to use it is in the [README](../README.md) and the [details](DETAILS.md); how to build it, what setup does and the packages it needs, in [BUILD](BUILD.md).
The Japanese version ([XE.ja.md](XE.ja.md)) is the original; this is its translation.

XeStrata xe0.2.45-1 runs Strata's engine on Intel GPUs through Level Zero and SYCL; its version is the upstream
version it has integrated and the count of XeStrata's releases on it, from 1, joined by a hyphen (xe0.2.8-1; on an
upstream pre-release such as the beta, the deb and rpm packages take "~" for its "-": xe0.2.0-beta-1 is 0.2.0~beta-1, a
version before the release 0.2.0-1, which upgrades it; releases before 2026-10-13 added a number from the second one on:
xe0.1.40.2.1).
It is ported from Strata 0.1.24 (`3ce2523c2823687de5372be3af58534f56cbf286`) and carries the changes that apply to this
fork up to upstream Strata 0.2.45 (engine 0.1.97, `233fe3b`)
(the sections from [Integration through Strata 0.1.97](#integration-through-strata-0197) down to [Integration through Strata 0.1.38](#integration-through-strata-0138)).
The same SYCL code is compiled with intel/llvm for NVIDIA GPUs as well (the contrib-llvm build, [Build and run](BUILD.md#build-and-run)).
Upstream's CUDA build is retired and its sources are removed.
Upstream Strata (`3ce2523`) keeps them, and each Xe source names the CUDA file it ports in a comment.

It is developed and measured on an Intel Arc Pro B70 (Xe2, 32 GB); the speeds in the records are that card's unless they say otherwise.
On NVIDIA it is checked on an RTX 4070 and an RTX 3070.
The engine chooses its paths from what the GPU reports (AGENTS.md, the first rule).
The prefill path's matrix products use a kernel of their own on Xe2's XMX (xmx_gemm), a joint_matrix product that takes the reported tile shape on the Arc A series' XMX and NVIDIA's tensor cores (mma_gemm), the same product through the WMMA instructions on RDNA3 and RDNA4.
A GPU without matrix engines uses the DP4a paths instead.
The experts' products in int8 (their quantized blocks as they are, iq_mmq) run on Intel's XMX (Xe2, Xe-HPG), NVIDIA's tensor cores (Turing on) and the WMMA of RDNA3 and RDNA4, and take DP4a only on a GPU without matrix engines.
Volta, whose matrix engines have no int8, takes the FP16 path.
Qwen3.8's prompt keeps the FP16 path on a GPU that runs xmx_gemm (faster there on the B70).
The startup log reports the chosen path together with its tile shape (`XMX 8x16x16/16`, `joint_matrix 8x8x16/8`, `WMMA 16x16x16/32`, `DP4a`, etc.).

Dense matrix product timings on Arc A series (Alchemist / DG2: Arc A380, 128 CU, compute-runtime 26.05, IGC 2.28.4; reports `joint_matrix 8x8x16/8` for both FP16 and BF16):

| Shape (T × N × K) | Type | DP4a (`XESTRATA_NO_XMX=1`) | Own `mma_gemm` (`joint_matrix 8x8x16/8`, free) | oneMKL (contrib default) |
| --- | --- | --- | --- | --- |
| 4096 × 2560 × 2560 | FP16 | 20.08 ms (2.67 TFLOPS) | 12.23 ms (4.39 TFLOPS) | 5.20 ms (10.33 TFLOPS) |
| 4096 × 2560 × 2560 | BF16 | 20.91 ms (2.57 TFLOPS) | 12.23 ms (4.39 TFLOPS) | 5.16 ms (10.40 TFLOPS) |
| 4096 × 10240 × 2560 | FP16 | 84.32 ms (2.55 TFLOPS) | 48.37 ms (4.44 TFLOPS) | 13.77 ms (15.60 TFLOPS) |
| 4096 × 10240 × 2560 | BF16 | 88.23 ms (2.43 TFLOPS) | 48.36 ms (4.44 TFLOPS) | 13.72 ms (15.65 TFLOPS) |

In `iq_mmq_parity --bench` (16 experts × 256 rows), `llmjp-q4_k_m` ran at 24.21 ms on int8 XMX vs 40.22 ms on DP4a and 30.79 ms on FP16 `joint_matrix 8x8x16/8` vs 33.38 ms on DP4a; `ornith-q4_k_m` ran at 13.23 ms on int8 XMX vs 18.55 ms on DP4a.

A smaller card is checked by making the B70 look like one.
`XESTRATA_VRAM_LIMIT_MIB` caps the VRAM the engine sees, `XESTRATA_MAX_ALLOC_MIB` the largest allocation it assumes, and
`XESTRATA_NO_XMX=1` takes the paths without the matrix engines.
The processor's own graphics (a UHD 770 on the development machine) is a second, real configuration for checks.

## A review of the 890M's decode

One window of Qwen3.8-Flash-Next's decode was timed stage by stage, candidates for a faster window were listed for each stage, and they were implemented and measured one at a time, the largest expected gain first (2026-11-16 and 17).
Thirty-one changes went in. The 890M's decode of the greedy six chats (IQ2_XS, `--spec 4`, `--max-context 32768`, three interleaved rounds) went from 36.47, 36.45 and 35.91 tok/s to 42.15, 42.66 and 42.19 tok/s (36.28 to 42.33 on average, +16.7%). The answers are the same as before.
Each change is either chosen from what the device reports (an integrated GPU, the HIP backend) or gives the same bits on every GPU.

### One window's time by stage

Before the changes one window took 76.4 ms and gave 2.64 tokens on average (the mean of the six chats' 433 windows, measured with the per-stage clocks).

| Stage | Time in a window | Share | Mainly |
| --- | --- | --- | --- |
| Experts | 22.3 ms | 29.2% | the experts' products 18.8, the shared expert and the quantization 2.9 |
| GDN (36 layers) | 18.9 ms | 24.7% | the qkv GEMV 6.0, out-proj 4.1, z 4.1, the recurrence 3.9 |
| Hyper-connection reads | 18.6 ms | 24.3% | the second read and the router 10.0, the first read 8.5 |
| QSA attention (12 layers) | 5.9 ms | 7.7% | the GEMVs of q and the indexer's query 2.8, out-proj 1.4 |
| Speculative decoding's drafts | 5.6 ms | 7.4% | the MTP drafts |
| Output head | 3.9 ms | 5.0% | the product over 338 MB of IQ4_XS |
| Waiting on the GPU | 1.7 ms | 2.2% | the kernels that wait for the host, and empty launches |
| Host | 0.4 ms | 0.5% | the per-layer plan, the commit and the output |

The per-stage clocks slow a window down: without them one window takes about 72 ms.
The gaps between kernel launches are inside the stages' times. Measured by adding empty launches to every layer, one launch costs about 2 us (576 more launches a window: -1.5%).

### What went in

The numbers are the 890M's decode of the greedy six chats, the mean of three interleaved rounds before and after that change (four where it says so). The answers are the same before and after each.

- The window graph when every expert is in the cache: since `STRATA_ADAPT_LAG` became 2 by default (the merge of 2026-10-25), a window ran the graph the host plans layer by layer even with every expert in the cache.
  What a setting that does not wait for a swap's copy has to stop is only the plan in which the device reads the residency table layer by layer (`STRATA_VERIFY_DEVICE_PLAN`). The window graph that does not ask the host is chosen window by window from the host's table, so it is now used with that setting as well.
  The per-layer round trips between the GPU and the host go, and so do the kernels that wait for the host. 36.01 → 36.58 tok/s (+1.6%).
- Side branches: whether the window graph takes its side branches (the GDN layer's ab and z, and the shared expert, beside the other kernels) is decided at start-up by timing a graph of small kernels. With ROCm 7.2 the difference it measures became 1 to 4%, short of its 5% line, and the branches were not used.
  On an integrated GPU on the HIP backend, the window graph that does not ask the host now takes the branches whatever that measurement says (`STRATA_DF_BRANCH=0` turns them off): what the branches give a window is their overlap with the experts' memory-bound kernels, and the start-up graph has none of those.
  The graph the host plans is still decided by the measurement (on the 890M the branches take it from 36.44 down to 36.22 tok/s). 36.78 → 37.72 tok/s (+2.6%).
- How the ROCm runtime waits: on a machine whose AMD GPUs are all integrated, the engine puts `ROC_CPU_WAIT_FOR_SIGNAL=1` into its environment before it lists the devices (a value the user set stays as it is; Linux only).
  When a command waits for one on another queue, the ROCm runtime by default queues a barrier that waits on the GPU; with this setting it waits on the CPU. The side branches split each layer over queues and join them, so every join takes this wait.
  37.72 → 38.10 tok/s (+1.0%). The prefill of a 2,669-token prompt is 329.8 → 329.1 tok/s, within the noise.
- Speculative decoding's cost table: the round time `STRATA_SPEC_COST` keeps for each window width could go wrong and stay wrong, and the windows then stayed too narrow or too wide to the end of the process (34.0 to 35.6 tok/s, 4 of about 60 starts).
  A width's first three times now count by their least, not their mean. After that a time shorter than the mean is followed with a weight of 0.25 and a longer one with 0.1, and a longer one is cut at 1.25 times the mean. The MTP chain tries a width again that has not been timed for more than 128 rounds, when its drafts are at least 0.5 likely to hold.
  None of the 14 starts after the change had a table gone wrong. `STRATA_DECODE_TIMING=1` also prints, for each request, a line with how many windows took each width and the cost table.
- `--lookup-chain 2`: where the cost rule is the default (an integrated GPU on the HIP backend), `--lookup-chain 2` is now the default, with `--mtp` and the suffix drafts and none of `--batch`, pipelined windows and `--draft dflash2` (`--lookup-chain 0` turns it off).
  The cost of an added row is estimated from the times DraftPolicy measured, and a row is added only where it pays. The window's limit goes from 6 rows to 8, and verify's device buffers from 72.5 MiB to 86.6 MiB. 38.03 → 38.31 tok/s (+0.7%, four rounds).
- The rows of zeros the combine read: the window graph that does not ask the host has no share computed by the CPU. The CPU's rows it filled with zeros in every layer (10 rows a token) are no longer written, and the combine reads only the rows the GPU computed. The result is bit-identical (`native_multi_parity`).
- The grid of the QSA indexer's scores: the score kernels launched a grid sized from `--max-context` (1,025 work-groups a layer at 32768), and the work-groups past the context returned at once.
  The grid is now a fixed one sized from the number of compute units (64 work-groups on the 890M), and each sub-group steps to the blocks a grid's width further on. The scores are bit-identical (`qsa_score_parity`).
- The indexer while the context is shorter than the selection's width: while the context is 2,051 cells or fewer, the selection is every cell and reads no score. For that long the indexer's query product (2.6 MB of weights a layer) and the scores are skipped (`STRATA_QSA_SKIP_IDENTITY=0` for the former behaviour).

The last three together give 38.20 → 38.66 tok/s (+1.2%).

With these eight in, the stages were timed again and the candidates searched twice more; eight more changes went in.

- Where the shared expert's side branch forks: it forked after the router, the top-10 and the plan. The shared expert reads only the layer's input, so it now forks ahead of the router (`STRATA_SH_EARLY=0` for the former place).
  The router's GEMV, the top-10 and the plan leave the memory bandwidth free, and the shared expert's weights (about 2.7 MB a layer) are read meanwhile. Only the order of the launches changes. 38.82 → 38.92 tok/s (+0.3%, two rounds; a third started from a cold GPU and is left out).
- The PLE rows of drafts the window does not verify: the draft layer reads each draft's PLE row ahead. When the cost rule left the last draft out of the window, its row is not read (`STRATA_PLE_SKIP_DROPPED=0` for the former behaviour).
  A window's launch waits for every read in flight, so the wait before the launch goes from 0.21 ms a window to 0.16 ms.
- The PLE projections: layer 1's key and value projections (65.5 MB of BF16 weights) ran in a row at the start of layer 1. In the window graph that does not ask the host they are launched at the window's start on a third queue and joined at layer 1 (`STRATA_PLE_BRANCH=0` for the former place).
  The same kernels on the same inputs. The decode difference is within the noise; a window is 0.03 to 0.04 ms shorter.
- The MTP window's cap: where the cost rule is the default, the MTP's windows go up to one row more than `--spec` when `--mtp-max-t` is not given (5 rows with `--spec 4`; `--mtp-max-t 4` for the former cap).
  A window gives 2.72 tokens instead of 2.62, 38.78 → 38.97 tok/s (+0.5%). A cap of 6 rows was no faster (38.75 → 38.73 tok/s), so it is one row only.
- The thread that reads the PLE table: on an integrated GPU on the HIP backend the token thread submits and reaps the table's direct reads (`--ple-io-thread` for the I/O thread). Through the I/O thread, the last read, which the window's launch waits for, takes two more thread hand-offs.
  The wait before the launch goes from 0.21 ms a window to 0.12 ms, 38.81 → 38.87 tok/s. The SSD keep-alive goes on in this mode as well, on a thread of its own.
- The draft layer's norm: on an integrated GPU on the HIP backend, `--mtp-hnorm stream` (the draft layer's hidden input normalized per hyper-connection stream) is now the engine's default (`--mtp-hnorm pooled` for the former norm).
  Setup has written the flag into an integrated GPU's configuration since 2026-10-29, but a configuration made before that, or by hand, ran the pooled norm; so did the one these measurements used. A window gives 2.91 tokens instead of 2.70, 39.04 → 40.52 tok/s (+3.8%).
- The GDN step's barriers: the window's GDN step had two barriers for every row of the window. Each row has its own slots for the sums, so the output sums now follow the row loop and a row has one barrier. The order of the additions is the same and the result is bit-identical (`gdn_step_parity`).
  As a kernel on its own a three-row step goes 73.2 → 62.1 us; decode 40.60 → 40.79 tok/s (+0.5%).
- How the window's width is chosen: the cost rule took the width with the most expected tokens per round time of the window itself. It now takes the width with the most expected tokens less lambda times the round time, lambda being the rate of the whole stream of windows (`STRATA_SPEC_RATE=0` for the former choice).
  A window of unsure drafts gets narrower and one after sure drafts wider. As many drafts are accepted and fewer are verified, 40.51 → 40.64 tok/s (+0.3%, four rounds).

With the later eight the decode is 38.82 → 41.01 tok/s (+5.6%) against the first eight alone, three interleaved rounds.

After that the gfx1150 ISA of the main kernels was read beside the source for waits and reads the source does not ask for, and seven more changes went in. All of them give the same bits.

- The hyper-connection read's up: for each of a lane's two rows it read every token's lo (10 float4) from local memory; a store of the first row's result sat between them, so the compiler could not drop the second row's reads. Each token's lo is now read once for both rows.
  The local-memory reads go from 112 to 72 with four rows; as a kernel on its own a three-row read goes 103.6 → 99.2 us, decode 40.49 → 40.89 tok/s (+1.0%, four rounds).
- IQ2_S's sign mask: the compiler turned the expression that spreads the sign bits into a byte mask back into a 32-bit multiply (quarter rate on gfx11), eight of them a step of a gate/up row. The AMD device compile now builds the mask with a subtract and an xor.
  As a kernel on its own the experts of a three-row window go 441.2 → 438.1 us.
- The expert rows' addresses: the rows of an integrated GPU on the HIP backend derived each step's block and sub-block with a divide and a modulo and its place with a multiply. A lane's sub-block is the same for every step, so it is computed once a lane and a step is a constant further on.
  As a kernel on its own the gate/up rows' change gives 438.2 → 432.8 us and the down rows' 432.2 → 429.3 us more; decode 41.52 → 41.92 tok/s (+1.0%, four rounds).
- The hyper-connection read's down: where the rows' sums are spread over the sub-group, a conditional between two elements of an array had become a compare and a select for each of 16 elements. Both values are now taken first and then chosen. As a kernel on its own a four-row read goes 102.9 → 102.2 us.
- The GDN quantization: in the closing norm and quantization kernel the loop of the two sub-group reductions was not unrolled, and the branch that picks the exchange instruction stayed at run time. Unrolled, the kernel goes from 537 lines to 366.
- The experts' barriers: the gate/up and the down kernels of an integrated GPU on the HIP backend no longer take a barrier the data flow does not need (the first of a chunk of entries).
- The plan of a layer: the plan kernel of a window with every expert in the cache read the experts' numbers twice; it is one pass now, and the total is no longer reduced a second time.

With these seven the decode is 40.99 → 41.92 tok/s (+2.3%) against the sixteen before them, three interleaved rounds.

After these, eight more went in that take small launches off the main queue's chain and waits out of the kernels. All of them give the same bits.

- The table of the hyper-connection read's up: an up group of the fused kernel took a barrier only to copy the tokens' table into local memory. The copy now happens while the rows' loads are awaited. As a kernel on its own a four-row read goes 103.4 → 102.4 us.
- The GDN step's k: every row read its 32 values of k from local memory twice (before and after a barrier), two at a time. They are read once as float4 and held in registers over the barrier; the registers for that come from building the addresses of the state's write-back again.
  The VGPRs go from 126 to 104; as a kernel on its own a three-row step goes 61.8 → 60.1 us and one with three pending rows 71.0 → 64.1 us, decode 41.80 → 42.11 tok/s (+0.7%, four rounds).
- The BF16 GEMV (the router, the PLE and the indexer's projections): the barrier that only waited for the zeros of the sums' slots is gone. Zeros are written to the slots no sub-group writes, and nothing else. Its decode was measured together with the GDN step's change above.
- The router's top-10: in a window with every expert in the cache the top-10 runs inside the launch that plans the layer (`STRATA_PLAN_FUSE=0`: the two launches). Decode 42.24 → 42.52 tok/s (+0.7%, four rounds).
  A layer has one launch less. From the cost measured by adding empty launches (about 2 us each) the estimate was +0.14%: a small launch in the main queue's chain costs more than an empty one.
- The quantization of the experts' input: in a layer of that form the q8_1 image of the layer's input is written by more work-groups of the plan's launch. The shared expert's side branch forks right after the read and makes the same image on its own queue (`STRATA_Q8_PLAN=0`: as before). Decode 42.48 → 42.53 tok/s, within the noise.
- The attention's gate and quantization: the merge, the gate and the q8_1 quantization of a QSA layer, three launches, are one (`STRATA_QSA_MERGE_FUSE=0`: as before). Decode 42.53 → 42.71 tok/s (+0.4%, four rounds).
- The MTP draft layer: the norms of the embedding and of the hidden input write their q8_1 images themselves, K's norm and RoPE are one launch, and the last residual write is folded into the last read. The verify window's last write is folded into the head's read as well (`STRATA_MTP_GLUE_FUSE=0`: as before). Decode 42.61 → 42.68 tok/s, within the noise.
- The verify window's start and end: the window's inputs (the tokens, the steps, the positions and the PLE rows) are copied in one launch. The greedy pick's kernel also checks the logits for a NaN or an infinity, so the launch that only checked them no longer reads the same logits again (`STRATA_WINDOW_GLUE_FUSE=0`: as before). Decode stays at 42.71 tok/s, no difference.

With these eight the decode is 41.35 → 42.33 tok/s (+2.4%) against the twenty-three before them, three interleaved rounds.

### What did not go in

- Reading the PLE rows after the launch in the window graph that does not ask the host was slower, 37.25 → 37.01 tok/s.
- Splitting off the z GEMV after qkv to overlap it with the GDN recurrence gave 37.79 → 37.29 tok/s (-1.3%).
- Reading the experts' weights with wide 32-bit and 64-bit loads did not change the number of load instructions: the compiler already merges the 16-bit reads. Only the non-temporal hint changed, and it gave 37.29 → 36.89 tok/s (-1.1%).
- Computing the GDN recurrence lane by lane was slower as a kernel on its own, a three-row step 74.5 → 110.4 us, and the choice at start-up never picked it.
- A GDN step in which a lane keeps one column's state gave the existing forms' bits, but was slower as a kernel on its own, a three-row step 72.7 → 144.5 us: the compiler takes 256 VGPRs for it, and fewer waves run at once.
- Writing the GDN state back after the pending rows under the window's rows made no difference as a kernel on its own (a three-row step with three pending rows 110.8 us and 114.8 us).
- `GPU_MAX_HW_QUEUES=8` gave 38.75 → 37.12 tok/s (-4.2%), and `ROC_ACTIVE_WAIT_TIMEOUT=50` 38.75 → 38.80 tok/s, no difference; neither went in.
- Dropping the non-temporal hint from the loads of the Q2_0 down rows made no difference, 39.07 → 39.05 tok/s.
- The ROCm runtime's settings (`DEBUG_HIP_DYNAMIC_QUEUES=0`, `DEBUG_HIP_FORCE_GRAPH_QUEUES`, `DEBUG_CLR_GRAPH_PACKET_CAPTURE`, `DEBUG_CLR_BATCH_CPU_SYNC_SIZE=1`) and `STRATA_WAIT_SLEEP_US=20` all stayed within the noise, 40.7 to 41.3 tok/s. A higher priority for the window's queue gave -0.6%.
- In the expert rows, five loads instead of six in a down row (440.9 → 443.2 us with three rows), 64 rows a gate/up work-group (slower up to four rows, faster only with six) and the entries' test as a break of the loop (431.0 → 645.8 us) were none of them faster.
- Writing the GDN step's state back through a pointer of its own took the registers from 126 to 64 but made no difference by itself, as a kernel on its own or in decode. The form that holds k (above) uses the registers it freed.
- The GDN step's closing norm as more groups of the recurrence's launch was faster as a kernel on its own, a three-row step 61.8 → 56.4 us, but made no difference in decode, 42.61 tok/s and 42.60 tok/s. A form in which groups spin until an earlier phase is done does not carry its gain as a kernel into decode. Others of that form, the router's GEMV and the plan in one launch among them, were not built.
- In the hyper-connection read's up, four forms that issue the loads of x, of the partials or of lo together ahead made no difference as a kernel on its own (a three-row read 97.2 us and 97.5 to 98.3 us).
- Laying the attention's query out lane by lane made the kernels' ISA 5 to 10% shorter, but decode went 42.11 → 41.60 tok/s (-1.2%).
- Issuing the attention kernel's q and merge reads together was lower in decode in four rounds of four (by 0.02 to 0.49 tok/s). Dispatching the inject block first in the hyper-connection read made no difference.
- The candidates that lower the precision (a two-stage output head, hyper-connection weights below 8 bits, the router in Q8_0 and others, seven in all) were not tried: the check that a kernel matches the CPU reference does not apply to them.

What was checked: the free and contrib-llvm builds, CTest (in both, all but the two tests that have no pack pass), and that `tools/lint/run.sh` gives no new findings.

## Ports from Strata-rdna3

Three changes from [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) (a HIP fork for the RX 7900 XTX) that make the 890M's prefill faster (2026-11-18).
Their bodies are in gfx1150's device code only, and the host takes them only where the device reports gfx1150: other GPUs keep their paths.

| Change | What it does | Default | Prefill (3,461 to 30,153 tokens) |
| --- | --- | --- | --- |
| `STRATA_PA_FAST` | QSA's prompt attention holds q and p as one FP16 image each instead of two (hi and lo): half the WMMA of q.k and p.v | on for gfx1150 (`=0` off) | 2.4 to 3.2% faster |
| `STRATA_HC_UPMIX` | the hyper-connection read's up projection and mix in one kernel, without writing the matrix between them (671 MB at 16K tokens) | on for gfx1150 (`=0` off) | 1.7 to 3.2% faster |
| `STRATA_SELECT_WMMA` | QSA's block-selection scores on WMMA (BF16 in three parts, three products; `=3` six) | off (`=1` on) | within the noise |

On the 890M (IQ2_XS, greedy, a summary of the start of docs/DETAILS.ja.md, three interleaved rounds), PA_FAST and HC_UPMIX together make the prefill 3.9 to 5.0% faster in every round.

| Tokens | both off (ms) | both on (ms) |
| --- | --- | --- |
| 3,461 | 10,670 / 10,663 / 10,667 | 10,226 / 10,209 / 10,254 |
| 8,145 | 25,310 / 25,338 / 25,345 | 24,138 / 24,150 / 24,155 |
| 16,050 | 50,659 / 50,727 / 50,746 | 48,371 / 48,338 / 48,488 |
| 30,153 | 96,491 / 96,517 / 96,786 | 91,932 / 91,884 / 91,982 |

- HC_UPMIX does not change the answers.
- PA_FAST rounds to FP16, so at some lengths the answer's wording changes (its content stays the same). The decode after the prompt moves with it too, as the MTP drafts hit differently: summarising 8 documents (256 tokens), 7 of them ran −2.2 to +10.7%, +1.7% as a geometric mean.
- SELECT_WMMA makes the score kernel alone 1.39 times as fast at 8K, but block selection is under 1% of the prefill, and the whole did not change.
- Tests: `qsa_prompt_attn_parity_pa_fast`, `qsa_prompt_attn_parity_split`, `qsa_select_wmma_parity` (`_p3`), `gr_upmix_parity`.

Not ported:

- mlock of the runtime's host blocks: this machine's SYCL has none of the `/dev/zero` shared maps rdna3 looks for.
- 16-byte loads and stores in the hc write: about 0.4% expected.
- The experts' prefill unpacked to FP16: the 890M model's quantisation types need codebooks of their own, and the 780M showed no difference.
- The finer decode kernel switches: the 890M's decode is bound by bandwidth, and little was expected.

## Integration of upstream XeStrata through xe0.2.23-1

The original XeStrata's main (MistVVK/XeStrata) was merged from the commit after aadd4f9fe, the last merge, up to
e6dc3f07f of 2026-12-04 (xe0.2.23-1), on 2026-12-07.
Upstream's own commits number 1,142.
Upstream carries Strata up to 0.2.23, and this fork had brought in up to 0.2.25 itself.
99 files conflicted.

The main things that came in:

- prefill: a tune cache that keeps timed choices on disk (`XESTRATA_TUNE_CACHE=0` turns it off), asynchronous saving
  of the conversation checkpoints, a long prefill giving way to short requests, the fused DeltaNet preparation, the
  prefill's VRAM budget, a new body for the experts' int8 products on RDNA's WMMA (double-buffered local memory), and
  a staggered K start in the dense products.
- decode: speculative trees (`XESTRATA_OMEGA`), drafts combined with copies, the MTP drafter's steps chained on the
  device, coupled draft sampling by default, and the rotated 6-bit KV cache (i6r) as the default.
- models and features: the Looped adapter for Qwen3.8-Flash-Next (`--loop-ckpt`), PQ2_0, more models in PlainModel
  (ERNIE 5.5, GigaChat 4 and others), Qwen3.8-27B, the P-H3-Image and Nemotron-Labs-Image image models, a tool that
  turns a picture into SVG, a control vector that removes the refusal direction (on in setup by default), and the GPU
  fail-safe (a hang marker and `--clear-hang`).
- the build: each GPU target's device code is in shared libraries of its own (`libxestrata_dev_*.so`); the experts'
  int8 products are split over 15 translation units.
- Upstream removed `src/inkling2`; Inkling-2-Mini runs on the plain engine.

Where the fork kept its own shape (an integrated GPU on the HIP backend is decided from what the device reports):

- speculative trees: not used by default on an integrated GPU on the HIP backend (`XESTRATA_OMEGA=2` turns them on).
  On the 890M's 6 chats the decode ran 34.2 tok/s with the trees and 41.8 without. A tree's branch rows widen the
  window and cost a row each; the fork's cost rule kept rows that do not pay out of the window.
- the HC up product's integer arm (`XESTRATA_GR_UP_DP4A`): only with `=1` on an integrated GPU on the HIP backend.
  Upstream picks the arm by timing while the engine runs, and the 890M's 6 chats changed from start to start; the
  speed was within the run-to-run spread.
- the BF16 GEMV: at one row, the work-group form on an integrated GPU on the HIP backend (`XESTRATA_MMVF_T1` picks
  another). With the vec2 form upstream picks by timing, a token's row had other bits in a window of one row than in
  one of several, so the 890M's answers followed the windows' sizes and changed from start to start. Among the
  multi-row forms, the MMA form runs only with `XESTRATA_MMVF_MMA=1` and the 2-rows form only with `XESTRATA_MMVF_R2=1`
  (both change bits against the single-row call).
- KV: the engine's default on an integrated GPU on the HIP backend stays FP16; on an integrated AMD GPU setup passes
  int8 above an 8K context. Upstream's default is i6r. The fork's prompt attention (`PA_FAST`) reads FP16, int8 and
  q4_0 only; with i6r the 3,378-token prefill ran 324.3 tok/s, with int8 327.7, the decode at the same speed.
- the QSA decode attention: the gate and q8_1 as the merge launch's tail, whole chunks, no per-cell scores, and AMD's
  shuffles stay. The MTP draft layer's attention takes the fork's `qsa_decode_attn_gate_q8_batch` by default, and
  upstream's `qsa_dense_attn_batch` with `XESTRATA_QSA_MERGE_FUSE=0` or rotated K/V (`XESTRATA_KV_ROT`, i4r).
- the draft penalties (`XESTRATA_DRAFT_PENALTY`): unset, the device is asked, and they are on for an integrated GPU on
  the HIP backend. Upstream made coupled draft sampling the default on every GPU.
- the router's top-10: upstream's CED-MoE is in, with AMD's shuffles kept.
- the prefill's dense projections: upstream's new body and its choice of tiles. With the fork's 128-row tile on
  upstream's body, a 2,048-row product ran twice as long (272 bytes of stack). The FP16 down rows (`PF_DM16`) and one
  call of the body on gfx1150 stay. Upstream's E1 Fast Path 1 runs on an integrated GPU on the HIP backend only with
  `XESTRATA_GPU_ROUTER_GROUP=1`.
- the DeltaNet recurrence of the state-only (KVA) layers: token by token on an integrated GPU on the HIP backend.
  Upstream's timed chunked scan took its generic form on the 890M and left the state 3.7e-4 from the reference (token
  by token 3.6e-6, the test's bound 1e-4). `XESTRATA_GDN_CHUNKED=1` takes the scan.
- the route tail skip: off when unset; `XESTRATA_ROUTE_TAIL_SKIP=auto` takes upstream's weight-capped rule (rank 8,
  a 0.15 weight cap, the 4 layers at each end not skipped). Upstream made unset mean `auto`.
- the GPU fail-safe: on an integrated GPU on the HIP backend a stall the serve watchdog stops and a wait past
  `XESTRATA_GPU_WAIT_LIMIT_S` leave no hang marker, and serve starts the engine again. A lost device stops as
  upstream's does, with a marker (no start until a reboot or `--clear-hang`).
- the experts' RAM tier: upstream makes none on an integrated GPU; the fork refuses it only beside the GPU's cache.
- setup: on an integrated AMD GPU it does not add the Looped adapter to Qwen3.8-Flash-Next by default (`--loop on`
  adds it). Its two passes run the looped layers twice for each token and grow the KV cache by about half; it has not
  been measured on the 890M.
- DFlash2: the fork's kernels for products whose matrices are all Q4_0 and of up to 16 columns, upstream's fused launch
  for the others.

On the 890M against the build before the merge (0a732cb2c; IQ2_XS, `--spec 4`, KV int8; before, then after):

- decode: the 6 chats greedy, 42.46 against 41.08 tok/s on the mean of three rounds. All 6 answers are worded
  differently from before the merge, and the same in the three rounds after it. With `--deterministic`, whose fixed
  table sets the windows' sizes, windows of the same size took the same time (73.0 against 72.4 ms at a mean of 4.44
  rows); the difference is the drafts a window accepts on the changed text.
- prefill: 344.5, 330.5 against 324.5, 325.0 tok/s at 3,378 tokens, and 335.5, 334.9 against 321.9, 321.6 tok/s at
  14,456 tokens. Most of the difference is the IQ2_XS experts' int8 product: on upstream's new body the fork's grid
  table in local memory is gone (`iq_mmq_parity --bench`, 8 rows: 542 against 753 us).
- the answers after a long prompt: the 64 tokens after the 3,378- and 14,456-token prompts are the same as before.

After the merge the experts' int8 product (RDNA's WMMA) was reworked: the forms the fork had were put onto upstream's
new body.

- The grid table is in local memory. The weights' loads and their decode are apart, and the next step's loads are
  issued before the products (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, Q2_0).
- The products are computed one row tile at a time.
- In gfx1150's device code a tile of 64 rows or more takes the body for fewer rows, not upstream's double-buffered
  one. With upstream's body the products of 64 rows an expert and more took 10-22% longer on the 890M. The other
  architectures keep upstream's body.
- In gfx1150's device code the choice, made while the kernel runs, of reading IQ2_S's signs from a table
  (`XESTRATA_IQ2S_SLM_OPT`) is gone and the signs are computed. With the choice made at run time the table's loads
  stayed in every decode.

On the 890M the 3,378-token prefill ran 343.1 tok/s before the merge, 327.5 right after it and 336.4 after the rework.
The experts' gate/up product took 2,403, 2,903 and 2,521 ms in that order (`XESTRATA_PREFILL_TIMING=1`).
The products at 8, 32 and 64 rows an expert, before the merge against after the rework: IQ2_XXS 478 against 515, 784
against 834 and 1,212 against 1,277 us; IQ2_S 580 against 629, 940 against 991 and 1,371 against 1,408 us; IQ1_M 575
against 574, 913 against 947 and 1,366 against 1,393 us (`iq_mmq_parity --bench`, down in Q2_0).
IQ2_XS: 543 against 575, 848 against 983 and 1,421 against 1,459 us; right after the merge it was 756, 1,047 and
1,802 us.
After the rework the answers after a long prompt differ from those before the merge. The difference is one of
rounding: the errors of `iq_mmq_parity --selftest` are of the same size as right after the merge.

Checked: the free and contrib-llvm builds, CTest (14 of 274 skipped, the others pass), the serve Python tests (1,957,
28 skipped), the tools tests (799, 30 skipped), and no lint findings the merge added. CTest skipped one test for
Windows only, one because an integrated GPU has no experts' RAM tier, one that needs a second GPU, and 11 that need
a model, a pack, torch or test material this machine lacks.

## Integration of upstream XeStrata through its main of 2026-11-25

Upstream XeStrata's main (MistVVK/XeStrata) was merged from the commit after xe0.2.8-1 up to aadd4f9fe of 2026-11-25 (25 commits past xe0.2.20-1) on 2026-11-27.
Of its 5,327 commits, 1,411 are upstream's own and not Strata's.
Upstream has integrated Strata up to 0.2.20, and this fork has ported it up to 0.2.22 itself. Where both sides carry the same change, the fork's form stays and the fixes upstream made on top of it were carried over.
189 files conflicted, in 1,111 places.

What came in:

- Names: the programs are `xestrata-engine`, `xestrata-image` and `xestrata-device` (serve's `--engine strata` still works). The environment variables are `XESTRATA_<name>`, and the engine reads `XESTRATA_<name>`, then `STRATA_<name>`. The log prefix is `xestrata`. The switches this fork added keep their names.
- The engine's structure: `MoeWindow`, the one MoE of the verify windows; `flash_attn`, which picks the prompt attention's form; the readings Qwen3.8 and the dense models share (QSA, GDN, PLE, the BF16 products, the embeddings); `strata::env_get` for the environment; the report of the matrix instructions' forms (`has_form`).
- Decode: checkpoints inside a reply (`--reply-checkpoint-every`, every 512 tokens by default); detecting a lost GPU (the verify and MTP waits read an event and give up after 20 seconds); windows of up to 16 rows (`--wide-window`; the MTP's windows stay at 8 rows); `--draft auto`, which times MTP, DFlash2 and no drafter at start and keeps one (it needs a DFlash2 pack); giving back the model file's page cache when an integrated GPU holds every expert (`XESTRATA_UMA_DROP_PAGES=0` keeps it).
- Prefill and the kernels: choosing between XeStrata's own kernels and the library for each shape of dense product; the RDNA WMMA tile shapes; the experts' int8 product body without its loop over the K chunks (fewer registers spilled); the FP16 form of the experts' products (`XESTRATA_IQ_MMQ_F16`); W8A8 for a MoE model's dense projections (`XESTRATA_LLM_W8A8=1`, opt-in); upstream's GDN chunk scan (opt-in); aotriton 0.15b's attention and comfy-kitchen's int8 products as modules (opened on AMD GPUs only).
- Other models: Inkling-2-Mini inside the engine (`src/inkling2`); for images Qwen-Image-2.1, MOSS-Image's editing, Anima, the ControlNet preprocessors, LoRA training, RealESRGAN and SeedVR2 upscaling, SAM 3, BiRefNet, Florence-2, and video (through ffmpeg).
- serve and the web page: the settings decided at each start (`auto`, `serve/autotune.py`); the shared arena for unloading the text engine beside an image model on the same GPU; `script_guard`, which keeps other languages' characters out of an answer; saved conversations; the monitor's tabs by GPU role. The web page is upstream's, with the chat list, editing and math on by default.
- setup: `--drafting auto|mtp|dflash2|off`; the check of AMD's ROCm by library name; the questions for image and translation models; the settings register (`data/settings-register.json`, written by `tools/settings_register.py`).
- intel/llvm: `tools/intel_llvm_build.py` names v7.2.1 and applies 31 patches. New are HIP's virtual memory, the AMDGPU fix that does away with the hostcall buffer, and reporting a module load that ran out of memory. This fork's `hip-reqd-work-group-size` moved to number 33. The engine asks the GPU for virtual memory at run time, so it also builds and runs as before with an intel/llvm built at v7.2.0.

What keeps the fork's form (an integrated GPU on the HIP backend is told from what the device reports):

- Speculative decoding: the cost rule (`SPEC_COST`) is on at every depth on a HIP integrated GPU; upstream's `auto` (from 6K) is not taken. DFlash2 stays opt-in, and on a HIP integrated GPU it uses the fork's attention (`XESTRATA_DF2_ATTN=4`), the fused Q4_0 products and `--draft-conf 0.6`. setup's default there is `--drafting mtp`.
- The verify window: the side branches on an integrated GPU, the top-10 in the plan's launch, the staged GDN and its deferred commit, `STRATA_VERIFY_ECAP`, `STRATA_EXPERT_KEEP` and `STRATA_EXPERT_SER`. They now sit on `MoeWindow`.
- The decode kernels: the attention's per-cell form and the GEMV row layout are not timed on a HIP integrated GPU (`STRATA_QSA_PERCELL=1` and `STRATA_MMVQ_TUNE` try them). `STRATA_QSA_CU_SLOTS` stays opt-in. `GPU_MAX_HW_QUEUES=2` is not set for an integrated GPU. The Gumbel sampling arms are used there only with `XESTRATA_SPEC_GUMBEL=auto`.
- Prefill: `DEQUANT_SIDE` (upstream removed it); the prompt attention's `PA_FAST` (the fork's `qsa_prompt_attn.cpp`); the GDN's WMMA recurrence (`GDN_CHUNKED`; upstream's scan of the same name runs only with `=1`, and only where the WMMA path does not); `STRATA_GDN_TC` (opt-in); `PF_DM16`; `HC_UPMIX`; KVA's identity-only form; the start-up trial of rocBLAS against XeStrata's own kernels; chunks of 2048 and layer-major off.
- The CPU: on a CPU without WAITPKG the pool still spins, and MWAITX is taken with `POOL_UMWAIT=1`. The IQ gather is decided from CPUID.
- serve and setup: the engine's nice stays 0 (`XESTRATA_ENGINE_NICE=auto` gives upstream's +5); `--vram-elastic` stays opt-in on an integrated GPU; the tool-call parser keeps Strata 0.2.22's form; the integrated GPU's configuration (`uma_host_cache`, `kfd_integrated`, `--mmap-experts`, `STRATA_CACHE_HOST=1`) and first offer (IQ3_XXS or Q2_0); the Unsloth catalog.
- The README and this fork's documents, `container/` (Fedora 44 with Fedora's ROCm; `XESTRATA_ROCM=10.1` for AMD's), CI.

The Inkling-2-Mini engine this fork carried itself (the program of its own in `src/inkling2mini/`) was removed after this integration (2026-11-27).
Gone are the engine's sources and tests, its branches in serve and setup (`--family inkling-2-mini`), and the Zstandard decoder kept for reading `.strata` files (`third_party/main/zstd-dec/`); the only Inkling-2-Mini path left is upstream's (`src/inkling2`, setup's `inkling` and `inkling-qsa`).
This fork's goal is Qwen3.8-Flash-Next, and carrying only the files upstream has leaves fewer conflicts for the next integration.

Defaults that changed:

- In the CPU pool a down task waits only for its own expert's gate and up tasks (`XESTRATA_POOL_DEP=0` gives the two phases). The bits of the answers are the same.
- On a CPU with AVX-512, IQ4_XS's gate and up are read as 512-bit rows (`XESTRATA_IQ512_IQ4XS=0` turns it off).
- The picture reader setup installs is the engine's `xestrata-vision`. This fork's mtmd reader (`tools/vision`) builds from source.

What was fixed for the 890M:

- The int8 products of the experts and the dense projections (`iq_mmq.cpp`): upstream added a path that splits K in two for a product of few rows and gives each part a work-group. With its test and its way out inside the RDNA body, the accumulators were kept on the stack instead of in registers, and the 128-row tile of the dense projections ran at about half speed on the 890M (`iq_mmq_parity --dense`, IQ3_S 10240 x 2560, 2,048 rows: 14.8 ms became 27.3 ms; prefill of 3,426 tokens: 340 tok/s became 275 tok/s). The split is only for products of up to 64 rows, so a larger tile's body is compiled without it, the smaller tiles unroll the loops over the accumulators by name, and where the values go is asked once. On gfx1150 the body is inlined once (with upstream's two copies the IQ3_XXS products of 64 rows and more were 12% slower). After the fix the dense product takes 12.9 ms against 13.2 ms (IQ4_XS, 2,048 rows), and the experts' products are within 1% of what they were before the merge.
- The MTP draft's wait: upstream records an event after every launch to learn of a lost GPU. On a HIP integrated GPU it is recorded only once a wait has lasted 200 ms. A step takes a few milliseconds, so a wait that long is a stall already, and a queue that is gone refuses the late record too.
- A bug in upstream's DFlash2 attention kernel (the 256-work-item form): with fewer keys in the context than chunks, a chunk without keys wrote only part of its sentinels, and whatever was in the rest joined the sum (three short-context cases of `dflash2_attention_parity` gave inf). Each sub-group now writes all of its sentinels.

Checked: the free and contrib-llvm builds; CTest (all 259 tests pass in both modes); serve's Python tests (1,904, 28 skipped); the tools tests (736, 29 skipped); `reuse lint` and `tools/license_class.py`; and that the Python, Markdown and CSS lints report nothing the merge added.

Against the fork before the merge (5e04b832c) on the 890M (IQ2_XS, `--spec 4`; before, then after):

- Decode: the greedy answers of the 6 chats were the same in all 4 rounds. The speed was 42.72 against 42.65 tok/s, the mean of 3 rounds.
- Prefill: 340.5 against 340.4 tok/s at 3,426 tokens, and 335.0 against 335.3 tok/s at 14,210 tokens.
- The answer after a long prompt: after a 14,210-token prompt the summary's wording changed from its 27th character. Each wording comes out the same every time. The first three layers are identical to the bit; at the first attention layer a few of 511 rows differ by about 1e-4, and the routing changes in the layers after it.
- Close to the everyday configuration (IQ3_XXS, `--spec 6`, a 262,144-token context): the answers of the 6 chats were the same in all 3 rounds, and decode was 33.74 against 33.95 tok/s, the mean of 3 rounds. The prefill of 3,426 tokens moved between 274 and 309 tok/s from run to run in both.

## Integration of upstream XeStrata through xe0.2.8-1

Upstream XeStrata's main (MistVVK/XeStrata) was merged from the commit after xe0.2.2-1 up to 721afe51f of 2026-10-30 (xe0.2.8-1) on 2026-11-02.
Of its 1,645 commits, 491 are upstream's own rather than Strata's, and 108 of those carry Strata 0.2.6 to 0.2.8 changes into SYCL. This fork had already carried Strata through 0.2.9 itself, so where both sides hold the same change the fork's form stays.

What came in:

- The image engine: HunyuanImage 3.0, MOSS-Image, MageTrail with the Flux2 VAE, LoRA (LoKr, DoRA, LoHa, OFT/BOFT and GLoRA included), img2img and masks, partial images, the int8 attention on RDNA3. Setup's `--images` takes several models. On the 890M, Mage-Flow-Turbo (bf16; its DiT read into 8 bits) made one 1024 x 1024 image in 4 steps in 29.9 s (the text encoding 4.1 s, the sampling 23.8 s; AOTriton's attention module is not there, so the engine's own kernel runs). The other image models were not run.
- serve: the run of fixes that fill the gaps of the OpenAI and Anthropic APIs (`/v1/responses` tool_choice and allowed_tools, Chat's `n` and the old `functions`, Anthropic's structured output, PDF and text files in requests, one shape of error), strict tools and schemas constrained by a grammar (XGrammar; `STRATA_GRAMMAR=0` turns it off), Project Maya's loop guard (`loop_guard`, on by default), the model's thinking levels announced by `/health`, the clean-up on SIGHUP.
- The web page: the Images tab's extensions, the browser's language as the default, the XeStrata-only strings in nine languages, a min_p field.
- The engine: the TQP5 to TQP7 types (Gyro-Coder), Q5_1 in the experts' int8 products, the draft head at 2 bits (used here only with `STRATA_MTP_SKETCH=0`, since the one-bit sketch plays the same part), `STRATA_PARK_VRAM_MIB`, `STRATA_ROUTE_DUMP` / `STRATA_ROUTE_REPLAY`, `STRATA_DOWN_WS` (for Pascal; never combined with the APU rows), the wait before READY until the kernel's page moves settle, `STRATA_SETTLE_S`, Qwen3.5-9B (a dense model) and its encoder.
- setup and tools: Gyro-L and Gyro-Coder, Qwen3.5-9B, the warm-up's progress, the guidance for GPUs under 8 GB of VRAM, the long-text set of the quantization yardstick, `tools/task_check.py`.
- Shared parts both engines call: the option parsing (`parse_shared_option`), the DONE line, the expert tier's swap rules, the PCIe split's setup. generate.cpp calls them and keeps this fork's own decisions (below).

What keeps the fork's form, where both sides held the same Strata change in other words, and the 890M defaults:

- KVA (`STRATA_KVA`): this fork's identity-mode-only form; upstream's capture and oracle modes are not in.
- The speculative decoding's cost rule (`STRATA_SPEC_COST`, the default on the HIP integrated GPU) and the lookup windows' own table (`STRATA_SPEC_SOURCE_COST`), `STRATA_SPEC_ADAPT_WARM`, the start-up profile fill's threads (`STRATA_FILL_THREADS`), the PLE table's RAM policy default, the conversation cache's background copies as the integrated GPU's default, the `STRATA_DEQUANT_SIDE` default, the GDN recurrence on WMMA (`STRATA_GDN_CHUNKED`), the APU's down rows, the sub-group xor exchanges, `STRATA_VERIFY_ECAP` and `STRATA_ROUTE_STATS`, the fork's `STRATA_RAM_ADAPT`.
- The decode attention kernel (qsa_decode_attn.cpp): upstream's kernel of 2026-10-27 came in, but its slots sized by the compute units, each folding several chunks of a KV head's cells with an online softmax (the merge reads fewer partials), sum in another order and change the greedy answers (two of the bench's six chats). The 890M's decode was the same speed with them (31.6-32.0 against 31.5-31.9 tok/s over three interleaved rounds), so they are the opt-in `STRATA_QSA_CU_SLOTS=1`, and by default every chunk keeps its own slot as before. The score loop's cells a step timed per GPU (`STRATA_QSA_NC`) and the sums of four query heads are in. The rest of the merge leaves the answers unchanged.
- The README and this fork's documents, `container/`, the CI and the update check's destination.

Checked: the free build, CTest (passes but for the two tests that need a pack), the serve Python tests (1,016, 28 skipped), the tools tests (388, 8 skipped), `reuse lint` and `tools/license_class.py`, and that the Python and JavaScript lints report nothing the merge added.
The image models other than Mage-Flow-Turbo, the contrib-llvm build, the Windows cross build and other GPUs are unverified.

## The DFlash2 drafter's port

Upstream Strata 0.2.10's default drafter, DFlash2 (incoai/Qwen3.8-Flash-Next-DFlash2, Apache-2.0), was ported to this fork from upstream's own SYCL port (DF2-SYCL in its `sycl/`, written for Intel Arc) on 2026-11-04. It is an option, `--draft dflash2 --draft-model PACK`; the MTP stays the default. How to use it: "The DFlash2 drafter" in docs/DETAILS.md.

- Ported: the drafter's kernels (the Q4_0 GEMM, the 2-tap dynamic convolution, the windowed attention, the top-16, the selector's walk; `src/kernels/xe/dflash2.cpp`), the drafter itself (the pack's loading, the K/V ring, the ring log and its rebuild, one round graph per 1 to 8 rows; `src/core/dflash2.cpp`), the taps of the verify window and the prompt path (the completed outputs of layers 5, 15, 25, 35 and 45, the mean of the 4 hc streams), the CLI and serve paths of generate, the window rule (the window ends where the product of the selector's probabilities falls below `--draft-conf`), `tools/dflash2_pack.py` with its test, and the ring log's test (`dflash2_ring_test`: it runs only with the pack and checks that the rebuilt K/V rows are bitwise the original update's; it passes on the 890M).
- This fork's differences: the GEMM's default variant is chosen from the sub-group sizes the device reports (upstream's SIMD16 pair kernels where 16 is among them, Intel; the 32-lane kernels on the AMD and NVIDIA device compiles, which have no 16). In AMD's device compile the kernels state their work-group size (the register budget). The drafter's stream, graphs and memory go through `strata/core/gpu.hpp`.
- Not taken: `--draft auto` and the fallback to the MTP, DFlash2 in batch slots and on a layer split, the Q4_0 selector codebooks (upstream's SYCL build reads bf16 only too), the wiring of the lookup-first rule (`STRATA_DF2_LOOKUP_SKIP`, default 0), the taps of the layer-major prefill, and the serve, setup and app integration (fetching and converting the pack, the Drafting choice). The pack is made by hand.

Measured (the 890M, the abliterated IQ2_XS, the bench's 6 chats, greedy, `--spec 6`, 24,576 slots, one run each):

| drafter | decode (tok/s) | drafts accepted / offered | the drafter's round |
|---|---|---|---|
| MTP (sketch, CUM 0.5; the default) | 31.0 | 1,313 / 2,045 | about 4 ms |
| DFlash2, confidence 0.35 | 29.2 | 1,333 / 2,362 | 7.9 ms |
| DFlash2, confidence 0.6 (the default) | 29.5 | 1,243 / 1,707 | 7.8 ms |
| DFlash2, confidence 0.8 | 27.9 | 1,141 / 1,357 | 7.7 ms |

Three interleaved rounds (24,576 slots, cooled between runs): the MTP 31.6 / 31.7 / 32.0 tok/s, DFlash2 (confidence 0.6) 29.6 / 29.6 / 29.8 tok/s, 6.7% slower by the medians. The drafter took 7.7 ms a round, 942 rounds for 2,191 tokens (2.3 tokens a round; the MTP 874 rounds, 2.5). The six chats' greedy answers were the MTP's in all three rounds. By chat, DFlash2 was 2 to 5% faster on the three code and English chats (quicksort 37.2 against 36.5, the transformer 33.2 against 32.4, bash 42.6 against 40.5), 13 to 16% slower on the two Japanese prose chats (the seasons 21.5 against 25.6, photosynthesis 25.0 against 28.8) and 3% slower on TCP/UDP (32.9 against 34.0).

The tokens accepted a round are about the MTP's (about 2.5), but the drafter itself takes 7.8 ms a round (mostly the time the 890M's bandwidth needs to read the 5 layers' 0.5 GB of Q4_0 weights), longer than the MTP's about 4 ms, so decode is 6 to 7% slower. Where upstream measured DFlash2 4 to 12% faster than the MTP on AMD HIP, the cards (Strix Halo, the R9700) have 2.5 to 6 times the bandwidth. Issue #23's estimate (2026-10-24: the drafter's weight reads exceed the MTP's 4 ms, +2 to 3% at best) held. The drafter changes only the drafts; the verify decides the answers.

The attention kernel upstream took from Strata-rdna3 (d31256b79) is here as well, opt-in (`STRATA_DF2_ATTN=3`). It stages Q, K and the transposed V as FP16 in local memory and computes S = Q K^T and O += P V on RDNA's matrix instructions (WMMA). Against a float64 reference it differs by 0.2 to 0.4% of the output's RMS (`dflash2_attention_parity`). Three interleaved rounds on the 890M (six chats, greedy, 400 tokens): the drafter went from 7.89 / 7.72 / 7.72 ms to 7.61 / 7.57 / 7.56 ms a round, and decode was 36.23 / 36.96 / 36.92 against 36.75 / 37.01 / 37.01 tok/s. The MTP in the same rounds: 40.81 / 42.27 / 42.02 tok/s. The answers were the MTP's in all three rounds. Most of the drafter's time is reading its weights, so a faster attention does not close the gap to the MTP. The default stays the FP32 kernel.

## Integration through Strata 0.1.97

Upstream's Strata up to 0.2.45 (engine version 0.1.97, 2026-12-29, 233fe3b3d) were read: 391 commits, merges left
out. 227 of them change only files of models this fork does not carry, the desktop app, Metal or sm_120, and were not
opened. Another 73 were left out by their subject and the files they change (CUDA alone, or a model not carried). The
list, change by change, is `.upstream-0197.md` (the repository root, outside git).

Taken into the engine:

- The client's system prompt is reused by new chats (0bcab671d). Qwen4's template writes a system turn of its own (the
  reasoning effort and the tools) and the client's system prompt as a second one. The checkpoint new chats resume from
  stood at the end of the first, so every new chat read the client's system prompt again. It now stands at the end of the
  last leading system turn. A model with one system turn (Qwen3.8-Flash-Next, for example) keeps its place.
- The rows of QSA's block scores (513c633fe) stood as far apart as the whole context's limit needs. They now stand as far
  apart as the current length needs, and the same blocks are selected. Prefill of Qwen4 on the 890M, the mean of three
  rounds, went from 874.9 to 879.6 tok/s at 3,389 tokens and from 864.1 to 865.8 at 14,468, about as much as the runs
  vary. `XESTRATA_SELECT_STRIDE=0` restores the old form.
- The experts' load is checked (cf97fd02a, rocm-systems#16406). Upstream reports that on Linux with ROCm, a copy that
  runs while the driver has the queues stopped can end short without an error. KFD's `evicted_ms` is compared before
  and after the load; when it grew, every slot is read back and compared with the source file. A slot that differs is
  copied again, twice at most, and the start fails if it still differs. `XESTRATA_HIP_PREEMPT_VERIFY=0` turns this off;
  `force` compares at every start.

The second chat with the same system prompt, Qwen4-35B-A3B (abliterated GSQ-RCO IQ3_XXS) on the 890M, up to a reply of
48 tokens (2026-12-30):

| | xe0.2.44-1 | xe0.2.45-1 |
| --- | ---: | ---: |
| With tools, 11,564 tokens | 7.6 s (6,282 reused) | 1.2 s (11,542 reused) |
| Without tools, 5,292 tokens | 7.4 s (none reused) | 1.3 s (5,273 reused) |

The check found no slot that differed in 6 starts, one of them with the GPU stopped for 62 ms during the load.
Reading 10,240 slots back takes 3.1 to 3.2 s.

Taken into serve and setup:

- A tool call written right after text, with no line break, is written again once when it cannot be read (40caa7f12,
  72c380c14). Its XML used to go out as the answer.
- A call with a parameter in the name, such as `<function=exec_command=cmd>`, is read (e7e5c9a9a).
- After the web page's limit of tool rounds, Qwen4's conversation is not read again (9d176d9d7). In a conversation of
  4.2K tokens, the last answer read 72 tokens instead of 3,897.
- A video in the newest question is an error (e7e5c9a9a); one in an earlier message becomes a note.
- A picture's embedding file that is gone from /tmp is made again (48344a5b4).
- A `.part` larger than the file no longer stops setup's download (3c4a326dd).

Taken into the web page (f9397ab28, 8adbe5398):

- Code blocks inside list items keep their line breaks and indentation. Nested lists, `~~~` fences, fences of four or more
  backticks and numbered lists with blank lines between the items are read too.
- Opening a chat no longer saves it. With the same chat in two tabs, what one tab wrote could be lost. Sending from a tab
  that shows an old copy still overwrites the newer one.
- An answer cut at the length limit, and a reply with no answer, say so, and the next waiting question is not sent.
- Attached Shift_JIS, EUC-JP and UTF-16 files are read (upstream refuses everything but UTF-8).

Measured and not taken:

- A shorter range for the draft layer (`--mtp-window`): with three questions each at 37K and 60K tokens of context, decode
  averaged 64.5 tok/s at 32,768, 64.2 at 8,192 and 65.1 at 4,096. The default stays 32,768.

The main ideas left out without a measurement (the list has the reasons):

- Resetting the lookup drafts' acceptance per chat (d12889f91, f9d15a26f), and how sampled replies choose their drafts: the
  gain cannot be estimated, and the effect on the distribution of the answers would have to be checked.
- One kernel for the FP16 down rows and the hyper-connection write (366b12b29): the expected gain is under 1% of prefill (an
  estimate).

## Integration through Strata 0.1.96

Upstream's Strata up to 0.2.44 (engine version 0.1.96, 2026-12-25, 464a7bde8) were read: 40 commits, merges left out.
All of them are for NemoChonk and Hy4.1-Flash, which this fork does not carry. The engine code shared with other
models and the Qwen4-35B-A3B engine did not change. The list, change by change, is `.upstream-0196.md` (the repository
root, outside git).

Nothing was ported. The engine and serve of xe0.2.44-1 behave as those of xe0.2.42-1.

The ideas that could have helped Qwen4 on the 890M were checked against the fork's code and earlier measurements, and
left out:

- The IQ2 and IQ3 tables in local memory for the experts' down product (upstream's 176a528cf and 9f4a45e89): the same
  idea, together with a read-ahead, had been measured with Qwen4 on the 890M. Decode went from 62.71 to 62.51 tok/s,
  so it was not faster (2026-12-21).
- Reading an expert's weights once for a verify window of 5 rows or more (9f4a45e89): about a fifth of the windows are
  that wide, and in a window of 5 rows it helps only where all 5 pick the same expert. The expected gain is under 0.5%
  of decode (an estimate).
- Refusing only the request, instead of ending the engine, when the K/V cannot grow (0cf920432): a configuration with
  `--kv-resident` does not grow the K/V, so this cannot happen there. Without it, a failed growth still ends the
  engine, and the server starts it again on the next request.

## Integration through Strata 0.1.94

Upstream's Strata up to 0.2.42 (engine version 0.1.94, 2026-12-24, 200264325) and the original XeStrata's xe0.2.23-4
(2026-12-20) were read. Strata has 263 commits here (merges left out), and half of them change only engines this fork
does not carry (Muse-Glimmer 1.5, NemoChonk, DeepSeek-V4.1). The list, change by change, is `.upstream-0194.md` (the
repository root, outside git).

<!-- upstream-name: off -->

These came from Strata:

- serve: where the thinking ended on a backtick or a quote and the answer followed at once, the `</think>` was taken for a
  quotation in the text and the answer came back empty. Qwen4 writes `</think>` as a token of its own, and that token now
  ends the thinking. The rules that judge by the text match upstream's as well.
- serve (this fork's own): for a model that ends its thinking with a token of its own, a `</think>` in the text of the
  thinking is no longer read as the end. Asked about the tag 16 times, Qwen4 on the 890M had thinkings cut at a quotation,
  with the rest of the thinking in the answer: 11 with xe0.2.37-1 and 7 with upstream's rules alone; now none. For models
  without such a token, quotations in Japanese brackets and in backticks with no space before them are told apart too.
- serve: a tool argument that holds XML elements such as `<parameter name="a">1</parameter>` in a row is no longer cut at the
  first of them.
- serve: NaN or Infinity written for an argument of a number type is passed on as the text. The headers of JSON and SSE
  answers carry `charset=utf-8`.
- engine: a verify window dropped by a stop stayed in the PLE history and the tail of the QSA index, so the next token's
  probabilities were off when the conversation went on (890M, Qwen4: a mean KL of 0.0059 against the conversation that was
  not stopped, and 0.00000 now). `tools/check_stopped_window.py` checks it.

The original XeStrata's xe0.2.23-4 was built as it is on the 890M under Linux and measured in turns with the fork on the same
model file.

| Item | fork (xe0.2.37-1) | original XeStrata (xe0.2.23-4) |
| --- | ---: | ---: |
| decode, greedy, with MTP | 64.6 tok/s | 53.5 tok/s |
| prefill, 3,389 tokens | 841 tok/s | 655 tok/s |
| prefill, 14,468 tokens | 801 tok/s | 649 tok/s |
| decode of the MIX2 file mix-s | — | 42.4 to 44.0 tok/s |

The fork is faster, so it was not merged as a whole. The MIX2 (`.mix`) models were left out too: they are slower on the 890M
than the present model. These parts were taken:

- the ideas for a long prompt's block scores, attention and top-k (the next section);
- the web app's "Answer now" button and its setting for the number of thinking tokens;
- the fix for `script_guard`'s `auto`, which did not work where an answer opens with a long heading;
- the Apache-2.0 change notices (the first lines of the sources, and `NOTICE`).

<!-- upstream-name: on -->

### Reading long prompts on the 890M (xe0.2.42-1)

Qwen4-35B-A3B read prompts more slowly the longer the conversation was, because QSA scores every block (4 tokens each) for
every query before it picks some. The scoring, the picking and the attention over the picked cells are faster now. The
scoring and the attention are chosen for Qwen4's shape alone, on an integrated GPU on HIP. The picking (top-k) serves
Qwen3.8-Flash-Next too, in contexts past 32K tokens; it picks the same blocks, so the answers stay as they were.

The table compares the installed xe0.2.37-1 with this release, on the same server. The first two rows are means of three
runs taken in turns, started with the GPU below 50 °C. The conversation's rows are one run each of one conversation read on
and on, each part started with the GPU below 60 °C.

| What is read | xe0.2.37-1 | xe0.2.42-1 | Difference |
| --- | ---: | ---: | ---: |
| a prompt of 3,389 tokens | 827 tok/s | 867 tok/s | +4.8% |
| a prompt of 14,468 tokens | 798 tok/s | 862 tok/s | +8.0% |
| tokens 4,555 to 30,049 of a conversation | 762 tok/s | 840 tok/s | +10% |
| tokens 30,050 to 79,646 | 717 tok/s | 823 tok/s | +15% |
| tokens 79,647 to 124,624 | 664 tok/s | 795 tok/s | +20% |
| tokens 124,625 to 175,900 | 620 tok/s | 771 tok/s | +24% |

Decode is as fast as before (64.3 and 64.2 tok/s greedy).

- Block scores: one FP16 product on the matrix cores instead of FP32 products on the shaders. The keys are converted to FP16
  once a chunk, and the queries are launched 512 at a time so that they stay in the L2. 2,048 queries over a context of 131K
  tokens take 9.5 ms instead of 35.6 (`XESTRATA_SELECT_F16=0` turns it off).
- Attention: the int8 products split the queries and the probabilities into one plane (8 bits) instead of three (24 bits). The
  K/V is int8 as well, so the error is of the same size. A 14,468-token prompt went from 807 to 863 tok/s
  (`XESTRATA_QSA_PLANES=3` brings the old form back).
- top-k: the candidates are gathered in order instead of being sorted afterwards. 2,048 queries over 131K tokens take 5.7 ms
  instead of 8.0. The picked blocks are the same.

The scores and the attention round differently, so a greedy answer can differ from the last release's. Over 628 positions of
two texts (up to 100K tokens) the mean KL against the old form was 0.017. At the same positions a rounding difference that the
last release already has (the residual held in FP32 or FP16) gives 0.018. The next token's likelihood (NLL) did not get worse.

## Integration through Strata 0.1.89

Upstream's Strata 0.2.37 (engine version 0.1.89, 2026-12-21, 7c98495a3) rebuilds the Qwen4-35B-A3B engine. There are 7
commits since 0.2.36.1 (merges left out), and nearly all of the change is in one of them (642d27b6a). The list, change
by change, is `.upstream-0189.md` (the repository root, outside git).

<!-- upstream-name: off -->

For speed, upstream's HIP build was made for gfx1150 and measured interleaved with the fork on the 890M under Linux
(Qwen4-35B-A3B, SC117's abliterated GSQ-RCO IQ3_XXS, greedy, two runs, tok/s). The table for the 890M on Windows was
passed in environment variables, and the last column adds the switches that are new in 0.2.37. The fork's column is a
build from the middle of this work.

| Item | Fork | Upstream (Linux defaults) | Upstream (Windows' 890M table) | Upstream (new switches too) |
| --- | ---: | ---: | ---: | ---: |
| decode with MTP | 63.8 / 64.8 | 36.6 / 37.2 | 35.5 / 35.3 | 33.0 / 35.6 |
| prefill, 3,389 tokens | 829.1 / 829.5 | — | 730.0 / 730.9 | 755.9 / 755.2 |
| prefill, 14,468 tokens | 789.2 / 790.6 | — | 735.0 / 736.8 | 757.0 / 757.8 |

The fork is faster, so no kernel was taken for speed. These changes were taken.

- The last layer does not compute prompt rows that nothing reads later. Only the MTP drafter reads the last layer's
  output, and it looks at about the last 32,768 tokens. A chunk that lies wholly before them leaves the last layer once
  its K/V and index keys are written. The answers are the same. Prefill went from 744 to 754 tok/s over 54,806 tokens,
  and from 669 to 681 tok/s over the 59,800 tokens read after them (`XESTRATA_PREFILL_TERMINAL_SKIP=0` turns it off).
- When a greedy request repeated itself and the loop guard applied a penalty, the engine stopped with
  `penalty_last_n 128 needs a history`. This is fixed.
- serve (Qwen4 only): when a client returns a tool call the model wrote, its arguments go back into the prompt in the
  order and spelling the model used (`XESTRATA_TOOL_ARGS_AS_WRITTEN=0` turns it off), so less of a conversation is read
  again.
- serve: the text added when the thinking budget runs out now has the form Qwen4's template renders in the next request.
  This, too, saves reading again.
- serve: a tool call whose value quotes an unclosed `<function=…>` was lost; it is now read as a call. The piece of a
  closing tag (`</`) left behind a call no longer reaches the answer.
- `tools/q4geo_synth.py`: the synthetic models' tensor types now follow the real Qwen4-35B-A3B files (BF16 for the
  hyper-connections and the PLE values, Q2_0 for the PLE key, F16 for the PLE convolution).

Scoring the QSA index from an INT8 copy was not taken: decode would gain about 3% at 131K tokens of context and 0.7% at
32K, and the scores become approximate, which changes the answers. Keeping the GDN state in BF16 was not taken either:
on the 890M it is worth less than 1% of decode.

<!-- upstream-name: on -->

### Short reads, prefill and decode on the 890M (xe0.2.37-1)

Apart from the integration, xe0.2.37-1 makes Qwen4-35B-A3B faster on the 890M. The engine's changes are chosen on an
integrated GPU on HIP, or on an integrated GPU that holds every expert. Qwen3.8-Flash-Next's paths are unchanged.

The table compares the release before (xe0.2.36.1-1) with this one, measured in turns, each with its own server and
started with the GPU below 50 °C. decode and prefill are means of three runs, the rest medians of two or more.

| Item | xe0.2.36.1-1 | xe0.2.37-1 |
| --- | ---: | ---: |
| decode, greedy, with MTP | 64.1 tok/s | 64.9 tok/s |
| decode, temperature 0.7, with MTP | 62.5 tok/s | 63.0 tok/s |
| prefill, 3,389 tokens | 776.6 tok/s | 838.7 tok/s |
| prefill, 14,468 tokens | 741.5 tok/s | 800.8 tok/s |
| reading 57 tokens | 504 ms | 339 ms |
| until the next reply starts (where the 160-token reply before it was read again) | 494 ms | 213 ms |

- Reading a reply again (serve): a model sometimes writes a text in tokens cut differently from the tokenizer's, and
  in Japanese often. The next request's prompt is made from the text, so it left the engine's tokens in the middle of
  the reply, and Qwen4, whose state cannot go back to a position, read the whole reply again. The server now remembers
  the reply in the tokens the model wrote and uses them in the next prompt of the same conversation. This also holds
  for a reply that was stopped, a saved conversation and a restarted server. The text does not change.
  `XESTRATA_REPLY_TOKENS_AS_WRITTEN=0` turns it off. It is not used for Qwen3.8-Flash-Next, nor when the config's
  `model_name` does not tell the model.
- Short reads: when only some tens of tokens are read, the engine chooses between the verify windows and the batched
  path, and that choice was corrected. It used to estimate a window's cost from its token count alone, so the 3-token
  read at the head of each turn made an 8-row window look about twice as expensive as it is. The fixed cost of a window
  is now estimated apart from the cost of its rows, and the limit used before anything is measured went from 64 to 28
  tokens. Reads of 36 to 69 tokens take 16 to 37% less time.
- The prompt chunk: `--prefill auto` reads 4,096 tokens at a time instead of 2,048 ([details](DETAILS.md)).
- The prompt's streams: from the first layer to the last but one, the hyper-connection streams are held in FP16
  instead of FP32. The idea is upstream XeStrata's (0b22431da, c897d2958); `gr_upmix`, which reads them on the 890M,
  got an FP16 form as well. At 4,096 tokens the attention write went from 4.77 to 3.57 ms, the experts' write from
  6.37 to 5.96 ms and the read from 3.77 to 3.26 ms. The rounding differs, so answers can change;
  `XESTRATA_PREFILL_R_F16=0` goes back to FP32.
- Narrow products: products of up to 256 columns and 512 rows, such as the hyper-connection reads and the router, have
  only a few tiles and used part of the GPU. They are now split along K and computed side by side (256 x 8192 with 128
  rows: 330 to 122 us).
- decode: in the verify window, picking the router's top 8 and deciding how to read the experts take one launch
  (before, only the top-10 form did). Scoring the QSA blocks takes 31 exchanges within a sub-group instead of 160. Both
  give the same output to the bit.
- Preparing a long conversation: what each request rebuilt from the whole conversation (the lookup index, the tokens'
  text, the thinning of the checkpoints) is now brought up to date from what changed since the request before.

## Integration through Strata 0.1.88

The 485 commits (merges left out) from after upstream's Strata 0.2.34 (after eb6613fa6) to 0.2.36.1 (engine version
0.1.88, 2026-12-20, 5e99cab09) were looked at. The list is `.upstream-0188.md` (the repository root, outside git).
348 of them are the new engine for Mistral 5's NemoChonk-Nano-95B-A7B (CUDA, HIP, Metal) and its setup, serve and
Control changes, and touch NemoChonk's paths only.
NemoChonk uses 6.7 billion parameters a token, so its decode on the 890M would be about half Qwen4-35B-A3B's; this fork
does not take it.
For the other 137, every subject and the files touched were read, and the diffs of the ones that touch files the fork
has or that are about AMD, integrated GPUs, Qwen4, MTP, serve or setup.

Eight serve and setup changes were taken.

- Reading tool calls (upstream #10174, #10203): a call written right behind prose in the thinking, and a call glued to
  `</think>` after a quote, are read as calls. A call written without `</parameter>` has its values cut where the next
  declared parameter opens at the start of a line, or at the call's end. Both work only with `tool_call_recovery` on.
- serve: an explicit `min_p` of 0 reaches the engine. `service_tier` is checked, and `usage.service_tier` says
  `standard`. When the engine writes that the VRAM is nearly full, the server window says so once. The done line ends
  with the request's id, the time and who cancelled it.
- setup: a download refused with 401, 403 or 404 stops without retrying and says why, without blaming the internet
  connection.

Upstream's engine changes for AMD (spilled experts kept page-locked on the AMD main route, the cost-aware MTP window
on RDNA3, streamed K/V for long contexts on HIP) are for discrete GPUs or already in the fork (the cost-aware MTP window
is `STRATA_SPEC_COST`).

### Ideas from the NemoChonk engine

The NemoChonk HIP engine has ideas that could help Qwen4-35B-A3B on the 890M; they were compared with the fork's
paths, and what was left was measured interleaved on the 890M.

- The verify window's GDN in one launch: the fork already runs the window's tokens inside the kernel and reads the
  state once (`gdn_step_norm_multi`).
- The activations of the prefill expert product made int8 once a token: the fork does the same, with the same tile
  shape (128 x 128, K 64 at a time).
- A raised wave priority during the WMMA products (`s_setprio`): prefill went from 776.6 to 773.9 tok/s at 3,389
  tokens and from 757.5 to 749.0 tok/s at 13,393 tokens, so it is not in.
- MTP drafts cut where the product of their probabilities falls below 0.35: 0.35 against the default 0.5, 5 rounds
  each, gave 64.13 and 64.19 tok/s greedy and 62.74 and 63.01 tok/s at temperature 0.7, within the
  noise. The default is unchanged.
- A prefill chunk of 4096 on a UMA APU, and expert launches bucketed by rows: the fork picks 4096 or more with
  `--prefill auto` and skips empty row tiles, so there was nothing to port.

### The 890M's decode and prefill (xe0.2.36.1-1)

Apart from the integration, xe0.2.36.1-1 makes Qwen4-35B-A3B's decode and prefill faster on the 890M (d339d6b42). The
answers do not change (top1 100% and KL 0 over 4,995 teacher-forced positions).

- prefill: IQ3_XXS's and IQ3_S's grid tables go into local memory, and the RDNA WMMA loop reads the next step ahead.
- decode GEMV: on an integrated GPU on HIP, a verify window of 3 or more columns is computed with two rows a sub-group
  and no barriers (`XESTRATA_MMVQ_ROW2=0` restores the former form). The output is the same to the bit. Windows of 1
  and 2 columns were slower that way and keep the former form.
- the hyper-connection read: an integrated GPU on HIP that reads Q8_0 without timing it also writes the next
  projections' q8_1 in the read (`XESTRATA_HC_Q8_FUSE=0` turns it off). The read and the mix are fused into one kernel
  only for a window of one token.

Measured interleaved on the 890M (the GPU cooled below 50 °C, 3 rounds, prefill 2): greedy decode from 63.06 to 64.14
tok/s, temperature 0.7 decode from 61.69 to 62.69 tok/s, prefill of 3,389 tokens from 771.1 to 779.9 tok/s and of
13,920 tokens from 755.0 to 762.0 tok/s.

## Integration through Strata 0.1.84

The 267 commits (merges left out) from after upstream's Strata 0.2.32 (after cacff94df) to 0.2.34 (engine version
0.1.84, 2026-12-18, eb6613fa6) were looked at. Every subject was read, and the message and diff of the ones that touch
files the fork has or the 890M (gfx1150). The list is `.upstream-0184.md` (the repository root, outside git).
Most of them are CUDA changes for the RTX 30 (sm_86), KQP changes for the R9700 and Strix Halo, the Qwen4 steps of the
Control, the terminal launcher and the app, and Metal changes.

From xe0.2.34-1 on, Qwen3.8-Flash-Next is frozen: it is kept working, but it gets no more speed work. Improvements go to
Qwen4-35B-A3B only.

### The 890M changes, measured again

<!-- upstream-name: off -->

In 0.2.34 upstream added a set of changes for the 890M: the Windows gfx1150 arch-default table (`STRATA_HIP_FAST_DEC`,
`STRATA_PP890_MOE`, `STRATA_PF_DM16`, `STRATA_HIP_PROMPT_F16` and the integrated GPU's prompt set) and a kernel that
computes Qwen4's i-quant prompt experts on FP16 WMMA (PP890-MOE). They are upstream's HIP kernels and a Windows table,
so none was taken as it is. Upstream's HIP engine (v0.2.34 built for gfx1150, the table's values given as environment
variables) and the fork were measured in turn on the 890M under Linux, and only what helps was ported to the fork's SYCL
paths.

The table below is the 890M running Qwen4-35B-A3B (SC117 abliterated GSQ-RCO IQ3_XXS with Enpitsu-JA v2's output head),
greedy, measured in turn:

| | The fork (before this integration) | Upstream (Linux defaults) | Upstream (the Windows 890M table) |
| --- | ---: | ---: | ---: |
| Decode with MTP (six short conversations, 200 tokens) | 63.1 tok/s | 37.9 tok/s | 37.1 tok/s |
| Decode without MTP | 38.3 tok/s | 26.7 tok/s | 26.7 tok/s |
| Prefill, 3,389 tokens | 605 tok/s | 171 tok/s | 740 tok/s |
| Prefill, 14,468 tokens | 605 tok/s | 166 tok/s | 729 tok/s |

- The fork decodes faster, and `STRATA_HIP_FAST_DEC` made the 890M 2-4% slower under Linux. There is nothing to take
  for decode.
- The prefill gap is not the PP890 kernel itself. Turning upstream's switches off one at a time, PP890 ran as fast as
  upstream's FP16 WMMA (native_h11p). Most of the gap is computing the dense projections in FP16 and the shape of the
  prompt attention's kernel.
- On Qwen3.8-Flash-Next the fork's prefill is about twice upstream's (284 against 145 tok/s at 3,378 tokens); there is
  nothing to take.

<!-- upstream-name: on -->

### What was taken

Qwen4-35B-A3B's prefill speed (the 890M, the model above, the mean of 2 rounds in turn):

- The int8 expert products skip the 16-row tiles past an expert's last row (`iq_mmq`). The answers stay the same bit
  for bit. The dense projections go through the same products, so they gain too. 3,389 tokens 601 -> 642 tok/s, 14,468
  tokens 599 -> 623 tok/s. The kernel is shared, so Qwen3.8-Flash-Next is faster too, with the same answers.
- On a shape with 8 query heads a KV head (Qwen4-35B-A3B), the integrated GPU takes `flash_attn_select`'s prompt
  attention first too. PromptAttnWmma reads 32 cells at a time, packs two queries over the union of their cells and
  applies the gate in its epilogue. The attention took 656 -> 386 ms at 3,389 tokens and 3,830 -> 2,716 ms at 14,468
  tokens, and prefill went 601 -> 630 tok/s at both lengths. Other shapes (Qwen3.8-Flash-Next) keep their path.
  `XESTRATA_PA_IGPU_SELECT=1` / `0` picks either for every shape.
- Where the compiled shape's n_embd is 2048 (Qwen4-35B-A3B), the dense projections of 1,024 rows or more are computed
  as FP16 products over weights dequantized to FP16: 3,389 tokens 603 -> 646 tok/s, 14,468 tokens 602 -> 624 tok/s,
  1,150 tokens 636 -> 638 tok/s. At 473 tokens FP16 was slower (526 against 487 tok/s), so products under 1,024 rows
  stay int8. `XESTRATA_PREFILL_DENSE_F16_ROWS=N` sets the rows (0: always FP16); `XESTRATA_PREFILL_DENSE_MMQ=1` keeps
  int8 at every size.
- Upstream's 128 x 256 FP16 WMMA product (`kernel_bk64`) became shape 9 of the shared product `mma_gemm`. It runs
  where K is a multiple of 64 and the product has at least as many tiles as the GPU reports compute units (8 on the
  890M). The 890M's large projections went from 6.4-7.4 to 9.4-11.7 TFLOP/s (8192 x 2048 at 2,048 rows: 10.20 -> 6.67
  ms). The last tile along M and along N is moved back to end at the last row and column, and the rows and columns it
  covers again are not stored. After the three above, prefill went 690 -> 766 tok/s at 3,389 tokens and 666 -> 731
  tok/s at 14,468. The product is shared, so the plain engine's and the image engine's FP16 and BF16 products take it
  under the same condition. `XESTRATA_MMA_SHAPE` picks the shape.
- Together, Qwen4-35B-A3B's prefill went 601 -> 766 tok/s (+27%) at 3,389 tokens and 600 -> 731 tok/s (+22%) at
  14,468 tokens, past upstream's Windows 890M table (740 and 729 tok/s); 636 -> 700 tok/s at 1,150 tokens. Decode did
  not change (63.5 and 63.6 tok/s over six short conversations). The attention and the dense projections round
  differently, so the answers are worded otherwise; they were checked to answer correctly.
- serve: a start that stops on an argument the engine does not know names that argument (56bb97765). A run config whose
  arguments carry `--expert-profile-save` starts from the learned expert profile too (4c67fc073). That a request past 64
  tool pictures does not encode them all again (60c6f27dc) already held in the fork, whose `prepare()` runs inside
  `Vision.batch()`; only the tests were taken.
- setup: an optional file setup goes on without (a Twindex fit, the DFly2-KV pack, the refusal-removal control vector,
  a plain model's picture reader and the like) no longer says "Setup stopped" first (6179ec504, 135951087). A file whose
  size changed after it was checked against its pinned SHA-256 is downloaded again instead of "already downloaded"
  (21ba781d0; the marks of files installed before the pins stay, so an installed model runs without the network).

### What was not taken

<!-- upstream-name: off -->

- `STRATA_HIP_FAST_DEC` (decode's Wave32 GEMVs): slower on the 890M under Linux.
- The PP890-MOE kernel: as fast as upstream's FP16 WMMA. The gap to the fork's int8 expert products is about a tenth.
  Computing them on FP16 activations stays in the list as an idea to measure again after the other changes.
- Running Qwen4's `.strata` tiers on AMD's main engine, `--kv-grow` by default on the Windows 890M, Loop, and the
  DFlash2 choice: upstream's Control and HIP start steps. The fork runs Qwen4-35B-A3B from its GGUF on its own engine.
- The changes for the RTX 30 (sm_86), the R9700, Strix Halo, Metal and Intel Arc, the Control, the terminal launcher,
  the app and upstream's packaging.

<!-- upstream-name: on -->

## Integration through Strata 0.1.81

The 285 commits (merges left out) from after upstream's Strata 0.2.30 (after 68d642db5) to 0.2.32 (engine version
0.1.81, 2026-12-15, cacff94df) were looked at. Every subject was read, and the message and diff of the ones that touch
the engine's shared parts, serve, setup or tools. The list is `.upstream-0181.md` (the repository root, outside git).
Most of them are HIP changes for the R9700 (gfx1201), running Qwen4-35B-A3B's `.strata` on the main engine, CUDA
opt-ins, and the Qwen4 steps of the Control, the terminal launcher and the app. The paths that run Qwen3.8-Flash-Next
and Qwen4-35B-A3B's GGUF on the 890M did not change.

What was taken:

- Engine: `--expert-cache auto` takes no more slots than the model has experts (the layers times each layer's experts;
  0214a134a). Until now, without a profile, a GPU that holds every expert was given slots past that count, memory that
  was never used (6.8 GiB on an RTX 5090 in upstream's measurement). The plain engine already caps each layer at its
  experts.
- Speculative decoding: when a short lookup window already beats the MTP, a wider window not measured yet is still
  tried (4179c749f). Until now the wider window's cost could stay a guess and never be chosen. Verification keeps the
  output, so it does not change. The change is in the draft policy the two engines share.

What was not taken:

- The HIP set for the R9700 (gfx1201, RDNA4): WMMA and wave32 kernels, tree verification (Tree16, Tree32), a GPU suffix
  index, a window-width controller and more. The fork's engine is SYCL, and the 890M is a gfx1150. The speculative
  parts are kept in the list as ideas (not tried).
- Running Qwen4-35B-A3B's `.strata` on the main engine (Q4S's page-locked tier). It reads the experts beyond PCIe from
  CUDA's page-locked memory; the 890M has unified memory, and the fork runs Qwen4-35B-A3B's GGUF.
- `--spec-long-ctx` (an MTP window of 2 after a long prompt). The fork's draft policy picks the MTP window's width by
  the costs it measures for each context-length bucket.
- The choice of Qwen4-35B-A3B's BF16 word table (PLE). It makes the download larger, and a BF16 table did not fit the
  890M's RAM and was slow.
- CUDA opt-ins, the K/V that serve's slots share, Metal's and Intel Arc's changes, and the Qwen4 steps of the Control,
  the terminal launcher and the app (the draft layer, downloads from ModelScope). The fork has neither the Control nor
  the terminal launcher; its entries are setup.py and the launcher.

## Integration through Strata 0.1.79

The 171 commits (merges left out) from after upstream's Strata 0.2.29 (after 3f72fa282) to 0.2.30 (engine version
0.1.79, 2026-12-12, 68d642db5) were looked at. Every subject was read, and the message and diff of the ones that touch
the engine's shared parts, serve or tools. The list is `.upstream-0179.md` (the repository root, outside git).
Most of them are Intel Arc's (upstream's SYCL engine and the Control), upstream's standalone engine strata-q4-lite,
Qwen4-35B-A3B's `.strata` v3, and the app. The paths that run Qwen3.8-Flash-Next and Qwen4-35B-A3B's GGUF on the 890M
did not change.

What was taken:

- Engine: the elastic K/V (`--kv-grow`) maps every array's new chunks of a pool before it zeroes them (5173db096).
  Upstream saw, on an R9700 (gfx1201, ROCm 7.10), that zeroing chunks right after mapping them made the first write to
  the next chunk a page fault. The fix is in `kv_elastic.hpp`, which the two engines share, so both the generate and the
  plain engine have it.
- Web chat: a request refused for a picture that could not be read leaves the history and goes back to the message box
  (2ab986f25, dac61886c). Until now every later request sent the same picture and failed too.
- Web Monitor: a request that gave one token is not a decode speed (c1fb2a037, 3da252681, f9fe657af). Its first token
  comes with the prefill, so it read thousands of tokens a second.
- Web chat: MetaTrader sources (`.mq4`, `.mq5`, `.mqh`) are attached as text files (425fb1bea).
- MCP: an install with its result record is over, even when its PID was given to another process (c4169bf42).

What was not taken:

- Running Qwen4-35B-A3B's `.strata` v3 (Q4S, laid out per expert) on the main engine. It needs new CUDA and HIP kernels
  and their port to upstream's SYCL engine. The fork's engine repacks a `.strata` file's experts into its pack, so the
  v3 Compact ran unchanged by [Upstream's `.strata` builds](MODELS.md#upstreams-strata-builds). On the 890M, though,
  measured interleaved on the same engine, its decode was slower than the setup of the README's speed table
  (GSQ-RCO IQ3_XXS): 55.0 against 63.0 tok/s with MTP, 31.8 against 38.3 tok/s without; the prefill was the same.
  Upstream itself says that v3 may run slower on an AMD GPU that the v3 file does not fit.
- Phases 1 to 4 of the "Qwen4-35B-A3B architecture suite". Each is off by default and is for strata-q4-lite, CUDA
  (Tensor Cores, Hopper and Blackwell), Metal or two GPUs. Two of them are kept in the list as ideas that could apply to
  the fork's shared parts: the long-context QSA decode (LSA's two-pass scan and CUDA graphs; 4.34 times as fast at 64K
  on Blackwell in upstream's measurement), and splitting a prefill so that the decode of other slots goes on in a
  multi-slot serve. Neither was tried.
- Intel Arc's changes (upstream's SYCL engine, the SYCL build of the split engine, the Control's and setup's Intel
  tiers, reading Intel GPUs' figures, packaging).
- The Control's, the terminal launcher's and the app's changes. The fork has neither the Control nor the terminal
  launcher: its entries are setup.py and its own launcher (`launcher/`).

## Integration through Strata 0.1.77

The 403 commits (merges left out) from after upstream's Strata 0.2.28 (after e654c3151) to 0.2.29 (engine version 0.1.77, 2026-12-08, 3f72fa282) were looked at. Every subject was read, and the message and diff of the ones that touch the engine's shared parts, serve, setup or tools. The list is `.upstream-0177.md` (the repository root, outside git).
237 of them change engine/, most of those upstream's standalone engine strata-q4-lite and the CUDA, HIP and Metal kernels. 107 are the app and the distribution tools. The path that runs Qwen3.8-Flash-Next on the 890M did not change.

Taken:

- ISTA-DASLab's GSQ-RCO GGUFs (Qwen4-35B-A3B's IQ2_S, Q2_K_XL, IQ3_XXS and IQ3_S). Upstream added IQ1_S gate/up and IQ2_XXS, IQ2_XS and IQ2_S down to its CUDA and HIP kernels (10fdb5b7d, a46d0d133, e9ac43b33). The fork's SYCL kernels computed every one of those types already, so what was added is checks and tools. The 27 gate/up and down pairs the four builds' layers use are in CTest as parity tests at the model's shape (2048 and 512; upstream's 54b6ae4be and 34023bade). `tools/qwen4_split_gguf.py` and `tools/qwen4_mtp_rt.py` read a build whose n-gram table is published as a file of its own name without the table beside it (the idea of c763f68db). The steps and the speed are in [MODELS.md](MODELS.md#ista-daslabs-gsq-rco-builds).
- serve: a closing think tag written right after a code fence ends the thinking (a16119dac). Upstream reports that GSQ-RCO's IQ3_XXS sometimes closes a draft code block in its thinking and writes the tag glued to that fence. The tag was taken for a quotation, the answer went to the reasoning, and the reply was empty.
- Engine: a STOP that arrives right after a GEN line is not lost (1a8001cf7, 7904b010e). The STOP flag was cleared after the request's line had been taken, so a STOP that arrived in between was cleared and the request ran to its last token. It is in the standard-input reader the two engines share (`StdinLines`).
- Engine: when a prefix is borrowed from the conversation cache and the conversation to borrow from is already gone, the request prefills without borrowing (2e2190a2e). The engine used to exit.
- serve: when the chat template cannot render the head `strata_prefix` points at on its own, the request is not refused and goes on without a pinned prefix (0bf690c8b). Qwen's templates refuse a head that holds only the system message.
- MCP: `strata_start` and `strata_logs` take the long model ids setup writes (`custom-` and up to 48 characters; c92bbb157).
- Engine: with a PLE table locked in RAM, the read-ahead hint (madvise) before a row is read is left out (a part of eae0e2f63).
- tools: `qwen4_mtp_rt.py` reads the MTP block in a checkpoint's safetensors file (`--safetensors`; upstream's 6293196f5). An MTP retrained for code (beanscrack's CodeMTP), measured on the 890M, was as fast as the official MTP of 2026-12-07 (53.6 against 53.8 tok/s on the six chats, 59.9 against 60.3 tok/s on eight coding prompts). The recommended combination did not change.

Not taken:

- The changes to upstream's standalone engine strata-q4-lite (picture input, DFlash2, the stages for Strix Halo, RDNA2 and RDNA3, Blackwell and Volta). The fork runs Qwen4-35B-A3B on its own engine. The Strix Halo (gfx1151) changes make the decode of the `.strata` builds 15 to 16% faster in upstream's measurement. Their card check does not match the 890M (gfx1150). Whether their ideas carry over to the fork was not examined.
- The CUDA, HIP and Metal kernels and defaults, the paths for several GPUs and for batching several requests, and the Windows-only changes.
- setup's and the app's installation of Qwen4-35B-A3B (the list of GSQ-RCO builds, the replaced MTP, MTP.strata). The fork's setup does not offer this model yet.
- Starting without a profile when every expert is resident (the second half of 202b7c6f2). It was not tried.

## Integration through Strata 0.1.75

From after Strata 0.2.25 (781d7d55a) to 0.2.28 (engine version 0.1.75, 2026-12-05, e654c3151) is 476 commits without the merges, 0.2.26 and 0.2.27 among them. The 283 that concern Qwen4-35B-A3B were read from five angles, the other 193 one by one. The list is `.upstream-0175.md` (the repository's root, outside git).

What was carried over:

- The Looped adapter: a request chooses the depth (`loop_passes`) and LoopCD-Hidden (`loop_cd_omega`, `loop_cd_thinking`) (0703867d1). How to use it is in [DETAILS.md](DETAILS.md), in the section on the models other than Qwen3.8-Flash-Next. The fork's windows replay captured graphs, so a change of depth captures the window graphs again. The conversation cache's key (loop_key) is not in: the fork does not use the conversation cache while the adapter is loaded.
- serve: Qwen4-35B-A3B's chat dialect (a0a042d26, ead77d885, 2a1cf5423). This model's template does not take `medium`, so `medium` is read as `high` and `max` as `xhigh`. The model card's sampling applies now as well.
- The engine: the trained context is read from the model file's `context_length`. With Qwen4-35B-A3B (1,048,576) a `--max-context` above 262,144 no longer draws the warning that advises YaRN (the reason upstream widened its setup's choices to 1M, 8198ce896).
- setup's downloads (0011cf3d3, d30eaa234, e5053c540, 25d9e5165): a request is 1 GiB, an idle connection reads the last pieces a second time, and a connection far slower than the others is dropped and asked again. The progress does not say 100% before the last byte. The MTP layer's fetch (`tools/mtp_fetch.py`) counts its progress as the bytes arrive.
- setup: a plain model's install no longer stops when the picture reader cannot be fetched (fffc7ec47).
- setup: a `--calibrate` result records the version of the engine it was measured on, and is not applied to an engine of another version (2ecab0153).
- MCP: `strata_install`'s `kv` takes every format setup takes (ac19e898d).
- tools: `mtp_rt.py` reads the MTP layer's sizes from its tensors' shapes (30c86c596). `qwen4_intake.py` reads the published Qwen4-35B-A3B files (5ddb28095).

What was not taken:

- Upstream's new standalone engine strata-q4-lite (CUDA, HIP and SYCL implementations that run Qwen4-35B-A3B in the `.strata` format of upstream's author), its own codes (KEXP), its packages and settings. The fork runs Unsloth's GGUF and upstream's `.strata` builds alike on its own engine built for the q4_lite shape ([MODELS.md](MODELS.md)); a `.strata` file's experts are computed by the fork's kernels in the file's own quantization.
- The rest of the Looped adapter: the prefill through cuBLAS, the path that cycles inside a layer split over two or more GPUs, the Metal implementation, and the loop file for Qwen4-35B-A3B by upstream's author (dual coda).
- Ending an MTP fetch that is too slow and going on without MTP (a part of 0011cf3d3). The fork's setup stops the install when the MTP fetch fails.
- KV in FP8 (`--kv fp8`), the changes for NVIDIA alone (the sm_61 and sm_70 kernels, Q4_OPT), the Metal (Mac) engine, the UMA change for Windows alone, upstream's SYCL engine (Battlemage).
- The changes for Ling-3.2-Air, Hy4-Flash and Inkling-2-Mini, the app, the AppImage and release tools, upstream's CI and tests.
- Offering Qwen4-35B-A3B in setup. The procedure stays the one in [MODELS.md](MODELS.md).

## Integration through Strata 0.1.73

From after Strata 0.2.23 (main's 8db8753d5 of 2026-11-28) to 0.2.25 (engine version 0.1.73, 2026-12-03) is 816 commits without the merges, 0.2.24 among them. They were sorted by the files they touch, and the 161 left were read one by one; the list is `.upstream-0173.md` (the repository root, outside git).
About 300 of them are the new model Ling-3.2-Air's, some 60 the Hy4-Flash GGUF's and some 70 Inkling-2-Mini's: the path Qwen3.8-Flash-Next runs on the 890M did not change.

What went in is three changes:

- The engine: `--deterministic` (`XESTRATA_DETERMINISTIC=1`, off by default): the same prompt and settings give the same answer on every run (afb43ae35). An answer can change from run to run because which experts the CPU computes and how large each verify window is are decided by the time things take. The mode computes every expert outside VRAM on the GPU (`--pcie-frac 1`; a share given is kept), gives the prompt no CPU share (`XESTRATA_PREFILL_CPU_SHARE=0`) and picks the windows' sizes from a fixed cost table (`XESTRATA_SPEC_FIXED=1`). A value you set is kept and said at the start. Both engines take it. On the 890M (Qwen3.8-Flash-Next IQ2_XS with MTP, 6 chats, greedy, 200 tokens, 2 interleaved rounds) all four runs gave the default's answers, and the default too gave the same answers in both rounds; decode was 38.4 / 40.6 tok/s against the default's 42.3 / 42.8, 5 to 9% slower. With the windows' sizes from the fixed table, 1,376 / 1,356 tokens were drafted against the default's 1,033 / 1,061, some 30% more.
- serve: the retry of a tool call also reads the name written in a JSON body inside `<tool_call>` (a0fb0aa89): an undeclared name is written again with the nearest declared one as the hint. A JSON body that is no call goes out as the text it was, the newlines before it included, and counts as unread tool-call markup.
- serve and the tokenizer: less CPU and RAM while idle (b7357be0d). Unloading the model drops the prompt cache and the tokenizer's cache; the monitor's record of a request is cut at 256 KiB while its JSON is written; the metrics are sampled every 10 s after 15 s without a reader and every second again at the next read; the tokenizer keys its merges with the vocabulary's own strings and does not cache pieces longer than 256 characters.

What did not go in:

- Ling-3.2-Air (its engine, serve and setup parts, the MLA CUDA kernel, Metal, packages) and the Hy4-Flash GGUF's engine and setup.
- Inkling-2-Mini's changes (an expert pool that grows and shrinks with a VRAM guard, FP8 for `--kv auto`, a 128K default context, serve's Inkling parts). Inkling-2-Mini's changes are not taken (2026-11-25).
- Splitting the experts over two GPUs (peer_experts' autonomous window, the mgpu layer, setup's asymmetric pairs).
- The fix of the CPU expert pool (af34ea030) where a worker that slept through a prefetch batch ran it late and stalled: XeStrata's pool has no prefetch batch.
- upstream rewriting its ggml-derived code itself (the 17 clean-p2 commits, the removal of its copy of llama.cpp, the ggml_type_name rename, the provenance notices of nine files). XeStrata keeps ggml-derived code under its MIT notice; of the nine files, XeStrata's kq_avx2.cpp holds other code, none of it from ggml.
- upstream's SYCL engine (the Windows Intel build of the Qwen engine, Battlemage's ESIMD dense product, `--spec 2` on Arc B), setup's changes for Intel, the Mac and NVIDIA, the app, upstream's tests and packaging.
- Setting `--deterministic` from upstream's launcher (strata_cli), and a request's floor for the output's room (a field of upstream's app).

## Integration through Strata 0.1.70

Strata 0.2.22 to 0.2.23 (engine version 0.1.70, 2026-11-27) is 236 commits without the merges. Each was looked at; the list is `.upstream-0170.md` (the repository root, outside git).
About 200 of them are Inkling-2-Mini's, and most of the rest are for NVIDIA, Windows, Control and the app, and upstream's packages: the path Qwen3.8-Flash-Next runs on the 890M did not change.

What went in is one change:

- serve: the note written when the engine ended abnormally names a lack of RAM only where something points at it (c282ce6c4): a `bad_alloc` or out-of-memory line in the engine's log, the kernel's kill (signal 9), or, on Linux, an exit status nobody can read. With such a line in the log the note is the RAM one even when a signal ended the engine. A Windows crash status (0xC0000005, an access violation, and the like) is reported as a crash of the engine, not as "exited (code N)" or as a lack of RAM.

What did not go in:

- Inkling-2-Mini's changes (the kernels and tables for the RTX 50 cards, the DFlash 2 drafter, the tail skip of `--turbo`, the GSQ-RCO GGUFs, the 16 KiB-aligned `.strata` layout, serve keeping a long conversation's slot under `--parallel 2`, and others). Inkling-2-Mini's changes are not taken (2026-11-25).
- The fix for the GGUF stage pool being cleared when the start-up's unbuffered reads end (34cf13848). XeStrata does not have that start-up read.
- The CPU's 4-row dot kernels becoming the default from two tokens in a call (5bafbe3bc). XeStrata's CPU experts do not have those kernels.
- Custom builds, a person's own `.gguf` or `.strata` files under a name of their own (e28d9222f and eight more). XeStrata's setup has taken a person's own files with `--gguf` and `--name` before.
- Ornith-1.5-35B-A3B in the lists of Control and the app (d21329299 and others). XeStrata has run that model before.
- The fix for upstream's Terminal launch screen freezing while the hardware is read again (82623cd60). Its cause is starting PowerShell several times on Windows, and XeStrata's setup does not call PowerShell.
- The Turing kernel series of NVIDIA on by default (017b6b865), the debug switch of upstream's CUDA and HIP prefill (fd5fc4aa7, c159570f6), Metal, the app, upstream's packaging and CI.

The 10 commits on main after the tag (up to 8db8753d5 of 2026-11-28) were looked at as well: they are Inkling-2-Mini's CUDA path, its settings register and the version of Inkling-2-Mini's engine (0.1.71).

## Integration through Strata 0.1.69

Strata 0.2.21 to 0.2.22 (engine version 0.1.69, 2026-11-25) is 39 commits without the merges, 0.2.21.1 among them. Each was looked at; the list is `.upstream-0169.md` (the repository root, outside git).
The engine changes are the layer split of several GPUs and Inkling-2-Mini's CUDA path only: the path Qwen3.8-Flash-Next runs on the 890M did not change.

What went in:

- serve: `/v1/responses` sends a keep-alive every `KEEPALIVE_S` while the model writes a custom tool's input (Codex's `apply_patch`, e83de74d7). Nothing went out until the input was whole, and a client or proxy that cuts a quiet stream ended a healthy request.
- setup: the folder of a run config is made before the config is written into it (2fdbdb56d).
- web: the 401 messages that ask for an API key say where the key comes from (`--api-key`, `STRATA_API_KEY`, the run config's `api_key`; 51644762f, 284e2c5b6).

What did not go in:

- Inkling-2-Mini's 11 commits (the tool results' names, the model card's sampling for a request that names none, the thinking budget and levels, scaling pictures read on the CPU, setup's HIP plan and others). Inkling-2-Mini's changes are not taken (2026-11-25).
- Keeping the greedy default under `--mtp` for Qwen3.6 only (1e5070f73). XeStrata never took that default (d35353903), so Qwen3.8-Flash-Next has run with the model card's sampling all along.
- A conversation cache that grows past 8 GiB with the RAM (6c3f3fbb4). Its size is the free RAM less the model file and reserves, so on the 890M with 64 GB and Qwen3.8-Flash-Next it stays at 8 GiB.
- The lend reservation of a layer split over several GPUs (7ab0d923c, 2aed34d4e), the READY wait counted from the last sign of life (89ef8456a; XeStrata waits while the engine uses the CPU or the disk), and the drafter Auto picks on an AVX-512 CPU (289fa51de; XeStrata's setup does not pick DFlash2 by itself).

## Integration through Strata 0.1.67

Strata 0.2.19 to 0.2.21 (engine version 0.1.67, 2026-11-24) is 293 commits without the merges. Each was looked at, and what touches the engine, serve, setup and the tools went into XeStrata-890M. The list is `.upstream-0167.md` (the repository root, outside git).
Most of them are changes for NVIDIA, Intel's Battlemage and Panther Lake, Windows and several GPUs, the app, Terminal and Control layers, and the Hy4-Flash engine; none of those is in what this section brought in.

What went in:

- Engine: a conversation that enters a batch slot keeps every checkpoint that is a prefix of it (1f1057b3f), so a follow-up request that branches off mid-conversation resumes at a message boundary.
- Engine: the conversation cache also drops an older snapshot whose tokens are a prefix of the new ids (f87121058). The park stage counts only the index rows of a streamed K/V (part of ad4c565e8); a start on the 890M with streamed K/V had the stage take about nine times the shared RAM it needs.
- Engine: `STRATA_WATCHDOG_S` and `STRATA_WATCHDOG_IO_S` are checked, and a value out of range falls back to the default (dca06a36d). Whether the prompt and `max_new` fit the context is checked first, in a form that cannot overflow (#6493 of 534802c8d). A GGUF number array is read up to 1,024 elements (3319f9e27).
- serve: the 503 of an engine that died carries its exit code and its last ERR line (f1f91d97b). An engine that died three times in ten minutes is not started again (264b155dd, 6a6e56d55).
- serve: a request's pictures stay in the cache until they are copied into its combined file (91fb63284), and a picture the reader could not read is sent once more as a PNG. `/v1/models` gives the answer length limit as well (f5ab600d5).
- Inkling-2-Mini: the SYCL window K/V ring is the window plus one step's capacity (64c224f3c). The ring was exactly the window, so a prefill chunk across the window overwrote keys that the chunk's own tokens still read. A `--parallel` that does not fit is refused at start (de1768f2b and others).
- Inkling-2-Mini: ggml-org's GGUFs, the drafter's tensor names and types, and the return of mmap pages once copied (a8e30004a, de3cb634a, d528772fc, 8c2afbc2b and others). GGUF and safetensors models run on the CPU backend only; the SYCL backend refuses anything but .strata at start (1178074aa).

What did not go in:

- Inkling-2-Mini's new features (the thinking levels, the slot routing, the drafting governor, reading GGUFs directly on SYCL, the diagnostic tools and others, 36 commits). This fork's goal is Qwen3.8-Flash-Next, so they are not taken (2026-11-25).
- AVX-512 for the CPU experts (4414c2988). An ordinary start on the 890M has all 24,576 experts in the GPU cache, so the CPU experts do not run.
- Upstream's HIP kernels for Unsloth's quantizations (9e3ad2778, 5ea521afe). Upstream's HIP build on the 890M decoded faster in v0.2.21 than in v0.2.19 (22.0 to 22.2 against 19.9 tok/s, three interleaved rounds). Part of it is expert mode 8, now the default on gfx1150 as well: with `STRATA_HIP_EXP8=0` it gave 20.9 to 21.7 tok/s. XeStrata has had mode 8 as its default before. XeStrata in the same rounds: 41.7 to 42.5 tok/s.
- Greedy for a request without sampling fields while the MTP is on (d35353903). Upstream's engine stops the MTP on a sampled request; XeStrata's does not. Taking it would change the answers to a default request. On the 890M the model card's sampling decoded about 9% slower than greedy (37.8 to 38.5 against 41.7 to 42.5 tok/s, three interleaved rounds); for that speed, write temperature 0 in the config's sampling block.
- The fused MTP and QSA for several `--batch` slots (0f1738e61, CUDA), per-key concurrency (7bff4c47a), the Arabic draft vocabulary (2a8265942) and the 404 for another size's model ID (fba071562).

## Integration through Strata 0.1.65

Strata 0.2.15 to 0.2.19 (engine version 0.1.65, 2026-11-22) is 1,082 commits without the merges (609 up to 0.2.16, 473 after it). Each was looked at, and what touches the engine, serve, setup and the tools went into XeStrata-890M. The lists are `.upstream-0162.md` and `.upstream-0165.md` (the repository root, outside git).
Most of them are changes for NVIDIA, Windows and several GPUs, the app, Terminal and Control layers, and the engine of the new model Hy4-Flash; none of those is in what this section brought in.
serve's tool call reader takes the argument types from the schema in this fork, so upstream's patches do not apply as they are; the ones that did not were written again in the fork's form.

What went in:

- Engine: `STRATA_ROUTE_TAIL_SKIP` is off by default (upstream 962475995, upstream's decision for the answers' quality). `STRATA_ROUTE_TAIL_SKIP=7` turns it on ([DETAILS](DETAILS.md)). An ordinary start on the 890M has 90% or more of the experts in the cache, where it did nothing before either.
- Engine: the reading of the free RAM inside a cgroup (cfb3d9bcb, ad9aa7597). A host that mixes cgroup v1 controllers with a `0::` line reads v1's limit, and a group without `memory.max` reads its parents' limit. When nothing could be read, the error says what could not.
- Engine: reading the PLE table counts as progress for serve's stall watch (c369e7392, fbd35fc21, fdba9ebd9), so a read from a slow drive is not taken for a hung engine.
- Engine: `STRATA_ROUTE_PRIOR` (opt-in) no longer writes its sentinel into the ids of a degenerate token (709d0a99c, 5144e8b53). While it is on, the window warm-up before READY is skipped too (027aac9bd).
- Engine: the CPU experts' window copies the ids, which the GPU rewrites, once at its entry (f0f39de26).
- Engine: the conversation cache refuses a conversation that does not fit before it evicts anything (4c3470aa8), and stops evicting when that gives no memory back (96edb9337, a1b7cd186).
- Engine: when serve's prompt read fails with a GPU error, the engine ends at once (the idea of 85c949f85, in the fork's form).
- Engine: a `--batch-mtp` slot's draft counts come back on the BDONE line (5152c0366). The f32 to bf16 conversion keeps a NaN a NaN (fda204b5c). A `--max-context` past the trained context without rope scaling gives a WARNING (252e6ea0c).
- serve: the tool call reader. It reads broken closing and opening tags, JSON inside `<arguments>`, Claude's `<invoke>` form, a bare `<function=NAME>` call inside the reasoning, a single unpaired backtick in the text and more (8426249f0, 05795a84a, 7c743ad7f, db0c38425, 859f0da47, c447a2850, 20056dbbe, 5959daece and others). Parsing a long streamed argument is linear (fb3c3ea69). `+10`, `010` and `.5` in an integer or number argument are read as numbers (bee824a22).
- serve: when the answer to a request that declared tools ends in a call form that does not run, the model is asked once, inside the same request, to write it again (e05e6e0cc; `"tool_markup_retry": false` or `STRATA_TOOL_MARKUP_RETRY=0` turns it off).
- serve: the answers. An error after the 200 is told in that API's last frame (cf0743747). An unexpected error gives a 500 without dropping the connection (e626616e4). A request field of the wrong type gives a 400 that names the field (c2767a851, 84ae5707b, 3755e94a3). A request cut short because the server stopped it gives a 503 (b1cdaa389).
- serve: `/v1/models` gives the context limit as `max_model_len`, `context_length` and `max_context_length` as well, and `GET /models/{id}` answers (dd6da3a9d, 18cce81d0, 23d94d00a). The thinking budget is also read from `thinking_token_budget` and `thinking_budget` (7ffd66628).
- serve: the periodic checkpoints of `--prompt-cache-every` sit on a grid from the resumed position (2c8d300ad). A request at temperature 0 gets no model card penalties (d7ce708ba, 3313dbd61). The server keeps glibc to two memory arenas (the server side of aeecf0f5d).
- serve: the Responses API's answer cut by `max_output_tokens`, Codex's multi-agent v2 items and the client-side `tool_search` (3af02433a, 3cb933d29, 277af44e9, e04cb092f).
- Engine: a kernel that computes the DFlash2 drafter's attention on RDNA's matrix instructions, opt-in (`STRATA_DF2_ATTN=3`, upstream d31256b79; the numbers are in the DFlash2 section above).
- A new model: Thinking Machines' Inkling-2-Mini, carried over with upstream's engine for it (`strata-inkling-2-mini`; [DETAILS](DETAILS.md)'s section on it went with the engine on 2026-11-27). Upstream's CUDA, HIP and Metal backends are not taken; the SYCL backend is changed to run on AMD's 32-lane sub-groups. A model's name is written in full here, so upstream's `ink_` and similar names became `inkling2mini_` (`tools/upstream/inkling2mini_names.sed`).
- setup: the RAM budget rule (`--resident-budget-gib`) is the RAM less 17 GB (8780e9fdc, c8d70bbcd). A PC whose GPU shares the RAM keeps the rule it had, the RAM less 24 GB, as upstream does, so nothing changes on the 890M.
- setup and tools: the Coder model's pin (3d54c7137), `--repo` of `mtp_fetch.py` (c9b6956c6), the tool that checks a conversation's continuation after its `--batch` slot was overwritten (6da257d80) and others.

What did not go in:

- The fix to saving and restoring a session without the MTP (1b58c335d). This fork refuses a session file without the MTP, so the fault does not occur.
- The pacer that keeps systemd-oomd from ending a model load (02c4bd423, aa754707c, cc0242cc8).
- The kernel that computes the prefill's experts on the FP16 matrix instructions (`STRATA_PF_F16=2`, upstream bbb22af24 and 7c3f971e1; upstream does not make it the default on gfx1150 either). Upstream's own HIP build was run on the 890M for the comparison. In a prefill of 3,419 tokens the experts' products take 4,995 ms on upstream's default, 3,638 ms with `STRATA_PF_F16=2`, and 3,719 ms on this fork's int8 kernels (gate/up 2,530 + down 1,189). That is no difference to the fork's kernels, so it is not carried over. Over the whole prefill upstream gains 3 to 5.5% with `STRATA_PF_F16=2` (16,085 tokens: 114-117 to 121-123 tok/s, three interleaved rounds), and the fork reads the same length at about 316 tok/s.
- The engine of the new model Hy4-Flash (Tencent, 220B). The smallest published file (SQ-64) is 62 GB and needs a 67.6 GB Engram file beside it. A PC with the 890M and 62 GiB of RAM cannot run it to check it, so it is not carried over.
- The cgroup v1 page cache credit (c9f031dcd) and the cap on `--prefill`'s chunk (c983ecc64). The first needs a part of upstream this fork does not have; the second fits CUDA's grid rows.

## Integration through Strata 0.1.61

Strata 0.2.13.1 to 0.2.15 (engine version 0.1.61, 2026-11-16) is 736 commits without the merges, 0.2.14 and 0.2.14.1 among them. Each was looked at, and what touches the engine, serve, setup and the picture reader went into XeStrata-890M. The list is `.upstream-0161.md` (the repository root, outside git).
Most of them (570) are CUDA and gfx12 prompt kernels, Windows on Strix Halo, the removal of DeepSeek V4.1, and the app, Terminal and Control layers, none of which this fork has.
The change that reads an integrated Radeon's long prompts with upstream's int8 kernels (69394994a) is not taken: this fork already reads them with its own SYCL kernels.

What was ported:

- Engine and serve: at the thinking budget the engine stops the thinking at exactly that token (GEN `hold=N:ID`, READY `hold` and `holdb`, DONE `hold`; upstream be101072b, 5aa7f1d88, b92075d92, 02020478b), and the wrap-up pass continues from the state the engine holds. On the 890M a request with a budget of 24 tokens stopped its thinking at 24, and the wrap-up pass read 19 of its 104 tokens and reused 85 (62 + 24 - 1).
- Engine: a decode window that finishes after the server's STOP is dropped, not committed (upstream 33648fef1; `STRATA_SERVE_STOP_SKIP=0` turns it off). Rows this fork's deferred GDN write-back (`STRATA_GDN_ACC`) still holds are written back before the window is dropped (this fork's own addition, `Verifier::drop_window`).
- Engine: an evicted conversation's memory goes back to the system, not into the C library's heap (upstream 8c71c4927).
- Engine: before READY, every speculative-decoding window width runs once so that its graph is made then (upstream 84e11a773; `STRATA_WINDOW_WARM=0` turns it off). This fork's draft policy may pick any width from 1 to S, so every width runs; a width that fails does not stop the rest.
- Engine: an arena for the parked conversations' K/V buffers (the segment pool; upstream e04c4c931, b0c818ad7, 6aba6d5fb, 8f4a2e0af, 07cf3f4af, 01e21ef20, ef371eba8; `STRATA_PARK_SEGPOOL_MIB`). Upstream's other pool, the checkpoint pool, is not in this fork and was not taken. When the RAM check evicts parked conversations, the arena's idle part goes back to the system after each eviction (upstream gives it back once, before the first: an evicted conversation's segments stayed in the arena, the RAM never grew, and every parked conversation could go).
- Engine: on an integrated GPU on the HIP backend under Linux, the KFD's queue evictions are kept out of the requests' way (upstream 0a17fb99e, 8f6393a37, 0ee263992, 6d8e42886, f9932c6ae, 6069c9d0c, f73fa7410, 03e687ace, f55afa152). Upstream chose them by the names of gfx11 integrated GPUs; this fork chooses by the KFD topology and the device's report ([DETAILS](DETAILS.md#amd-apus)). 59375eb06 was already in this fork.
- serve: STOP on a closed pipe raises nothing (bbf97633c). True and false written as strings in a boolean argument are read as booleans (1aabfb1ce). The listening bind does not call getfqdn (3e1fcaaf6). Child processes get `GGML_NO_BACKTRACE=1` (38ad0bcbd; `STRATA_BACKTRACE=1` leaves it out). The picture reader's READY is waited for with one deadline, other lines going to the log (4cce1ee4d). A request that comes while the server stops gets 503 (`server_draining`) (3cf22f5ef).
- setup: the low-RAM check compared GiB with GB; the units now agree (9a779fb40). The parallel download's first range probe is retried (95e9b7341). A container's memory limit below the RAM counts as the RAM (81ac7c8ef). The download test was made steady (f328c2cd2).
- Picture reader: the CPU build of `strata-vision` has its own reader (`tools/vision/own`; upstream 75ee0ea87 and 14 more commits; [DETAILS](DETAILS.md#images)). The 890M's default, the Vulkan build, keeps mtmd.

On the 890M, six chats (greedy, 200 tokens, 24,576 slots) ran in three interleaved rounds on this integration's build with its defaults and with the KFD measures, the window warm-up and the segment pool off.
The answers were the same in all three, and decode was 32.3 / 33.7 / 33.0 against 32.8 / 33.3 / 32.7 tok/s. The first request decoded at 40.2-41.4 tok/s instead of 37.1-39.7 with the window warm-up, and the time from the start to the first answer grew by 2-5 s, the KFD waits.

Not taken:

- The FP16 GEMM default for the 780M (gfx1103) alone (8d7f997d4) and the int8 prompt kernels for integrated Radeons (69394994a, 9187ef658).
- The checkpoint pool (`STRATA_CKPT_POOL`): the upstream changes it needs, ca378670b and others, are not in this fork.
- The split engine's hold check (part of 5aa7f1d88). This fork's split (`serve/split.py`) runs two `strata --serve` engines, and the decode engine takes the hold.
- The changes to the picture reader's GPU towers (`vit_gpu.cu`, `vit_metal.mm`) and the floor for builds for older CPUs (`STRATA_ISA_FLOOR`): this fork's CPU build is the portable one alone, with AVX2 as its floor.

## Integration through Strata 0.1.59 (the Qwen 4 shapes)

Strata 0.2.12 to 0.2.13.1 (engine version 0.1.59, 2026-11-09) is 219 commits; XeStrata-890M took only the groundwork for Qwen 4 shapes from them. The list is `.upstream-0159.md` (the repository root, outside git). The version stays xe0.2.12-1.
The fork never took upstream's geometry (the model's shape read from the GGUF and checked against the shape the kernels are compiled for, in upstream since 2026-10-12): it read the shape through `core/layout.hpp` and `artifact/model_spec.hpp`. The fork's SYCL kernels are their own port in `src/kernels/xe/`, so upstream's `sycl/` diffs do not apply with `patch`; they went in by line replacement.

What went in:

- The shape the kernels are compiled for is chosen by a header. `-DSTRATA_GEOMETRY=<name>` (`flash_next`, the default, `q4_lite`, `q4_mid`, `q4_big`, `q4_deep`) or `-DSTRATA_GEOMETRY_FILE=<path>` (a header for a shape not in the tree yet) selects it; with neither, the build is the one it was. The shape is `ModelGeometry` and `kCompiledGeometry` in `include/strata/core/geometry.hpp`, and `geometry_checks.hpp` checks with `static_assert` what every shape must meet. `geometry_from_spec` compares a GGUF's values with this shape, not with defaults.
- `prefill.cpp`, the prefill kernels, `fused_gr`, `s2_expert_grouped`, `native_ple_postops`, `qsa_prompt_attn`, `ngram` and the CPU experts' constants come from `kCompiledGeometry`. Flash-Next's values do not change. On the 890M with IQ2_XS, the installed engine (xe0.2.10-1) and the new build gave the same greedy answers on 6 chats, the same slots (24,576), and decode of 36.03 against 36.05 tok/s.
- `tools/q4geo_synth.py` (a synthetic GGUF of any shape, and that shape's header), `tools/qwen4_intake.py` (reads a GGUF's header and says what it takes to run a new model), `strata_tokenizer.pre_tokenizer_kind` and `serve/toolformat.py`.

The whole engine (`strata` and the tests) builds for each of `q4_lite`, `q4_mid`, `q4_big` and `q4_deep`, and a synthetic model of that shape runs in the engine on the 890M. No branch is added per shape: the head counts and widths come from `kCompiledGeometry`.

- The hyper-connection read (`fused_gr`) runs at hc_lr 256 to 512 (in steps of 64) and n_embd up to 4096: the Q8_0 chunk width comes from n_embd, the up rows' steps from hc_lr, and the one-token read takes the multi-token read when the normalised row does not fit the device's local memory. `gr_bench --ref` (CTest's `gr_read_ref`) compares the read with a CPU reference computed in double: every path of `q4_lite`, `q4_mid` and `q4_big` was within 1e-6 of the rms. Flash-Next's read is bitwise what it was.
- The prefill's GDN kernels are instantiated for the compiled shape's heads (ssm_k_heads and ssm_v_heads). The head counts have no default: the caller passes them. The kernels of the plain models (the path that reads the heads from the GGUF: 16 key heads and 32 value heads) are added only in a build whose compiled shape has other heads. A plain model with heads that are neither is refused when it is loaded, with a pointer to `--prompt-chunk 0`. The matrix-engine scan (`STRATA_GDN_TC`) takes up to 4 value heads a key head (64).
- CTest's `gdn_prompt_parity` compares the prefill's GDN gates, conv and recurrence with a CPU reference computed in double. The recurrence is compared on three paths, the FP32 kernels, the chunked one and the scan, and the output gate as sigmoid and as SiLU. On the 890M, at 16×32, 16×48 and 16×64 heads alike, the FP32 kernels and the scan were within 1e-4 of the rms and the chunked path, which uses FP16, within 2% of it. The decode's one-token kernel can be compared at other head counts with `gdn_parity --heads K,V`.
- The decode attention kernel is instantiated for the compiled shape's heads. On the 890M the prefill's attention is this kernel as well. `qsa_dense_attn_parity` compares the compiled shape with the CPU reference too.
- The tests that made their data at Flash-Next's widths (`expert_layout_test`, `file_expert_source_test`, `q2_bitplane_parity`, `native_expert_parity --synthetic`, `native_dense_ple_key_test`) make it at the compiled shape's widths. The part of `expert_layout_test` that reads the Flash-Next pack in `tests/data` is skipped, with the reason, in a build of other widths.
- `--mtp` and `--draft dflash2` read Flash-Next's drafter, so a build of a shape with other widths refuses them at start.
- Where the engine sizes the expert cache (`--expert-cache auto`) and the prefill has buffers of its own, memory is kept for those buffers. In a build of Flash-Next's widths it is upstream's figure as before (160 MiB and 680 KiB a token). In a build of another shape it is the count of the buffers the prefill allocates (`Prefill::bytes_needed`). upstream's figure leaves out the ring a chunk of 2,048 tokens or more takes (hundreds of slots of the largest blob). On the 890M at a chunk of 2,048 tokens the count is 1,578 MiB for q4_lite, 3,818 MiB for q4_mid and 5,106 MiB for q4_big. Flash-Next's IQ2_XS counts 1,383 MiB, within the figure's 1,520 MiB. These are the counts of a run that takes every product of the experts in int8. The engine times int8 against FP16 at startup and chooses between them; in a run where FP16 takes a part, the count is about 230 MiB more for q4_big and about 160 MiB more for q4_mid.

The synthetic models are a `tools/q4geo_synth.py --small-ple` GGUF, a `tools/iq_pack.py --compat-bf16` pack and a `tools/make_profile.py --no-base` expert profile. q4_lite, q4_mid and q4_big were made with 4 layers (the header goes in through `-DSTRATA_GEOMETRY_FILE`). q4_deep was made as the shape is, 64 layers and 512 experts (98 GiB). On the 890M, with 299 tokens read by the prefill and 84 generated greedily:

| Shape | Synthetic model | prefill | decode (`--spec` 2, 4, 6) |
| --- | --- | --- | --- |
| q4_lite | 4 layers | 2,671 tok/s | 178, 156, 141 tok/s |
| q4_mid | 4 layers | 1,128 tok/s | 79.3, 60.9, 53.9 tok/s |
| q4_big | 4 layers | 559 tok/s | 54.4, 49.1, 42.0 tok/s |
| q4_deep | 64 layers, 512 experts | 2.9 tok/s | 0.92, 1.03, 1.00 tok/s |

The q4_deep synthetic model's experts do not fit the RAM. They are read from the file as it runs, hence this speed.

With the q4_deep synthetic model the engine sometimes stopped with "verify: timed out" (2 runs of 16). The expert cache in host USM (38 GiB) was going to swap. When pages of the cache are swapped out, the driver stops the process's GPU queues until they are back. Expert weights do not compress, so a swap kept in RAM (zram) frees no memory by taking them, and the reclaim goes on until the swap is full. In the run that stopped, about 5 GiB of the cache went to swap in the 18 s before it.
The engine now locks the host USM cache in RAM with `mlock` ([DETAILS](DETAILS.md#less-ram-than-the-model-the-low-ram-mode)). All 14 runs with the cache locked ran to the end. With a reclaim of 14 GiB asked of the kernel in mid-decode, the run without the lock stopped with the timeout and the run with it ran to the end. Flash-Next's settings use this cache too. Its greedy answers to 6 chats are the same before and after the lock, and its decode, measured three times each in turn, was 35.5 to 36.4 tok/s before and 36.1 to 36.5 tok/s after.

The weights are random, so what the answers say cannot be checked. What was checked is that the greedy output stays the same across speculation windows (`--spec` 2, 4 and 6) and across two runs. Flash-Next gives the same greedy answers to 6 chats as before the change. Its decode, measured three times each in turn, was 35.0 to 36.5 tok/s before and 36.4 to 36.5 tok/s after.

Not taken: the feed that ships models of a new shape (`strata_control` and setup's shape engine), the CUDA and HIP geometry, Metal, and the Windows Strix Halo changes. The fork has no such layer and its SYCL kernels have no matching switch. SYCL's Q5_K and Q6_K downs have been accepted by the fork's `native_expert_supported` all along.

## Integration through Strata 0.1.58

Of the 84 upstream Strata commits (merges aside) from 0.2.11 to 0.2.12 (engine version 0.1.58, 2026-11-07), the ones that touch the engine, serve and setup layers came into XeStrata-890M. As last time, Strata's commits were applied with `patch -F3` and the hunks that missed were placed by hand. The list is `.upstream-0158.md` (the repository root, outside git).
Most of upstream's changes in this version are the CUDA/HIP kernels and the default table of the Strix Halo (gfx1151) on Windows, gfx12, NVIDIA, the AVX-512 rows of the CPU experts, the peer GPU, Metal, and the app, the Terminal and Control: none of them applies to this fork. The Strix Halo changes are for RDNA3.5, as the 890M is, but they are .cu kernels for the K-quant and Q5_0 experts of UD-Q4_K_XL and UD-IQ4_XS-v31, and this fork's SYCL kernels have no such switches.

What came in:

- engine: verify raises flag B behind the copies queued on the copy stream (upstream PR #5096). A layer with an empty plan raised it before an earlier layer's copies had landed. With no copy queued in the window it rises at once, as before. A pipelined round of the adaptive tier now names the whole round as its copy range (PR #4844, adaptive_range.hpp and adaptive_range_test).
- engine: the PLE reader's issue() folds a request of up to 64 rows in a stack array, with no hash table and no job vector (on the 890M decode reads the PLE rows from the file).
- engine: `STRATA_PREFILL_TIMING` does not record a mark in the phase already running (PR #4006): the same totals, fewer event records.
- engine: of the Strix Halo prefill changes, writing the down rows as FP16 (6e31946cb) came in as an idea only. The int8 down products (iq_mmq) write their rows as FP16 and the combine reads them, halving the rows a layer writes and reads back. It is on by default on an integrated GPU on the HIP backend and `STRATA_PF_DM16=0` turns it off; `=1` turns it on elsewhere. A layer with a CPU share or a helper GPU keeps FP32. On the 890M with IQ2_XS, a 15,251-token prompt's prefill went from 313.3 to 316.5 tok/s (+1.0%). The answer differs by the FP16 rounding.
- engine: `STRATA_DF2_GATE=1` (opt-in) chooses DFlash2's window from the drafts' survival estimated per request. window_rule_test is in CTest.
- serve: tool-call reading. `<function=tools NAME>` and `<function=tools>` (#5409), the misspelt openers `<toolcall>` and `<tool-call>` (#5276), and an MCP tool written by the last segment of its name (#5281) are read as calls of the declared tool. tool_choice "required" with two or more tools writes only `<tool_call>`. The setting `undeclared_tool_calls` (`STRATA_UNDECLARED_TOOL_CALLS`, default text) returns a call of an undeclared tool as a call (#4622). These checks look only at the end of the buffer.
- serve: request accounting. A prompt read that gave way (BYIELD) adds its time and tokens once, the admission's time is not counted twice, and a figure the engine did not report stays unknown (None) instead of 0.
- setup: a download with the wrong SHA-256 is kept as `<name>.bad` instead of deleted. The next run hashes it again and takes it if it matches; a good new download or too little room removes it.
- tests: Anthropic tool_result blocks follow tool_use_id (the ordering has been in this fork before), and the Anthropic route answers with the loaded model whatever model name a request carries.

Not taken:

- The line about the free memory at the start on an integrated GPU (530a29ea2). Upstream stops advising a larger --vram-reserve-mib only in the Strix Halo's resident RAM mode. On the 890M a larger reserve does raise the figure, so the line stays: the expert cache in host USM takes the free RAM less the reserve. With 13 GiB of RAM held by another program, the figure was 0 MiB at a reserve of 1,624 MiB and 1,948 MiB at the advised 3,760 MiB.
- The line about an integrated GPU whose RAM budget leaves no room for the expert cache (1d342f083). On a Windows Strix Halo the cache comes from the graphics memory; on the 890M under Linux the GTT is the system RAM, so it does not apply.
- Turning the file tier's Linux defaults off while every expert is resident (994029b02), and the file tier's re-check (0a0e4463e). The 890M's configuration does not take that path.
- The AVX-512 rows and tools of the CPU experts, STRATA_MANIFEST, STRATA_PF_ALLOC_TRACE, and the token-forcing tools (force_check.py).

The decode arithmetic is unchanged; the prefill arithmetic differs only where the down rows are FP16, on an integrated GPU on the HIP backend. CTest passes 165 of 167; the two that fail (expert_parity, pool_test) need a Strata-format pack this PC does not have. The 1,173 serve tests and the 458 tools tests pass.

## Integration through Strata 0.1.57

Of the 205 upstream Strata commits from 0.2.10 to 0.2.11 (engine version 0.1.57, 2026-11-05), the ones that touch the engine, serve and setup layers came into XeStrata-890M. As last time, Strata's commits were applied with `patch -F3` and the hunks that missed were placed by hand. The list is `.upstream-0157.md` (the repository root, outside git).
Most of upstream's changes in this version are the defaults of NVIDIA cards (the K-quant MMQ kernels, 32768-token chunks, the FP16 weight cache, the CPU / PCIe share), the defaults of Linux gfx12 cards (the R9700), the all-cards split engine and the layer split, the Strix Halo on Windows, Metal, and the app, the Terminal and Control: none of them applies to this fork.

What came in:

- setup: the seven Qwen3.8-Flash-Next sets Unsloth re-uploaded on 2026-11-04 (UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS-v31; revision d9620119, with their SHA-256 and size pins; UD-IQ1_S, which does not load, is refused) are in the catalog. In this fork they are marked experimental, and none of them was run on the 890M. On an integrated GPU a set whose experts fit the RAM takes no RAM budget (uma_holds_experts); on the 890M the host USM settings (xe0.2.10-2's uma_host_cache) are then written as before.
- engine: the gate/up and down type pairs of those seven sets (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_0, IQ3_XXS and IQ4_XS with Q2_0, IQ4_NL, Q5_0 and Q8_0: 28 pairs) are native_expert_parity tests in CTest, and all 28 pass on the 890M. When the synthetic weights are quantized, the types that need an importance matrix (IQ2_XXS, IQ2_XS, IQ1_M) get a flat one (without it ggml aborts). The GPU limit of a Q5_0 down projection is tightened to 1.8e-2. Upstream changed the Q5_0 dot product to take its -16 term from the sum of the quantized activations; this fork has had that form since it ported d652cd6.
- setup: a shard with a pinned SHA-256 is hashed before it is marked whole (upstream #4088). `quant_formats --hf` takes a file's size from the tree listing (#5075). tools/strata_bench.py redacts the key as a whole word (#4484). tools/stream_ownership_probe.py came in.
- serve: with replicas (the same model loaded twice) a request owns its pipe until its exchange is over (#2892: a reply could go to another request). With `--batch`, every frame and the end of an exchange belong to one request on one engine process (#4451), and vram() and session_file() take the control lines in the same order as a request. A streaming client that stops reading no longer holds the engine's turn (#4271, `STRATA_STREAM_WRITE_TIMEOUT_S`, default 60 s). Console output goes through a bounded queue (#4479; `STRATA_BLOCKING_CONSOLE=1` brings the old way back). A request waiting for the control lines does not miss a wake-up (#4738), a failed engine start no longer crashes when another thread closed the process (#4792), a refused batch admission is an error row, and engine output with a byte that is not UTF-8 is read (#5044). A request that ended without its end event ends the engine only if it is still the process that request ran on and nobody has the turn, and "the next request restarts it" is said only where the engine was really ended (#3961). ConvCacheLog.poll runs under a lock (#3443). A branching follow-up of a long chat goes to the slot of its chat (#2518). A streamed tool argument that lists the closing tags is held while a closing tag is arriving (#5040). The text that refuses a port below 1024 names the reason on Linux and macOS.
- serve, security: Pillow 13.0.0 (GHSA-78g4-xqwv-q3g8, a memory-write bug in the JPEG 2000 decoder), and the pictures opened are limited to JPEG, PNG, GIF, BMP, WEBP, TIFF and AVIF. requirements.txt carries the same pin. The rpm and Podman use Fedora's python3-pillow.
- web: `/?q=` fills in the question and focuses the box, and sends nothing until Send is pressed (#4221).

Not taken:

- The probe that refuses a chunk above 16384 tokens at the start on a Strix Halo. It is written with the HIP runtime's API; the 890M's setup writes 2048-token chunks, and the engine sizes the cache from MemAvailable.
- The disk-room check of the low-RAM mode's copy. This fork's low-RAM mode copies into RAM, not into the packs folder.
- The per-slot DFlash2 drafts of `--batch`, the rule that a DFlash2 chosen by name keeps the number of requests, and the layer split's start retry: this fork has none of those paths.
- The gfx12 prompt staging ring and the NVIDIA and gfx12 defaults: this fork's prefill is its own WMMA path.

The engine's decode and prefill paths are unchanged (the only engine change is the parity test). CTest passes 162 of 164; the two that fail (expert_parity, pool_test) need a Strata-format pack this PC does not have. The 1,113 serve tests and the 454 tools tests pass.

## Integration through Strata 0.1.56

Of the 708 upstream Strata commits from 0.2.9 to 0.2.10 (engine version 0.1.56, 2026-11-02), the ones that touch the engine, serve and setup layers come into XeStrata-890M. Upstream XeStrata's (MistVVK/XeStrata) main stops at 2026-10-30 and has not taken 0.2.10, so, as before, Strata's commits were applied with `patch -F3` and the shifted hunks placed by hand. The list is `.upstream-0156.md` (the repository root, outside git).
Most of upstream's changes in this span are the DFlash2 drafter (99 commits), the all-cards split engine (one model over several cards on Linux), DeepSeek's ISTA-DAS Coder, DeepSeek pictures on a Mac, 128K on 8 GB discrete cards, the gfx12 and CUDA kernel defaults, Metal, Windows, and the app, Terminal and Control: none applies to this fork.

What came in:

- engine: the repeat, frequency and presence penalties count only the tokens the answer has written. The numbers or a quoted earlier answer in the prompt are no longer penalised for being there; `STRATA_PENALTY_PROMPT=1` brings the old window back (the last `penalty_last_n` tokens of prompt and answer) (upstream #4590, penalty_window_test).
- engine: a request commits only the rows it can emit, so a request stopped by `--max-tokens` or EOS leaves no rows it could not emit in the cache and the saved conversation matches what the client got (upstream #4677; upstream made it the default on HIP only, this fork on every backend; `STRATA_SERVE_STOP_BOUND=0` turns it off).
- engine: after a fatal GPU error (a memory access fault, a lost device) the engine prints `ERR fatal GPU error: ...` and ends itself; the server answers the request with a 503 and starts the engine again on the next request, and stops restarting at the third death in ten minutes (upstream #4350). Upstream reads CUDA's sticky error; SYCL has none, so the text of the error the failed call returned is read. `STRATA_INJECT_FATAL=N` is the test hook.
- engine: before the PLE table is locked in RAM, the memlock soft limit is raised to the hard limit, and when that is still short the message says how much may be locked and what to set (upstream #4671). When the expert arena's RAM is still short after the wait, this lock is given back to free RAM (upstream #4846).
- engine: a projection a pack keeps in BF16 (layer 0's attn_gate of Heretic v2 IQ4_NL) is served as Q8_0 like the other layers (upstream #4741). `--vram-elastic` on a runtime without virtual memory starts with the cache as one block.
- serve: Anthropic's tool search on `/v1/messages` (`defer_loading` tools, `tool_reference`) is supported, and a call for an undeclared name comes back as a `tool_use`. A tool the conversation already called counts as declared on the Anthropic and Responses routes too, and a name written as `tools.write`, `functions.write` or `default_api.write` reads as `write`. A call's closing tag ends a value only when no prose and further closing tags follow (a value that lists closing tags inside a file is no longer cut).
- serve: a context overflow on `/v1/messages` starts with Anthropic's own wording. Files are closed after reading, which removes the `ResourceWarning` lines.
- setup: a download that cannot reach its server says how to set a proxy. The finish marks of a read-only model folder go into Strata's own folder.
- web: the speed cards show the run's average when no request runs.

Not taken:

- The DFlash2 drafter (upstream 0.2.10's default drafter) was ported after this integration, as a job of its own ("The DFlash2 drafter's port" below).
- The 12- and 16-row prompt lookup windows (`--lookup-max-t`): ported to this fork and measured on the 890M, they were not faster, so they are not taken (2026-11-06). The three file rewrites (greedy, two interleaved rounds) decoded 47.4 / 45.6 tokens/s with 8 rows, 46.4 / 44.8 with 12 and 31.8 / 47.1 with 16; 16's first round was slow by the window graphs it built with no VRAM free. In the six chats the drafts offered in the long windows were almost never accepted. A window past 8 rows has twice the kernels, more than HIP's kernel-argument buffers hold, so its launch and the host's wait end up waiting for each other: a port needs the launch on a thread of its own.
- The series that drops the arena to the `--mmap-experts` form when RAM is short: the 890M's setup chooses `--mmap-experts` from the start.
- The stop that arrives at the ready file (this fork's serve has no ready file) and Qwen's on-demand picture reader (this fork's serve lacks its base).

The decode arithmetic is unchanged, so only the greedy answers of the six chats were checked against the installed engine: the same.

## Integration through Strata 0.1.55

Of the 169 upstream Strata commits from 0.2.8 to 0.2.9 (engine version 0.1.55, 2026-10-31), the ones that touch the engine, serve and setup layers come into XeStrata-890M (Issue #76). Upstream XeStrata (MistVVK/XeStrata) has not taken 0.2.9 yet, so Strata's commits were applied 3-way and the shifted hunks placed by hand.
Most of upstream's changes in this span are Metal, the CUDA engines of DeepSeek and Qwen3.6, the CUDA tensor-core and gfx12 GDN, `--batch`'s co-reads and research switches, replicas, Windows, the app and Terminal, and upstream's own sycl/: none applies to this fork.

What came in:

- serve: a tool the conversation already called counts as declared, so a call to it comes back as a tool call, not raw text; a call written inside a code fence or an indented code block is not run.
- setup: a child's non-UTF-8 output no longer stops it (`errors="replace"`).
- prefill: `STRATA_PREFILL_TIMING=1` splits the hyper-connection read into down+silu, up, inject and mix (a 15K-token prompt's 10.6% became 0.1 + 3.1 + 2.9 + 0.7 + 3.4%).

Not taken yet: the CUDA hyper-connection read v3 (more rows a warp for 5-8-token windows; here it would mean more rows a sub-group in fused_gr.cpp, but the 890M's windows are 3-4 rows, so few windows would gain).
The engine's arithmetic is unchanged, so no before/after speed comparison was run.

## Integration through Strata 0.1.54

Of the 70 commits from upstream Strata 0.2.7.1 to 0.2.8 (the engine's version is 0.1.54), those that touch the engine, serve and setup are carried into XeStrata-890M (Issue #56).
The 13 commits upstream XeStrata (MistVVK/XeStrata) integrated in SYCL form on 2026-10-30 were applied three-way.
Most of upstream's changes in this span are its own `sycl/` port (Battlemage's prompt attention, the pipelined pair of Arc cards), DeepSeek, the app and Terminal, and the Mac, none of which this fork has.

Carried over:

- Engine: the RAM the expert arena needs is waited for up to 20 s before the load. A PLE table the residency policy locked in RAM gives its lock back when the lock is what leaves the automatic conversation cache too little room. Parking an idle batch slot no longer drops the main session's copy with the shared root checkpoint. A CPU without AVX-512 is told that the pack folder without `native_experts.txt`, not the CPU, is what stops the engine.
- serve: tool-call recovery (`tool_call_recovery`) is on by default, `"tool_call_recovery": false` turns it off. Damaged arguments, a stray closing think tag and a missing `</function>` no longer cost the call, and a value that quotes a whole call or repeats a parameter name is read as part of the value.
- setup: when the BIOS gives a big carve-out to an APU this run does not use, setup says what RAM the OS loses and how to change it.

Not carried over:

- upstream's `sycl/` changes (the lane-cell prompt attention, the query batch, the pipelined default of two Battlemage cards): this fork's engine is other code.
- Verify and batch windows of 16 rows as the HIP default: it only matters beyond 8 slots in a `--batch` group.
- The automatic expert cache pricing the allocations after the load: this fork's config names `--expert-cache`, and XeStrata has no such warning.
- The route prior default: this fork never took 0.2.7's automatic 1.5, so only the reason upstream took its default back is in the documents.
- Stop ids limited to one-token end markers: the fork's `stop_token_ids` already does that. The wait for an engine an earlier run left behind depends on `strata_control/procs.py`, so only the engine-side wait went in.
- DeepSeek, the app, Terminal and Control, the Mac, the DGX Spark, the defaults of two GPUs.

Checked: the free build, CTest (passes except the two tests that need a pack), the serve Python tests (852, 12 skipped), and the decode before and after on the 890M (the abliterated IQ2_XS, greedy, three interleaved rounds: 31.42, 31.47 and 31.43 tok/s before, 31.07, 31.41 and 30.38 tok/s after, the same answers).
The contrib-llvm build, the Windows cross build and other GPUs are unverified.

### Changes once set aside for a measured difference within the noise (Issue #57)

From 2026-10-31 a change is no longer rejected or left opt-in only because its measured difference on the 890M was within the noise: one that is faster by its logic goes in by default as long as the answers are the same and it is not clearly slower.
Under that rule `STRATA_SPEC_COST` became the default of the integrated GPU on the HIP backend (the speculative decoding item above), the 16-bit reads of the weights carry the non-temporal hint in the AMD device compile (the weights are read once a window, so the cache keeps the activations and the grids), and the 16-row MMQ kernel of the prefill loads the weights' raw words one step ahead (IQ2_XS at 16 rows 594 -> 575 us in the kernel bench, bit-identical).
Two rows a sub-group for the dense GEMV at five columns or more did not go in: it equals the current default (the IQ4_XS local-memory kernel) and is 10% slower on the 8-column ssm_out.
The 890M's decode (the abliterated IQ2_XS, greedy, three interleaved rounds) was 31.88, 29.40 and 28.47 tok/s after the sync and 31.90, 30.79 and 31.71 tok/s after the review, with the same answers; a 15K-token prompt read 314.3, 313.8 and 311.3 -> 314.9, 314.4 and 314.5 tok/s, the same.

### Upstream XeStrata's opt-in speed ports (Issue #58)

The opt-in speed changes upstream XeStrata carried in SYCL form with Strata 0.2.7 came in under Issue #57's rule.
The conversation cache's background copies (`STRATA_CKPT_ASYNC`, `STRATA_PARK_ASYNC`, `STRATA_CKPT_GATHER`) are the default of `--serve` on an integrated GPU, and the dense weights' dequantization on a side stream (`STRATA_DEQUANT_SIDE`) is the default of the integrated GPU on the HIP backend (a 15K-token prompt read 314.1, 305.8 and 310.8 -> 311.1, 308.1 and 308.6 tok/s, the same answers).
`STRATA_SWIGLU_QUANT` (swiglu and the int8 quantization in one kernel) reads a 15K-token prompt 11% slower on the 890M, and `STRATA_PREFILL_WARM` (the per-layer walk warming the experts' pages) has nothing to warm on the 890M, whose experts are in RAM, so both stay opt-in ([DETAILS](DETAILS.md)).
The 890M's decode (the abliterated IQ2_XS, greedy, three interleaved rounds) was 31.52, 30.87 and 31.66 tok/s before and 31.62, 30.73 and 30.41 tok/s with the new defaults, with the same answers.

### Layer-major prefill and the chunk size, the attentions' work-group bound (Issues #59, #63)

The layer-major prefill upstream XeStrata ported to SYCL (`STRATA_PREFILL_LAYER_MAJOR=1`: a super-chunk read layer by layer, so the experts' transfers shrink by the number of chunks and the routed rows are multiplied in groups) did not go in. On the 890M the phase that is the transfer (gather) is 0.9% of a 15K-token prompt's GPU time and the copy wait is 0, so fewer transfers gain nothing; the gain is in the rows an expert product holds a launch, and `--prefill 8192` gives the same (283-294 -> 324 tok/s in the first round). With 62 GiB of RAM the second round went to swap and 71 tok/s, layer-major places residual rows and group buffers of the same size, and its sum order changes the answers, so the chunk stays at 2,048 ([DETAILS](DETAILS.md#amd-apus)).
MarchRaBBiT/XeStrata's change that passes the RDNA matrix attentions a work-group bound to cut their register spills (dd9c2a66a) has nothing to change here: `STRATA_AMD_REQD_WG` of 2026-10-14 gives this fork's kernels the same bound, and on gfx1150 WmmaKernel<256,12,4> takes 236 VGPRs with no spill and PromptAttnMma 216-236 with none. Adding it leaves the ISA the same.

### Serve fixes from other forks (Issue #66)

Ben1078/Strata's 8b90ab807 came in: with `"effort_position": "end"` a request's final user message that holds nothing but a `<system-reminder>` moves into the system turn right before the answer, and the next turn reuses the conversation's checkpoint ([DETAILS](DETAILS.md#using-it)).
shoftee/Strata's 2feece509 came in as well: a stop closes the listening socket first, writes the engine STOP before QUIT so it finishes its request, and joins the handler threads last (a busy stop 20 s -> about 1 s in shoftee's measurement). A write to a closed pipe (ValueError) counts as the engine's end too.
Ben1078's e8e0cdc40 (a metadata-only GGUF shard) was already in this fork's gguf_reader.hpp.

### Memory sizing on an integrated GPU and the expert source's bounds (Issue #67)

Three changes of shoftee/Strata came in: the expert cache is sized from `MemAvailable`, not from the figure clamped by the cgroup's cap (48defc12e: the cache's pages are not charged to the cgroup; a cache in host USM, though, is the process's pages and is charged, so since 2026-11-19 it is sized within the cgroup's cap); with `--conversation-cache-mib N` on an integrated GPU's `--serve` the auto expert cache's reserve grows by N (ff5809230); and ArenaExpertSource's prefetch, release and pinned check the layer's upper bound (f6094ff1e: 172K-190K prompts read past the table and stopped the engine). The fatal-signal backtrace did not come in.
Ben1078's bd0e37bb4 (mlock of the HIP expert arena) did not come in: the mapped experts are page cache, not something mlock applies to. The expert cache in host USM is the process's own pages, which the driver does not pin and which could go to swap, so the engine later came to lock that cache itself with `mlock` ([Integration through Strata 0.1.59](#integration-through-strata-0159-the-qwen-4-shapes)).

### Separate cost tables for the lookup and MTP windows, the O_DIRECT fallback (Issue #64)

htbmixbox/Strata-890M's ba96856d1 came in. The speculative decoding's DraftPolicy kept one EMA of the round times of the lookup (prompt-lookup, suffix) windows and the MTP windows, but a lookup window runs no draft layer, so the two differ in cost at the same width and each priced the other's rounds. With `STRATA_SPEC_SOURCE_COST` the lookup windows' times go into a table of their own (per context bucket), and the choice of a lookup window reads that table. A width not measured keeps the shared guess, and the gated path (defer_cost / apply_costs) keeps the shared table. On by default on the integrated GPU on the HIP backend; `STRATA_SPEC_SOURCE_COST=0` goes back to one table.
The 890M's decode (the abliterated IQ2_XS, greedy, three interleaved rounds) was 31.53, 30.38 and 26.66 tok/s before, 30.93, 30.02 and 31.78 tok/s with the new default and 28.86, 30.14 and 28.37 tok/s with `STRATA_SPEC_SOURCE_COST=0`, with the same answers; single requests show thermal dips, and the rounds' differences are within the noise.
The same fork's d3ed6bb4a came in too: on a file system that refuses `O_DIRECT`, DirectFile opens the file again through the page cache ([DETAILS](DETAILS.md#troubleshooting)).

### The file tier with every expert cached, the streamed walk's floor, where a decode's time goes (Issues #69, #71, #72)

01xjw/Strata's 735a40ec3 came in: when every expert is in the GPU cache once it is filled, the io prefetch (and the decode gate) the Linux defaults turned on go off and the routing-aware prefetch (a router product a layer on the CPU) does not start ([DETAILS](DETAILS.md#amd-apus)). The 890M's decode (the abliterated IQ2_XS, greedy, three interleaved rounds) was 31.65, 31.71 and 31.65 tok/s before and 32.35, 32.29 and 30.64 tok/s after (one request of the third round dipped with the heat), with the same answers. The same issue's STRATA_MMAP_PREFETCH (a read-ahead of the experts the CPU pool computes) did not come in, since the CPU computes no expert in this setup; the parallel profile fill at start-up (chenyb999's STRATA_FILL_THREADS) is about the start-up time and is not measured yet.
Of Indigoshores/Strata's (Strix Halo) ideas, the streamed walk from 16 tokens can be tried with `STRATA_STREAM_ALL_MIN` (the default stays 2048): a 523-token prompt read in 1,844 ms either way, so there is nothing to gain. Tiles of three heights exist here already, as the MMQ's choice of kernel by the row count; the PLE prefetch does not apply, since this fork pins the table in RAM.
Where a decode's time goes (`STRATA_DECODE_TIMING=1`, six chats): of a window's 74-87 ms, 61-71 ms wait for the GPU, 5-7 ms are the draft, and the per-layer host work is under 0.2 ms. A decode is one graph a window, so the persistent launches of unimatrix099 and ryan4yin, which assume HIP kernels launched one by one, do not apply.

### The start-up profile fill on several threads (Issue #74)

chenyb999-zhcn/Strata's 0c16171ce came in: the pairs are admitted in order on one thread, and the blobs' reads and copies into the cache run on disjoint slots from 8 threads (`STRATA_FILL_THREADS`; 0 or 1 = one thread) ([DETAILS](DETAILS.md)). On the 890M (the abliterated IQ2_XS, 24,576 experts, about 35 GB) the fill went from 28.0, 25.9 and 15.7 s to 13.2, 13.4 and 12.5 s and the time to ready from 52, 63 and 42 s to 42, 43 and 37 s, with the same decode and answers. The copy is still the SYCL queue's synchronous memcpy, so eight threads reach only 2.6-2.8 GB/s; a CPU memcpy into a host USM cache (the GPU has not touched those slots yet at start-up) is the next candidate.

### The start-up fill with the CPU's memcpy (Issue #75)

`STRATA_FILL_HOST_COPY=1` (opt-in) makes the start-up fill write a host USM cache's slots with the CPU's memcpy. On the 890M it took the same 12.4 s (2.85 GB/s) as the SYCL queue's copies, and the time to ready was the same too (43, 37 and 38 s against 43, 36 and 37 s): the limit is the reads of the mapped files, not the copies. The answers are the same.

## Integration through Strata 0.1.53

Of the 796 commits from upstream Strata 0.2.3.1 to 0.2.7.1 (the engine's version is 0.1.53), the 596 that touch the engine, serve, setup and tools layers were looked at, and the changes of 33 commits are carried into XeStrata-890M (Issue #49).
Most of upstream's changes in this span are for the DeepSeek engine, Metal, the DGX Spark and NVIDIA's kernels, which this fork does not have.

The main things carried over:

- serve: when a call for a tool the request did not declare comes back as text, its name is added to the reply as `strata_rejected_tool_calls` and counted in `/metrics/prometheus`. A namespaced tool is also read as `namespace=member`, `namespace_member`, the bare `member` and with every `__` collapsed to `_`.
  `--host ::` listens on IPv6, `/v1/responses` reads `max_output_tokens` 0 and -1 as no cap and carries `timings`, and `repair_latex_escapes` repairs JSON broken by LaTeX escapes before it is checked.
  Chat Completions tool results are put back in call order, a request without messages is a 400, and an image encoder that cannot start gives a 503.
- engine: the n-gram table is kept in RAM when the RAM holds the table, the expert arena and 8 GiB more (`STRATA_PLE_AUTO_RAM=0` turns it off; the 890M's 62 GiB does not qualify).
  A failed direct PLE read no longer leaves the next ticket waiting for ever, and the table is protected when several threads use it.
  `STRATA_RAM_ADAPT` swaps up to four pairs a layer and copies an expert out of its stage buffer instead of reading the file; `--adapt-decay` takes 0 to 1 only; the retained K/V of a restored conversation is never used to park another one.
- setup and tools: cmake and ninja come from the venv first and an old cmake is not used; a build folder configured with another generator is configured afresh.
  A download falls back to the published size when the length cannot be read and says so when no data arrives for two minutes; the pip record remembers which OS wrote it. gguf_reader bounds its header reads, and calibrate goes on when an engine dies during a measurement.

Not carried over:

- The DeepSeek engine (src/dsv41, trellis), Metal and the Mac, the DGX Spark (the arm64 CUDA build and the sm_121 table), NVIDIA's kernels and defaults (the sm_80, sm_89 and sm_120 tables, MMVQ-IL, the fused prompt, qsa_select), the two-card layer-major prefill and pipelined batch, the gfx12 (R9700) defaults, the Windows gfx1151 defaults.
- setup and serve changes that depend on upstream's product layers (app, Terminal, Control, packaging, docker).
- The conversation-cache changes that depend on CUDA copy streams (HIP has none), telling a checkpoint copy's failure by a sticky error, KVA's capture and oracle modes, and upstream's browser tests (tools/webtest).
  The QFUSE commit fix and the q8_1 division fix do not apply: the fork's windows self-commit and all its divisions are IEEE.

Deferred at the sync and carried over on 2026-10-29 in Issues #50 to #55: the DGX Spark setup values (`--mtp-hnorm stream` as the integrated GPU's default), KVA (`STRATA_KVA`), the SPEC_PROB proposal law with the window-invariant CPU rows (#3416), the AVX-512 gather rows and exact rows, the slot park, the checkpoint failure handling and the window graph eviction, and the rework of the web page (history, languages, KaTeX, previews, Load / Unload, MCP pictures).
Checked after the ports: the free build, CTest (passes but for the two tests that need a pack), the serve Python tests, and the decode before and after on the 890M (abliterated IQ2_XS, greedy, three interleaved rounds: 31.91, 31.88 and 31.65 tok/s before the sync, 31.90, 31.88 and 31.97 after it, 30.45, 31.91 and 31.95 after the ports, the same answers). The defaults change neither the speed nor the answers; what is faster is `--mtp-hnorm stream`, now setup's default (+5%), and the opt-in `STRATA_KVA=1` (a 15K-token prompt reads 18% faster).

Checked: the free build, CTest (passes but for the two tests that need a pack), the serve and tools Python tests, and the decode before and after on the 890M (abliterated IQ2_XS, greedy, three interleaved rounds: 30.93 and 31.46 tok/s before, 31.79, 31.46 and 31.44 after, same answers).
The contrib-llvm build, the Windows cross build and other GPUs are unverified.

## Integration through Strata 0.1.48.1

Of the 1,116 commits from upstream Strata 0.1.45 to 0.2.3.1 (`7ddc17a3`; the engine's version is 0.1.48.1), the changes to the engine, serve, setup and tools are carried into XeStrata-890M.
Upstream's 0.2 added the app, the Terminal and the Control layer around the engine; the engine is one part of it.

The main ones:

- Speculative decoding: the cost-aware MTP window, `STRATA_SPEC_COST`. From each draft's probability it computes the expected tokens of every window width and divides by the measured acceptance and the round's time.
  On the 890M (6 chats, the abliterated file, 28 W, `--spec 6`, greedy, 3 interleaved rounds, 2026-10-23) the medians of 3 rounds were 30.9 tok/s with the default (`STRATA_SPEC_CUM`) and 31.5 tok/s with `STRATA_SPEC_COST=1`, within the noise; since the rule stops drafting the widths its cost table says would lose, it became the default of the integrated GPU on the HIP backend on 2026-10-31 (Issue #57; `STRATA_SPEC_COST=0` restores the `STRATA_SPEC_CUM` rule; elsewhere it stays opt-in).
  The speculative loop's start rule is named `spec_loop_runs()`, and `STRATA_SPEC_ADAPT_EVERY` / `STRATA_SPEC_ADAPT_WARM` (opt-in) swap the adaptive tier more often at the start of a run.
  The measurement switches `STRATA_SPEC_TRACE`, `STRATA_SPEC_T_CYCLE`, `STRATA_ROUTE_STATS`, `STRATA_SPEC_WATCH` and `STRATA_BATCH_TELEMETRY` are off by default.
- serve: after non-finite logits in a window that reads the prompt's tail, the next request reads its whole prompt through the batched path (#3465).
  A request whose prompt fits but prompt + max_tokens does not gets max_tokens shortened to the room left instead of a 400 (the default; `--no-fit-max-tokens` keeps the 400).
  The conversation cache is sized from the free RAM (#3493). Serving without an API key is a warning, not a refusal; `/v1/v1/messages` is read as the real path.
  One definition of tok/s; Anthropic usage reports cache_creation_input_tokens; llama-server's thinking_budget_tokens is honoured.
  Drifted tool-call openers, aliases and wrapper boundaries (#3441, #3075, PR #3556); the image-token limit has a default; a failed picture-reader start carries its stderr tail and exit status.
  An engine program that cannot start is a 503, and a finite RLIMIT_RTTIME is warned about (#3238). Four web-page fixes.
- The CPU pool: the default worker count comes from the physical cores, the host's socket, the cgroup CPU quota and the measured cap of 32 (pool_plan.hpp).
  `--pool-cores` (`STRATA_POOL_CORES`, the config's "pool_cores") names the logical processors the workers take, and the start-up line says where they run. The engine's long-lived threads carry names.
- setup and tools: model files come over 16 connections in pieces, every file setup downloads has a fixed SHA-256 and size, and a pinned version that is gone from Hugging Face stops the download (`STRATA_ALLOW_UNPINNED=1` is the opt-out).
  A file with a wrong SHA-256 is repaired piece by piece, and a file of the user's own (`--gguf-dir`) is never deleted. iq_pack continues an interrupted write at the next layer, `--ple-io ram` is chosen on an SSD too when the RAM has room, and the MTP fetch shows progress and retries.

Not taken:

- Upstream's new product layer: the app (apps/), the Terminal and Control (strata_cli/, strata_control/), packaging, Docker, integrations, with their tests and documents. XeStrata has its own setup, serve and deb/rpm packages.
  The serve and setup changes that depend on them (the TLS certificate check, user_args, engine packages, lifeline, cloudflared) are not taken either.
- The choice among several GPUs (gpu_roles, an integrated GPU never the last stage, hip_auto_devices): XeStrata's serve numbers the cards its own way, and this machine has one GPU.
- Gyro (the APR trellis formats TQ2_T, TQK6 and TQK7 and the Hadamard rotation): a large port of CPU and GPU kernels and the pack, with no gain for this fork's goal (IQ2_XS decode).
- The DFlash2 drafter (CUDA kernels and weights; upstream's auto keeps MTP too).
- The Linux file tier (zero-copy, io prefetch, the drive probe, the prefill planner) and the NUMA split of the pool: on this machine every expert is in RAM and there is one socket, so neither can be measured.
- NVIDIA's per-generation kernels (Volta, Pascal, the sm_120 and sm_86 defaults), NVFP4, Metal, upstream's sycl/, Windows packaging.
- HIP-specific work XeStrata has no counterpart for: hipBLASLt tables, HIP virtual memory, the hipBLAS warm-up, the gfx12 and integrated-GPU WMMA defaults (this fork's own kernels are the default), the 8-bit hyper-connection (this fork's `STRATA_HC_Q8` already does it).
  Opening the queues in a fixed order is unmeasured.

Checked: the free build, the C++ tests that changed (spec_start, draft_policy, suffix_drafter, pool_plan, pool_cores, conversation_memory, batch_telemetry), the Python tests of serve and tools, and the CPU build of the picture reader (strata-vision).
The contrib-llvm build, the Windows cross build and other GPUs are unverified.

## Integration through Strata 0.2.20

The changes of upstream Strata v0.2.8 through v0.2.20 (`a34979fc94f3d126b9bb8210f4ad311345688b52`) are integrated.

- DFlash2 drafting and MTP are measured at startup and selected automatically. The conversation cache, long-context processing, setup and serve are also updated.
- XeStrata adds Edge0's latent MoE and NVFP4 and MXFP4, weight streaming for small cards, and per-layer weights for image LoRA. The D/U quantization format is chosen from the available slots.
- Serve handles tool-call closing tags, code fences, namespaces and Anthropic tool search. It also fixes request stopping, cleanup after errors and CPU fallback when the image reader cannot run.
- Setup and tools retry the download range probe and verify pinned files by hash. They check free space at the pack's destination and read GGUF integer tensors.
- The engine returns freed RAM when evicting conversation cache entries and fixes the shared expert arena and PLE locking. Batch sampling, drafting windows and long contexts gain support as well.
- XeStrata's shared parts add trellis-coded K/V, fixed-point products, per-layer VRAM budgets and streaming, XeFlash shared-KV multi-query decode, register-only subgroup Walsh-Hadamard transforms, wave-occupancy-driven `native_mmvq`/`iq_gemv` row selection, 64-row adaptive Copy+Hybrid speculation, and 3-vendor `--spill-scan` / GPU failsafe (`--clear-hang`). The DeltaNet chunk scan is selected with `XESTRATA_GDN_CHUNKED=1`.
- Upstream's app, terminal, Mac and Metal are outside XeStrata's targets and are not taken. Its CUDA and HIP kernels are not carried over as they stand: shared SYCL parts are used instead.

Edge0-120B-NVFP4 prefill / decode (tok/s). Small configurations use a VRAM limit. “Before” marks a measurement before the temporary-region change. The RX equivalent to 8192 MiB uses serve with matching cache sizes before and after; the others use the CLI.
When conditions permit, the CLI prepares the draft head just before decode and uses its space for prompt scratch until then. Serve releases the head’s physical memory only for prefill and restores it afterwards, leaving room for a larger prompt chunk.

| GPU | Configuration | 1K: D/U, prefill / decode | 32K: D/U, prefill / decode |
| --- | --- | --- | --- |
| B70 | Resident | Q8_0, 944.66 / 54.97 | Q8_0, 1525.93 / 56.85 (before) |
| B70 | 9700 MiB | Q4_0, 593.93 / 31.94 | Q4_0, 641.76 / 27.51 |
| B70 | 7700 MiB | Q4_0, 618.95 / 15.36 (before) | Q4_0, 608.19 / 15.92 (before) |
| RTX 4070 | Resident | Q4_0, 239.26 / 46.36 | Q4_0, 1181.88 / 46.93 (before) |
| RTX 4070 | 8192 MiB | Q4_0, 215.98 / 35.21 | Q4_0, 219.31 / 20.86 |
| RTX 4070 | 6144 MiB | Q4_0, 200.77 / 6.48 (before) | Q4_0, 119.46 / 6.88 (before) |
| RX 9060 XT | Resident | Q8_0, 520.39 / 38.39 (before) | Q8_0, 914.24 / 42.56 (before) |
| RX 9060 XT | Equivalent to 8192 MiB | Q4_0, 432.5 / 29.1 | Q4_0, 436.6 / 26.7 |
| RX 9060 XT | Equivalent to 6144 MiB | Q4_0, 186.00 / 18.74 (before) | Q4_0, 182.43 / 19.38 (before) |

The answers differ between resident Q8_0 and the small configurations' Q4_0 because their D/U formats differ.

A correction to round the integer product's scales to nearest on the B70 changed the answer md5s below. KL is the mean / maximum over the rows before the answers diverge.

| Model and context | Before → after (md5 prefix) | KL mean / maximum | Rows compared |
| --- | --- | --- | --- |
| Ornith-1.5 1K | bb6bcf6a → 0d11bf5f | 0.00274 / 0.00813 | 10 |
| Ornith-1.5 32K | 05bae7b1 → 2d2230e0 | 0.0362 / 0.0708 | 3 |
| Qwen3.6-35B-A3B 1K | d10297b3 → 098361d3 | 0.0645 / 0.0645 | 1 |
| Qwen3.6-35B-A3B 32K | da7576c6 → 57c0f759 | 0.00827 / 0.0729 | 25 |
| llm-jp-4.1-32b-a3b-thinking 1K | ab799775 → 42eb1b00 | 0.00473 / 0.00965 | 7 |

## Integration through Strata 0.2.8

The changes of upstream Strata 0.2.7 to 0.2.8 (`870aedd9`) are carried into Xe.
Most of upstream's changes in this range are the app, the Terminal, the Mac, DGX Spark and DeepSeek V4.1-Flash (left for later work), which are not taken.

What is taken:

- Route prior (`XESTRATA_ROUTE_PRIOR`) is no longer on by default. In 0.2.7 XeStrata set it to 1.5 by itself on one GPU whose expert cache held less than 20% of the expert pairs; upstream took its default back because in long agent sessions it repeats itself and its results are weaker, and XeStrata made it opt-in again (`XESTRATA_ROUTE_PRIOR=1.5`). On a GPU with a small cache the decode is slower than in the previous version: in everyday use at a context of 262144, 20-30% on the RTX 4070 and 10-20% on the RX 9060 XT (whose cache holds 16% there). On a GPU with a small cache `XESTRATA_ROUTE_TAIL_SKIP=4` (opt-in, [details](DETAILS.md)), which keeps the text better than the route prior, makes everyday use write 13 to 42% faster than rank 7.
- Serve's tool calls: damaged arguments, a stray closing think tag and a missing `</function>` no longer cost the call; a value that quotes a whole call, or repeats an argument name, is read as part of the value. This repair (`tool_call_recovery`) is on by default; `"tool_call_recovery": false` turns it off.
- The conversation cache: parking an idle batch slot no longer drops the main session's copy and the shared prefix's checkpoint.
- The engine: it waits up to 20 s for the RAM the expert arena needs before it loads; under the PLE table's RAM policy (`XESTRATA_PLE_AUTO_RAM=1`) the pinned table is given back when it leaves the conversation cache too little RAM; a stop on a CPU without AVX-512 names the cause, a pack without `native_experts.txt`, not the CPU.
- Setup: an unused APU with a large BIOS carve-out is reported with the RAM the OS loses and how to fix it.

Compared with upstream v0.2.8 on the three makers' GPUs (IQ3_XXS: generate at 1K and 32K, serve at 32K, everyday use).
The B70 reads prompts 2.1 to 2.9 times and decodes 35 to 54% faster than upstream's `sycl/` port through generate; through serve, prompts 2.1 times and decode 65 to 66% faster. In everyday use the time to the first token, the prompt and the output are all faster.
The RTX 4070 reads prompts 17 to 74% and decodes 38 to 40% faster through generate; through serve, prompts 74 to 75% and decode 12 to 25% faster, and everyday use is faster in every measure.
The RX 9060 XT reads prompts 2.1 to 2.7 times and decodes 0 to 5% faster through generate; through serve, prompts 2.5 times and the greedy decode 18% faster. At temperature 0.7 the decode is 7% slower, because XeStrata writes a longer answer; through generate at 32K, on the same text, the two are level. In everyday use the time to the first token and the prompt are faster, and the output is 1 to 7% slower.

Not taken: DeepSeek V4.1-Flash, the app and the Terminal, the Mac, DGX Spark and upstream's `sycl/` items.
These are not taken either:

- HIP's default of verify and batch windows of up to 16 rows: it helps only batches of more than eight slots in one group under a layer split, and it is held.
- The prompt attention's lane cells and query batch: XeStrata's prompt attention is its own matrix kernel.
- The automatic expert cache allowing for what the load allocates after it: XeStrata has no warning for it, and it would only make the cache smaller.
- Setup recommending `--spec 2` for two Xe2 GPUs.

## Integration through Strata 0.2.7

The changes of upstream Strata 0.2.6 to 0.2.7 (`5e8a4cca`) are carried into Xe.
Most of upstream's changes in this range are DeepSeek V4.1-Flash (left for later work), the app, the Terminal, Docker and the Mac, which are not taken.

What is taken:

- The conversation cache: retained K/V is reused only for the conversation it was read for; an idle batch slot's decoded conversation is parked before an admission overwrites it; a checkpoint whose copy runs out of memory is skipped and the request goes on.
- Under `--serve`, when the link to the GPU probes below 12 GB/s, the conversation cache's copies move to background threads and VRAM stages (`XESTRATA_CKPT_ASYNC`, `XESTRATA_CKPT_GATHER`, `XESTRATA_PARK_ASYNC`; opt-in upstream). On the RTX 4070 (6.4 GB/s) a follow-up waits 201 ms instead of 226; on the B70 (28 GB/s) it is slower, so they stay off there.
- Route prior: `XESTRATA_ROUTE_PRIOR=1.5` turns it on (opt-in; it changes the answers). Upstream made it the default on NVIDIA cards of 13 GiB or less in 0.2.7, and XeStrata set it by itself on one GPU whose expert cache held less than 20% of the model's experts; in long agent sessions it repeats itself and its results are weaker, so in 0.2.8 upstream and XeStrata took it out of the defaults. The serve path decodes 6-77% faster on the RTX 4070 (15%) and 15-80% on the B70 limited to 12 GiB (11%), and 2-18% slower on the RX 9060 XT (25%).
- Serve: OpenAI `logprobs`, `top_logprobs` and `allowed_token_ids`; timings and `max_output_tokens` of 0 and -1 on `/v1/responses`; IPv6 bind addresses; tool results in the order of their calls; a call to an undeclared name named in the reply; Codex's namespace spellings; LaTeX-safe recovery of structured output (opt-in); 503 when the picture encoder cannot start; one final reply without tools at the MCP tool-round limit; MCP tool pictures (opt-in); split serving (prefill and decode on different GPUs, opt-in).
- The web page: the chat history redone (saved chats, edit and rewind, branches, sending while answering), nine languages (the browser's language by default), KaTeX math (opt-in, `third_party/main/katex/`), svg and html previews, Load and Unload buttons, wide windows, a Timeout badge for the queue.
- Setup and tools: the `--rope-scale` check, the published size when the download length cannot be probed, caps on the worker count and the picture encoder's threads, calibration dropping only a candidate whose engine died, bounded reads in `gguf_reader.py`, and NVIDIA GPUs older than Pascal told why they cannot be used.
- Engine fixes: no hang after a failed PLE read, no per-part allocations after the prefill's region cannot be had, the `--adapt-decay` range, `XESTRATA_TRACE` times, and the decode timing line's parts.
- Taken as opt-in (not faster on XeStrata's three makers' GPUs): the PLE table resident in RAM (`XESTRATA_PLE_AUTO_RAM=1`; on the B70 a 32K prompt no longer finished), the layer-major prefill (`XESTRATA_PREFILL_LAYER_MAJOR=1`), KVA (`XESTRATA_KVA=1`, changes the answers, [KVA](KVA.md)), the pipelined batch groups' `XESTRATA_PIPED_MTP` and `XESTRATA_PIPE_ADAPT_EVERY`, the `XESTRATA_RAM_ADAPT` change and GP100's `XESTRATA_DOWN_WS`.
- Chosen by a short measurement at start (0 or 1 fixes them): the way a prompt chunk's PLE rows go up (`XESTRATA_PLE_COMPACT`, `XESTRATA_PLE_COPY_STREAM`: 512 tokens landed both ways at the first start, the form 3% or more faster taken).
- Two NVIDIA cards run `--batch` in pipelined groups again (one serial group with `XESTRATA_BATCH_GROUPS_NV_SERIAL=1`).

Compared with upstream v0.2.7 on the three makers' GPUs (the B70 and the RTX 4070: generate for every type, and the IQ3_XXS serve path and everyday use; the RX 9060 XT: IQ3_XXS and Gyro-M).
On IQ3_XXS through generate, the B70 reads prompts 1.8 to 3.0 times and decodes 36 to 64% faster than upstream's `sycl/` port; on the other types at 32K, prompts 1.6 to 1.9 times and decode from 25% to 3.2 times faster (UD-Q4_K_XL's prompt was not measured right: the run came just after a start with the file out of the page cache).
The RTX 4070 reads IQ3_XXS prompts 16 to 74% and decodes 0 to 23% faster, and on the other types at 32K prompts 8 to 43% and decode 1 to 24% faster. The RX 9060 XT reads IQ3_XXS prompts 2.6 to 2.8 times and decodes 3 to 20% faster.
Through serve, prompts are read 1.8 to 2.9 times faster on the B70, 1.17 to 1.73 times on the RTX 4070 and 1.8 to 2.6 times on the RX 9060 XT. The serve decode is 33 to 64% faster on the B70, -4 to +12% on the RX 9060 XT and -14 to +41% on the RTX 4070 (the slower cells are one run each at temperature 0.7 and 32K). In everyday use (chat-ja, chat-en and the agent), all three GPUs are faster than upstream in the time to the first token, the prompt and the output.

Not taken: DeepSeek V4.1-Flash, the app and the Terminal, Docker, the Mac, upstream's `sycl/`,
gfx12's default decode miss split (`--pcie-frac 0.15`: prompts 4-30% slower on the RX 9060 XT, and XeStrata splits by the measured link),
the gated speculative proposal (`XESTRATA_SPEC_PROB`: its probabilistic acceptance was not taken in 0.1.40),
CUDA's per-architecture tables and fused kernels (the sm_80 and sm_89 MMVQ-IL tables, the wide hyper-connection read, the fused IQ prompt experts),
GP100's weight-stationary MMQ and 4-bit expert format (experimental and large), and the hipBLASLt and `XESTRATA_SH_STREAM` entries.

## Integration through Strata 0.2.6

The changes of upstream Strata 0.2.2 to 0.2.6 (`4b9e05a2`) are carried into Xe.
Most of upstream's changes in this range are for DeepSeek V4.1-Flash (left for later work), the app, the terminal and the Mac, and are not carried in.

What was carried in:

- serve: without `--conversation-cache-mib`, the conversation cache is sized from the free RAM (both Qwen3.8-Flash-Next and PlainModel). A chat request with no messages is a 400. A one-token reply gives no decode speed. The tool-call aliases and the edges of the wrappers follow upstream, and a fenced tool call left unclosed is read too. An image a tool returned wakes the parked image encoder. The image token limit has a default, and an image above it is refused.
- Web page: an API key rewritten there is used at once, even when the browser refuses to store it. Long words, wide tables and the model settings rows stay inside a narrow screen.
- setup: `--kv fp16` is taken. The record of the packages it installed keeps the OS that wrote it. Build tools in the virtualenv come first, and an old cmake counts as none. A download that gets no data for 2 minutes says so, with how far it got and what to do next.
- Speculative decoding: the cost-aware improvements to the `--spec-window auto` window (a cost table per context length, outlier rounds counted as a fraction, looking one or two drafts ahead before keeping a draft) are chosen with `XESTRATA_SPEC_COST`; PlainModel's speculative decoding uses the same part. At 1K it chose narrower windows and decoded 2.7% slower on the B70; from 4K up it chose the same windows as the plain rule on both the B70 and the RTX 4070 (Qwen3.8 and Qwen3.6, 2026-11-13; 0.2.6 measured 1.3 to 3.2% faster at 32K). The default (auto) turns it off below a 6K context (`=1` always, `=0` never).

What XeStrata changed on its side during this integration:

- What Qwen3.8-Flash-Next and PlainModel (GLM, Ornith, llm-jp, Qwen3.6) do alike is now one part both call: the option parsing, the DONE line, the expert tier's swap rules and its filling from the profile, the automatic interval when `--adapt-every` is not given, the PCIe split's measurement, the `--prefill auto` chunk choice, the prompt's candidates for experts on the CPU, and the MTP draft head over a vocabulary subset. llm-jp-4.1 does not shorten the swap interval by itself (it is slower when it does). A prompt chunk PlainModel picks from the VRAM tier is taken only when it is larger than 4096.
- PlainModel takes `--vram-elastic`, `--low-ram on|mmap`, `--kv int8` (not GLM), `--prefill-cpu-share`, `XESTRATA_RAM_ADAPT`, `--adapt-min-gain`, `XESTRATA_FETCH_THREADS` and `--spec-window` as well. GLM-5.3-Flash keeps the DSA latent in RAM and gives the freed VRAM to the experts (`--kv-ram`, on by default).
- The MTP draft head takes a 2-bit coarse product and a re-pick of the top 16 where that is faster on the GPU (both Qwen3.8-Flash-Next and PlainModel).
- `XESTRATA_DISK_SKIP_FROM` skips experts read from the SSD by rank (opt-in, from Project Maya's #109).
- The copies of the image layers streamed in go through a relay per slot and a multi-threaded memcpy.
- From 49152 tokens of context, the MTP draft head at 2 bits uses its coarse products only to pick the 16 candidates, and takes the draft probabilities from the 16 taken again (the coarse error of the other ~100,000 tokens lowered the probabilities, so the drafts stopped early at long contexts: the RTX 4070's 64K serve, first turn, 56.5 -> 71.7 tok/s). Shorter contexts keep the coarse values (the rest at a probability of 0 made the probabilities too high there: 5% slower on the RX 9060 XT at 32K).
- serve: with the conversation cache sized from the free RAM by default, every next turn of a chat parked the live conversation into RAM (the client drops the last reply's thinking from the history, so the turn read as a switch). The next turn of the same conversation no longer parks it; a switch to another conversation does, as before (both Qwen3.8-Flash-Next and PlainModel; 80 to 140 ms a turn off the wait on the B70, 120 to 370 ms on the RX 9060 XT).
- The three places that time paths at start-up to choose one no longer take the slower one on a noisy sample or short VRAM. The two forms of the DeltaNet recurrence are timed on the chunk's first 1024 tokens at most (for a 16384-token chunk the timing's copy did not fit in VRAM, which left the 5x slower form on: the RTX 4070's 32K serve prompt 1,687 -> 1,958 tok/s). The experts' products take FP16 only where it is 3% faster than int8. The hyper-connection read times its three forms in turn, three times.

Compared with upstream v0.2.6 on the three makers' GPUs (the B70: generate for IQ3_XXS, Q2_0, IQ2_XS, IQ3_S and UD-Q4_K_XL; the RTX 4070: the IQ3_XXS serve path; the RX 9060 XT: IQ3_XXS through generate and serve).
On IQ3_XXS through generate, the B70 reads prompts 1.8 to 2.7 times and decodes 24 to 48% faster than upstream's `sycl/` port; on the other types at 32K, prompts 1.7 to 2.5 times and decode from 12% to 2.9 times faster.
The RX 9060 XT reads prompts 2.1 to 2.8 times and decodes 8 to 10% faster.
Through serve, prompts are read 1.16 to 1.75 times faster on the RTX 4070 and 1.9 to 2.6 times on the RX 9060 XT. The serve decode is 0.2 to 52% faster on the RTX 4070 and 1 to 24% on the RX 9060 XT. In everyday use (chat-ja, chat-en and the agent), all three GPUs are faster than upstream in the time to the first token, the prompt and the output.

Not carried in: the DeepSeek V4.1-Flash support, the app and the terminal, the Mac, upstream's `sycl/`, the DFlash2 drafter,
the AVX-512 rows of the CPU i-quants (what reaches the main model is one IQ3 token only, on top of the DeepSeek CPU lane's set; there is no AVX-512 machine to measure them on),
the new trellis types (TQK5X, TQK4X and others: experimental, with no model released in them), the gfx1151 HIP experiments,
the start-up swaps of speculative decoding (upstream made them opt-in again), choosing the asynchronous tier by measurement (on XeStrata's tier, asynchronous was not faster in the RTX 4070's serve),
and the hipBLASLt tuning tables (XeStrata's AMD products go through oneMath's rocBLAS).

## Integration through Strata 0.2.2

The changes of upstream Strata 0.2.1.1 to 0.2.2 (`011c9e60`) are carried into Xe.
Most of upstream's changes in this range are for the app, the terminal, the Mac and upstream's `sycl/`, and are not carried in (for the same reasons as 0.2.0-beta).

Carried in:

- The CPU pool: the start-up says where its workers sit, `--pool-cores` (experimental) places them, and the engine's threads carry names; serve passes the setting `pool_cores` to the engine.
- Speculative decoding: the rule for when it starts is gathered in `spec_loop_runs`, and `XESTRATA_SPEC_WATCH` watches for stalls.
- serve: when a short remaining prefill window gives non-finite logits, the next request reads the whole prompt at once; an engine that cannot start gets a 503 with its reason instead of a dropped connection; `"api_key": "none"` and `--no-api-key` choose no key.
- serve: Anthropic's usage reports the tokens kept for the next request as `cache_creation_input_tokens`; llama.cpp's `thinking_budget_tokens` is read as the thinking limit too; a tool call whose fence is one token off is read as a call, and a call of an undeclared tool comes back as text; the done line's speed comes from the engine's decode time.
- setup: a download whose SHA-256 does not match is not deleted, only the differing pieces are fetched again, and the check of a large file shows its progress; the user's files under `--gguf-dir` are never deleted; free space stops the install only when it cannot fit; folders in the trash are not remembered as an earlier install.
- iq_pack: an experts.bin write that stopped halfway keeps the finished layers and goes on from the next.

Fixed on XeStrata's side during this integration:

- Regressions with intel/llvm v7.2.0: the XMX product and the grouped product lose `joint_matrix_prefetch` (IGC 2.28 cannot handle v7.2.0's prefetch; the B70's 1K prefill goes from 468 to 751 tok/s); AMD's libspirv gains GroupNonUniform's shuffles (the patch `hip-group-shuffle`); iq_mmq declares its work-group size by attribute, which ends the register spills on AMD (the RX 9060 XT's 32K prefill goes from 1,113 to 1,250 tok/s).
- Speculative decoding: the round that builds a window's graph is left out of the measure the window sizes are chosen by; the time of a size not yet measured is estimated from the nearest smaller measured size; Gyro's trellis layers do not cut a window where the VRAM swaps experts (Gyro-M's decode on the B70 at 1K goes from 48.0 to 54.2 tok/s); a window size without a graph shrinks to one that fits when the VRAM is short (the B70 at 262K no longer fails).

Compared with upstream v0.2.2 on the three makers' GPUs (generate with IQ3_XXS and Gyro-M on all three, Q2_0, IQ2_XS, IQ3_S and UD-Q4_K_XL on the B70 and the RTX 4070; IQ3_XXS's serve and everyday use).
In IQ3_XXS's generate, the B70 is 1.8 to 3.0 times as fast as upstream's `sycl/` build in prefill and 12 to 61% faster in decode.
The RTX 4070 is 1.02 to 1.16 times as fast in prefill and 25 to 37% faster in decode; the RX 9060 XT is 2.1 to 2.7 times as fast in prefill and 2 to 7% faster in decode.
In Gyro-M's generate, the B70 is 1.3 to 2.0 times as fast in prefill and 8 to 11% faster in decode; the RX 9060 XT is 1.3 to 2.3 times as fast in prefill and 1 to 2% faster in decode.
The RTX 4070 is 1.08 to 1.12 times as fast in prefill; its decode is even at 32K, and at 1K 3% slower when it follows upstream's text, 17% faster on XeStrata's own text.

Not carried in: the CPU pool split by NUMA node (XeStrata's pool has no groundwork for nodes), the app and the terminal, the Mac, upstream's `sycl/`,
CUDA's Gyro decode with the trellis codebook in shared memory and its Pascal kernels (tried in XeStrata's SYCL kernels: 17 to 19% slower on the RX 9060 XT, and no faster on the B70 or the RTX 4070), and HIP's fixes for gfx11 and gfx1151 alone.

## Integration through Strata 0.2.1.1

The changes of upstream Strata 0.2.0-beta to 0.2.1.1 (`9ae93f7b`) are carried into Xe.
Most of upstream's changes in this range are for the new app, the terminal, Docker and the Mac, and are not carried in (for the same reasons as 0.2.0-beta).

Carried in:

- setup: Meteor Lake's and Arrow Lake-H's LP-E cores count as E-cores; the low-RAM fit counts the draft layer's VRAM (about 1 GB).
- Downloads: 16 connections by default, four neighbouring pieces per request, a 0-0 range asked of a server whose HEAD gives no length; the MTP fetch goes on over a flaky link and stops with setup.
- setup: a new `--data-dir` moves no model files by itself and keeps finding the old place (`--move-data`, `--set-default-data-dir`).
- serve: an engine ended by signal 9 names a finite RLIMIT_RTTIME (PipeWire without rtkit) as the cause.
- Windows: `xestrata-engine.exe`, `xestrata-image.exe` and `xestrata-device.exe` carry a UTF-8 manifest, so paths with letters outside the ANSI code page arrive intact.
- `--batch`: a layer split over two NVIDIA GPUs runs the default as one serial group (+12 to 18% in upstream's measurement).

Compared with upstream v0.2.1.1 on the RX 9060 XT (IQ3_XXS's generate): 2.1 to 2.7 times as fast in prefill, 3 to 7% faster in decode.
Upstream's engine changes do not touch the other GPUs' measured paths (one GPU, the experts in RAM), so the B70 and the RTX 4070 keep the 0.2.0-beta comparison.

Not carried in: the app and the terminal, the Docker distribution, the Mac, upstream's `sycl/`, HIP's integrated-GPU defaults, hipBLASLt tables and the order the GPU queues are opened in (XeStrata's RX 9060 XT prompts stay within 1.5% from start to start: the two speeds upstream fixed do not show), the experts.bin packs' I/O read-ahead and file tier (XeStrata lacks their groundwork), and the Intel GPU picture reader (XeStrata reads with its own vision encoder).

## Integration through Strata 0.2.0-beta

The changes of upstream Strata 0.1.45 to 0.2.0-beta (`3d1fb480`) are carried into Xe.
When the release 0.2.0 is out, what it adds is carried in as well.

The main ones:

- Gyro-S and Gyro-M (agentionai): the trellis quantizations (TQ2_T, TQK6, TQK7) and the experts' Hadamard rotation, computed on the CPU (AVX2, AVX-512) and the GPU (decode and prompt), and listed by setup. The pack version is xs2.
- setup: the model files it downloads are pinned by size and SHA-256; large files are downloaded over several connections; the build tools (cmake, ninja) are apart from the run-time requirements; `--ple-io ram` also on an SSD when the RAM has room; pictures on by default for the models that read them.
- serve: a `max_tokens` that does not fit in the context is shortened to the room left instead of answered with 400 (`--no-fit-max-tokens` refuses it as before).
- The CPU pool's default workers are at most 32 and the container's CPU quota; the cgroup RAM check counts the clean page cache as reclaimable.
- The adaptive tier's swapped-in experts are used from the second window by default (`XESTRATA_ADAPT_LAG`, decode +8.6% on the RTX 4070).
  `auto` (the default) runs the next window waiting and the engine's window count in turn over the first windows where one of the tier's copies is waiting, and keeps the shorter time a token (3% or more; `0` waits at the next window, `2` and up is that many windows).
- The picture reader (xestrata-vision) reads only the text model's vocabulary and header (so a file of Gyro's types opens).

Fixed on XeStrata's side meanwhile:

- The windows are cut at the positions of the VRAM experts' swaps only for a model with a layer that the CPU and the GPU round differently (`XESTRATA_ADAPT_CUT`; `auto` is the format's rule, `0` and `1` fix it). Every layer of Qwen3.8's four files gives the same bits on the CPU and the GPU, so their windows are not cut: on one text, decode 59.3 -> 61.3 tok/s on the RTX 4070 and 80.5 -> 86.9 on the B70.

Compared with upstream v0.2.0-beta on the three makers' GPUs (generate on five model files, serve, everyday use, image generation).
In IQ3_XXS's generate, the B70 is 1.7 to 3.0 times as fast in prefill as upstream's `sycl/` port and 18 to 38% faster in decode;
the RTX 4070 1.02 to 1.14 times in prefill and 23 to 34% faster in decode; the RX 9060 XT 2.1 to 2.7 times in prefill and equal to 8% faster in decode.
Image generation (1024x1024, 8 steps) takes XeStrata 7.6 s on the B70, 13.9 s on the RTX 4070 and 22.5 s on the RX 9060 XT, upstream 52.0 s, 26.6 s and 73.7 s.

Not carried in: upstream's new app (`apps/`) and terminal (`strata_cli`, `strata_control`), the changes to distribution (installers, signed delivery, engine part updates), NVFP4, upstream's `sycl/`,
the CUDA- and HIP-only speed paths (the sm_120 switches and others), `--kv-grow` on HIP's virtual memory (intel/llvm's HIP adapter lacks the virtual memory extension),
the low-RAM form that reads the GGUF in place (experts used without a copy, I/O read-ahead), and upstream's test tools and records.

## Integration through Strata 0.1.45

The changes of upstream Strata 0.1.44.1 to 0.1.45 (`477ac13c`) are carried into Xe.

The main ones:

- The prompt's MoE products read the experts resident in VRAM from their cache slots directly (B70, 1K: prefill +13%). The input is quantized once a token and spread to its k rows.
- The verify window's QSA block scores read a block's keys once for all of the window's rows (RTX 4070, 32K: decode +1.3%).
- The experts' decode keeps the activations in work-group local memory, the default on every GPU it fits (B70: +1%).
- The QSA top-k picks its radix digits with a cooperative scan; a layer whose experts are all resident groups its MMQ experts by their rows, most first.
- A layer split's prefill hands a chunk's rows to the next GPU in eight pieces, so the two GPUs' copies overlap (`XESTRATA_HANDOFF_PIPE=0`: one copy).
- The conversation cache: a new conversation that starts at another one's mid-conversation checkpoint borrows it (#1164); a conversation that grew little is not parked again (`--conversation-cache-park-gain`); checkpoints are kept spaced back from a conversation's end (`--prompt-cache-spread`).
- The resident RAM mode: with room left in the budget, the experts of the slots the prompt path borrows are kept in RAM too (#1683).
- `--layer-split auto`: when two cards leave a small stage, it picks again by the ratio of their room (#2644).
- serve: the thinking limit (`max_tokens` and Anthropic's `budget_tokens`), the model card's sampling for a request without one, the prompt tokenized from the last shared prefix (#1852), the next turn sent to the slot that holds the conversation's checkpoint (#2518), short prompts admitted first (`XESTRATA_ADMIT_SHORT_FIRST`, opt-in), parser fixes.
- Carried as opt-in: `XESTRATA_RAM_ADAPT`.
- `XESTRATA_EXCHANGE_ROTATE` is taken by itself for a pack whose layers differ in block size, when the RAM has room for the spare buffers (1.20 GiB with IQ3_XXS and `--adapt-swaps 80`); 0 or 1 fixes it.

The following were fixed on XeStrata's side during the integration.

- The boundary between the experts' int8 and FP16 products is timed up to 1024 rows an expert. Timed to 256 only, it read IQ3_S's and UD-Q4_K_XL's 32K chunks with the int8 products (B70, IQ3_S, 32K prefill 1,896 -> 2,425 tok/s).
- The choice of the big prompt chunks no longer counts the RAM copy it has already made a second time (B70, UD-Q4_K_XL, 32K prefill 1,760 -> 2,412 tok/s).
- A layer split's later stages no longer hold a flat 1 GiB out of their expert caches, only their verify windows and, on the last stage, the draft head that binds after the cache (B70 + RTX 4070 at 10 GB: the second card's cache +560-700 slots, prefill +4-5%).

Compared with upstream v0.1.45 on the three makers' GPUs (generate on five model files, serve, everyday use, image generation); the B70 is now compared with upstream's `sycl/` port too.
On the RTX 4070, generate's prefill is the same or faster on all five files (IQ3_XXS at 1K and IQ2_XS 17% faster, UD-Q4_K_XL 1%), and decode 13-30% faster.
On the RX 9060 XT, prefill is 2.1-3.2 times as fast, and IQ3_XXS's decode, 2.5-4.7% slower in 0.1.44.1, is now the same to 7% faster.
On the B70, prefill is 1.6-2.5 times as fast as upstream's `sycl/` port and decode 15-95% faster (UD-Q4_K_XL is not compared: the `sycl/` port's answers on it are broken).
Image generation (1024x1024, 8 steps) takes XeStrata 7.6 s on the B70, 13.2 s on the RTX 4070 and 22.3 s on the RX 9060 XT, upstream's sd-cli 52 s, 25.5 s and 73.5 s.
Against the XeStrata before the integration on the same text, decode is as fast on the B70 and the RTX 4070, and the B70's prefill at 1K 35% faster.

Not carried: upstream's `sycl/`, the batch work (more than 8 slots on a layer split, the slots' GPU-to-GPU copies, the admission opt-ins, the one-launch rows),
the Turing (sm_75) speed paths, `--prefill-pipe` (B70 + RTX 4070: prefill 38.6% slower in the smaller chunks), `XESTRATA_SPLIT_OVERLAP` (XeStrata's stages share no memory word between the GPUs),
the CUDA opt-in paths without a measurement, and upstream's test tools and records.

## Integration through Strata 0.1.44.1

The changes of upstream Strata 0.1.43.1 to 0.1.44.1 (`296b59d2`) are carried into Xe.
From this run on, Windows changes are taken too (except the HIP parts, which XeStrata's Windows build does not have).

The main ones:

- Qwen3.6-35B-A3B (Unsloth's UD-Q4_K_XL, UD-Q6_K_XL and Q8_0 with the MTP layer) is read on the same plain path as
  Ornith-1.5. Upstream gave Qwen3.6 an engine of its own for CUDA; in XeStrata the plain path reads the GDN's F32
  alpha and beta and the MTP layer's BF16 routers. Its answers were compared with llama.cpp's and it runs on the three
  makers' GPUs. Right after a prompt the VRAM tier is filled with the experts that prompt used most (upstream's q36
  idea), which makes decode 20-40% faster (Ornith and llm-jp too).
- Image generation (Qwen-Image-2.1-Turbo, `POST /v1/images/generations`): instead of upstream's stable-diffusion.cpp,
  XeStrata's own SYCL image engine, `xestrata-image` (the DiT, the VAE and the text encoder; attention on the matrix
  units; resident beside the server, streaming the layers that do not fit in VRAM).
- Unsloth's files: the K-quant experts' weights are decoded once per grouped call (KqSplit, the same bits; B70
  UD-Q4_K_XL decode +7%). setup offers UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 as well (experimental).
- The commit graph does every GDN and QSA layer in one launch (`XESTRATA_COMMIT_BATCH`, on by default).
- The layer split's automatic placement (among near ties, the one that leaves the tightest card the most room; a slow
  link's miss cost only from a 4x gap), and the VRAM check at start covers the later cards too.
- The 16384-token prompt chunk only where the RAM covers its loan. The arena's MADV_HUGEPAGE is not asked for when
  free 2 MiB blocks cover less than half of it (#2126).
- serve: a long read gives way to a short request at its next chunk (#656), opencode's `<env>` block moved into the
  first user message (`"env_to_user"`, opt-in), the image encoder only while there are pictures (`"elastic"`, opt-in),
  an engine stopped inside the GPU runtime's set-up started again, how a crashed engine ended, the Responses API's
  `reasoning_effort`, pictures matched by their bytes in the conversation cache (#2228), and the stdin reader's QUIT
  race.
- The quantization yardstick (`tools/quant_quality.py`, `tools/quant_formats.py`).
- `XESTRATA_HC_Q8` (the hyper-connection down/up read in Q8_0; a BF16 pack's quantized at load): both forms are timed
  at load and the faster kept; with Q8_0 on one GPU the BF16 copies leave the VRAM, and on AMD the read also writes
  the next projections' q8_1 (B70 decode +3.5%; an approximation that changes the output).
- Ported and kept opt-in: `XESTRATA_COPY_PRIO` (`auto` is 0; 1 puts the `--pcie-mode dma` copy stream at high
  priority), `XESTRATA_DENSE_F32`.
- Chosen by a short measurement at start (0 or 1 fixes it): the CPU pool's park (`XESTRATA_POOL_UMWAIT`: the CPUID
  WAITPKG bit, then the time from a publish to the wake, spinning and with UMWAIT) and the PCIe lane's floor
  (`XESTRATA_PCIE_MIN1`: with a fixed share, the CPU's, PCIe's and the GPU's time for one expert, so that one or two
  misses a layer do not round to none).

The following were fixed on XeStrata's side during this integration.

- A failed GPU query is told from an unfinished one, and a wait ends with an error (issue #12). The "RAM is tight"
  warning counts the experts actually placed in RAM (issue #11).
- WSL2: setup not finding the GPU, a failure in the plain path's PCIe split, and a prompt buffer too large (the three
  points of a report).
- A container to install and run it with Podman (podman compose).

Compared with upstream v0.1.44.1 on the three makers' GPUs (generate on five model files, serve, everyday use):
on the RTX 4070 generate's decode is 8-21% faster on all five files and the prefill as fast or faster (IQ3_XXS at 1K
16%, IQ2_XS 15%). On the RX 9060 XT the prefill is 2.1-3.2x, but IQ3_XXS's decode is 2.5-4.7% slower: upstream reads
the hyper-connection down/up projections in Q8_0 by default on gfx12 (+4.4% in upstream, comparing it off and on).
XeStrata times it at load and takes Q8_0 too, but gains only 0.6% on the RX 9060 XT. The B70 is not compared
with upstream; on the same text it is as fast as XeStrata before this integration.

Not ported: the Mac (Metal), upstream's `sycl/`, the NVFP4 experts (on GPUs without FP4 matrix units their prompts
are slower than the IQ formats', and their quality below UD-Q4_K_XL's), upstream's CUDA-only Qwen3.6 engine, gfx1103
in the gfx11 WMMA kernels (held with the RDNA2 and 3 items), `--prefill-head-alias` and the arena's pin by need (they
do not fit XeStrata's USM and arena), and upstream's test tools and records.

## Integration through Strata 0.1.43.1

The changes of upstream Strata 0.1.43 to 0.1.43.1 (`a0116b27`) are carried into Xe, except the Windows implementation.
They were ported one at a time.

The main ones:

- Asynchronous host-to-device copies from pageable RAM go through a pinned slot, or wait until they are sent (upstream #1996).
  They were the draft K/V's tokens, MTP's prompt records and the image embeddings' rows.
- PLE: a slow direct read only warns and no longer switches to mmap (`XESTRATA_PLE_AUTO_MMAP=1` for 0.1.42's switch).
  `--ple-io mmap`'s prompt reads ask for the next 4096 rows ahead (upstream #2040, #1984, #1971).
- The watchdog: a file tier busy within the last 10 s keeps its I/O allowance. Parking a conversation copies 1 MiB at a time so the watchdog does not stop it,
  and the stall report names an MTP draft wait (upstream #2049, #2065). `XESTRATA_TRACE=2` waits for the device at each startup mark.
- serve: a refused BGEN slot tries another slot (#1994), a failing before_load hook answers 503 with Retry-After and `/unload?wait=1` is taken (#1997),
  a quoted `</tool_call>` in a message is text (#2026), a call in a Markdown fence inside `<tool_call>` is read (#2037),
  and a client that leaves while its pictures are prepared stops the preparation (#1999).
- Layer split with `--batch`: the default groups no longer give way to `--batch-mtp` (#2038; `XESTRATA_BATCH_MTP_SERIAL` is `auto` by default, the pipelined groups, `1` for the old form).
- setup's `--calibrate` tunes the model of `--model` and `--family` (#2036). The benchmark reports only the GPUs the engine uses (#1985, #2062),
  and the server it starts runs without `--expert-profile-save` (#2088).

The following were fixed on XeStrata's side meanwhile.

- Prompt path: the FP16 and int8 experts' rows and groups share one place, so a model with both paths keeps its chunk.
  RTX 4070, UD-Q4_K_XL at 32K: 460 → 617 tok/s (upstream: 620).
- Small VRAM's prefill: the hyper-connection block's rows live in the attention and MoE work's region (`XESTRATA_PREFILL_HC_IN_REGION=0` for their own place),
  and the FP16 experts' input rows in the upper half of their down outputs' rows (`XESTRATA_PREFILL_XS_IN_DM=0`).
  IQ3_XXS at 64K on an RTX 4070 limited to 8 GB: 291 → 428 tok/s.
- With `--spec` and an expert cache of no slots, the engine stops before reading the prompt.
  setup warns of a context whose KV cache and expert cache fit in neither VRAM nor RAM, and names a `--context` or `--kv q4_0` that fits.

Measured against upstream v0.1.43.1 on the three makers' GPUs (generate with five model files, the serve path, everyday use).
On the RTX 4070, IQ3_XXS's decode is 11 to 20% faster from 1K to 262K and the prefill equal or faster.
On the RX 9060 XT, the prefill is 2.1 to 3.1 times and the decode 5 to 12% faster.
On an 8 GB card (both engines run with 8 GB of VRAM left), the prefill is 270 against 194 tok/s on the RTX 4070 at 64K and 713 against 306 tok/s on the RX 9060 XT at 32K.

Not carried: the Windows implementation, upstream's `sycl/`, `XESTRATA_ADAPT_OVERLAP` and its callback thread's tuning (a feature XeStrata does not have),
telling an adaptive stage's landing by a stream-ordered copy instead of a host function (XeStrata raises its flags in a host function only with `--pcie-mode dma`, not on its default path),
a smaller chunk that would lend more slots (#2090; XeStrata's ring is monotonic in the chunk), and upstream's test tools and records (`bench/results`).

## Integration through Strata 0.1.43

The changes of upstream Strata 0.1.42 to 0.1.43 (`7695859a`) are carried into Xe, except the Windows implementation.
They were ported one at a time; each speed idea was A/B-measured on one GPU and taken when it was faster or no slower.

The main ones:

- A guard on the windows whose logits are NaN or infinite: the request ends and the state it would reuse is dropped (upstream #879, on by default; `XESTRATA_NAN_GUARD=0` turns it off).
- Prompt path: the host copy of the K/V written 4 bytes a lane (`XESTRATA_KV_WIDE_HOST=0` for the old form; on the B70 at 64K, 1,974 → 2,399 tok/s),
  the expert copies on the GPU's copy-only engine (Level Zero, `XESTRATA_COPY_ENGINE=0`),
  an expert's gate/up and down dequantized in one launch (`XESTRATA_PF_DQ_FUSED=0`; +9% on the B70's UD-Q4_K_XL at 32K),
  the chunk's step records and token ids sent from page-locked buffers (upstream #1712).
- Decode: the expert hits folded into the multi-row combine (`XESTRATA_FUSE_HITS=0`), Q3_K's GEMV unpacking once a block,
  the route-resident swap one sub-group a token (inside the opt-in feature, +3.9% on the B70).
- serve's tail skip off by default when 90% or more of the experts are in VRAM (upstream #1884, `XESTRATA_TAIL_SKIP_MAX_CACHED`).
- serve's reports (time and tokens of a request that moved between the solo path and a batch slot, `timings.prompt_n`; upstream #1869 and #1870),
  `XESTRATA_DROP_CACHE_ON_EXIT`, the file-cache hint when RAM is short, `XESTRATA_TRACE`'s VRAM marks.
- `xestrata --setup --bench-original-compat`, which runs upstream's benchmark mode (`strata_bench.py`) as it measures ([BENCH](BENCH.md)).

The following were fixed on XeStrata's side during this integration.

- The split of the missed experts between the CPU and PCIe refines the CPU's times from the decode ([Splitting the missed experts between the CPU and PCIe](#splitting-the-missed-experts-between-the-cpu-and-pcie)).
- When the RAM cannot hold the whole expert arena, the engine starts as with `--resident-experts` instead of loading it, and moves layers into host USM only while the RAM has room for them (issue #10, [DETAILS](DETAILS.md)).
- An engine that stops on an exception says in one line what it was doing, the SYCL and Unified Runtime codes, the VRAM free and whether the GPU still answers, and the web app shows it (issue #10).
- The web app's GPU readings agree across the three makers (Intel's temperature is the GPU's own, a layer split's other cards, product names, the PCIe path's limit).
- serve writes the checkpoint at the start of the assistant turn into RAM after the reply ([DETAILS](DETAILS.md)). On the RTX 4070 a continuing request waits 222 instead of 288 ms at 1K and 253 instead of 317 ms at 64K.

Measured against upstream v0.1.43 on the three makers' GPUs (generate with five model files, serve, everyday use): XeStrata is equal or faster in every measure.
On the RX 9060 XT, IQ3_XXS decodes 9-13% faster from 1K to 262K (25-45% faster than xe0.1.42) and reads the prompt 2.9-3.5 times as fast.
The RTX 4070's serve follow-ups wait 222 and 253 ms, against upstream's 240 and 282 ms.

Not taken: the Windows implementation, upstream's `sycl/`, the HIP and CUDA kernels' tuning tables and the paths for GPUs there is no machine for (Pascal's rows table, gfx12's fused int8 prompt experts, gfx12's decode HC norm and folded flag waits, HIP layer-split defaults),
the mixed expert profile upstream made for `sycl/` (generate's 32K decode: B70 −2.0%, RTX 4070 +6.2%, RX 9060 XT −5.3%),
what has nothing to act on in XeStrata (`XESTRATA_ADAPT_OVERLAP`, PcieAuto's share, skipping the GEMM operand staging, refilling lent slots by DMA), and upstream's records (`bench/results`).

## Integration through Strata 0.1.42

The changes of upstream Strata 0.1.40.2 to 0.1.42 (`61b3fb5d`, 0.1.41 included) are carried into Xe, except the Windows implementation.
They were carried one by one by hand.

The main ones:

- On serve's decode, `STRATA_ROUTE_TAIL_SKIP=7` (opt-in): a missed expert a token routes at rank 7 or lower contributes zero to that token (decided for each token, not for the window), and one that every token of a verify window routes that low is neither read nor computed. XeStrata measured the KL, a task check and the speed again on the three makers' GPUs and had it on by default for all of them; upstream then turned its default off for the answers' quality (962475995), and XeStrata's default is off again.
- `STRATA_ROUTE_RESIDENT` (opt-in) and `STRATA_ROUTE_PRIOR` (opt-in), which lean a verify window's routing towards the experts in VRAM; they change the answers.
- The prefill CPU share's extension (experts in RAM that is not page-locked as well) and the rule that leaves it off by default when every expert is in VRAM or memory is short.
- `--aux-cpus` (opt-in), `--ple-io direct` falling back to mmap when it measures slow, the stager's RAM profile, the embedding buffer's reuse.
- The memory guard (the cgroup limit and `--memory-limit-mib`), `--conversation-cache-min-tokens`, `--session-save-reclaim`, `logit_bias`, `xestrata-engine --version`.
- serve's changes (metrics in Prometheus' format, the Monitor's conversation-cache card, AMD GPU readings, the sampling fields, the tool list's order and more) and setup's (how the config is written, `--gguf-dir`, rotational disks, a VRAM reserve on a card that also drives a display, the worker count on hybrid CPUs and more).

Measured against upstream v0.1.42 on the three makers' GPUs (generate with five model files, serve, everyday use):
the B70 and the RTX 4070 match or beat upstream in every cell; the RX 9060 XT does in every cell but generate's decode at
32K (36.9 against 44.6 tok/s) and serve's wait for a follow-up at 1K (526 against 478 ms), and reads prompts 2.2 to 2.4
times as fast at every length. Its decode moves by about a third from run to run in the same setting (upstream's too),
for reasons not yet known.

The following were found during the final comparison and fixed on XeStrata's side.

- When page-locking the RAM copy of the experts is refused as one allocation (the B70's Level Zero takes 30 GiB at most), it is taken in parts cut between experts (`XESTRATA_PIN_PARTS=0`: as before). UD-Q4_K_XL at 32K on the B70: prefill +17%, decode +14%.
- The measurement behind the CPU/PCIe split of the missed experts holds still from start to start ([Splitting the missed experts between the CPU and PCIe](#splitting-the-missed-experts-between-the-cpu-and-pcie)).
- serve's short reads keep each path's readings with where the read started and choose from the readings near it; a batched read is tried only up to 16K. On the RTX 4070 at 64K the fourth turn's follow-up went from 505 to 304 ms.

Of the paths meant to be faster, those faster on the B70, the RTX 4070 or the RX 9060 XT and slower on none are carried.
The CPU share's auto gate (upstream f2a3b946) slowed 1K prompts on the B70 and the RTX 4070 (-1.3% and -4.4%) and made no difference on a plain Ornith 32K (-0.1%), so it is removed; the Q8_0 dequantization four threads a block (upstream e910e410) was faster on neither, so it is left out.
Not carried: the Windows implementation, upstream's `sycl/` (measured against on the same B70), the HIP and CUDA kernels' tuning tables, some paths for GPUs there is no machine for (those for RDNA2 only), and the multi-GPU changes (carried together in work of their own).

## Integration through Strata 0.1.40

The changes of upstream Strata 0.1.39 to 0.1.40.2 (`e8ca9afd`) are carried into Xe, except the Windows implementation.
Of the AMD (HIP) changes, those that apply to XeStrata's AMD path (the same SYCL kernels) are carried: an AMD APU's unified memory (setup, and the engine's free memory of an integrated GPU) and the fused RMSNorm + RoPE, which was meant for every GPU.
Upstream's HIP-only speed switches were measured on and off on an RX 9060 XT (gfx1200); those for gfx11 (RDNA3) and gfx103x (RDNA2) only are not carried, with no such card to try them on.
Upstream's `sycl/` (another port to Intel GPUs) is not taken in: it is measured against on the same B70.
On NVIDIA GPUs the same kernels run in the contrib-llvm build ([BUILD](BUILD.md)).

The main things carried:

- Conversations saved to a file and restored (session files), `ckpt=0` for a request that takes no checkpoint, `pin=N` to keep a shared beginning, and `tools/research_run.py`.
- The PLE table is read in the format the GGUF has it: IQ4_NL (the default table), Q4_0, Q5_0, Q5_1, Q8_0, FP8 (E4M3 with a scale) or BF16.
  Upstream measured the mean per-row error against the BF16 table: Q8_0 0.53%, FP8 2.64%, Q5_1 3.78%, Q5_0 4.25%, IQ4_NL 7.60%, Q4_0 8.55%.
- GPU kernels for the gate/up of native Q4_0, Q4_1, Q5_0 and Q6_K experts; the CPU experts' AVX-2 i-quant and Q2_0 kernels.
- Fused kernels with fewer launches in the verify windows and the prefill path (#783 and others).
- `XESTRATA_PREFILL_CPU_SHARE` (`auto` by default, measured per prompt; 0 gives every expert to the GPU): a short chunk's least-routed experts are computed by the idle CPU pool.
- `--kv-grow`: the K/V takes VRAM only for the cells a request has reached, and the expert cache uses the rest.
  It is on by default where the device's virtual memory mapping granularity is 2 MiB or more (on for the RTX 4070; the B70's is 64 KiB, off).
- `--adapt-async` (the resident mode's default), `--batch-mtp` (the default with `--batch` and `--mtp`), `--pipeline-windows` (opt-in, [MULTIGPU](MULTIGPU.md)) and `--lookup-chain` (opt-in; 2 by default on an integrated GPU on the HIP backend since 2026-11-16, [A review of the 890M's decode](#a-review-of-the-890ms-decode)).
- Setup's additions (`--inspect`, `--source modelscope`, a 200K context and more) and the server's changes.

Of the paths meant to be faster, those faster on the B70 or the RTX 4070 without being slower on the other are carried.
One faster on only one of them is chosen at run time from what the device reports, or is opt-in.

The integration builds in the free (intel/llvm), contrib-icpx (icpx) and contrib-llvm (intel/llvm with CUDA) modes, and all 71 CTest cases pass in each (`expert_multi_test` skips on a CPU without AVX-512).
The AVX-512 path passes `expert_multi_test` under Intel SDE (`-icx`).
`expert_parity --selftest` and `pool_test --selftest` need the canonical pack and cannot run under SDE (they pass on AVX2).
On the B70 the icpx and free builds completed all eight answers (thinking on and off), six of them identical.
Prefill 1,148 tok/s, decode after it 98.6 tok/s, short chats 77.3 tok/s (icpx).
The configuration with 8 GiB, 4 GiB, no XMX and six CPU workers, and the RTX 4070, completed the answers as well.
On the UHD 770 the free and icpx builds started and gave a short answer.

## Integration through Strata 0.1.38

Of upstream Strata's changes up to 0.1.38 (`99f3dbd0b21d1401b3769e0c0d963913607f380b`), the single-GPU Linux ones are carried into Xe.
The upstream history is kept as a merge.
The CUDA, HIP and Windows implementations are not carried; of the multi-GPU ones, only the layer split is ([MULTIGPU](MULTIGPU.md)).

Carried:

- `--coupled-draft`: MTP drafts are sampled with the target model's sampling chain (off by default; `--no-coupled-draft` turns it off explicitly).
  This includes the draft vocabulary map and the penalty history.
  A server config can set `coupled_draft`; engine arguments take precedence.
- `--resident-budget-gib`, `--resident-experts` and `--resident-cpu-experts` for the file expert tier.
- `--shared-expert-arena PATH`: completed expert weights shared between Linux processes.
  The data is flushed before completion is published under a file lock.
  The reader verifies the pack's identity before reusing it.
- Native PLE keys accept Q2_0, IQ3_XXS, IQ4_XS and Q8_0.
  A BF16 PLE key in the pack is used when there is one.
- Native RoPE follows the request's scaling configuration.
- MTP downloads verify the pinned checkpoint and refuse invalid ranges.

The paths meant to be faster are not carried: measured on the B70, none was faster.

| Path | On the B70 |
| --- | --- |
| Quantized expert products in the prefill path (`XESTRATA_PREFILL_MMQ`) | 0.34x of the default XMX FP16 path |
| Fused MoE (`XESTRATA_PF_FUSED`) | 0.25x of the default path |
| GDN key-head sharing (`XESTRATA_GDN_KEYHEAD`) | 0.54x of the default path |
| Split hyper-connection read (`XESTRATA_GR_V3`) | Decode about 18% slower |
| P-core / E-core placement of the CPU pool (`--pool-affinity`) | Decode 1–4% slower |
| Software prefetch in the AVX2 IQ kernels | Within the spread |
| Routing-aware prefetch of the file tier (`XESTRATA_LOOKAHEAD`) | Decode about 2% slower |

The quantized products and the fused MoE compute on the decode kernels' DP4a dots, without XMX.
A GPU with XMX therefore runs prefill faster on the default path.

The integration builds in both modes, free (dpclang++) and nonfree (icpx), and both pass the 52 CTest cases.
The default configuration's output (IQ2_XS, nonfree) was compared with the pre-integration build (`bae99bd`).
32 tokens from an 18-token chat were the same in both of two runs.
16 tokens from a 4,095-token prompt were the same in all three pre-integration runs.
After the integration, two of three runs matched them and one differed from the first token ([Why outputs change from run to run](#why-outputs-change-from-run-to-run)).
Under Intel SDE (`-icx`), the AVX-512 paths pass `expert_multi_test` and `native_expert_parity --synthetic` (iq3_xxs/iq4_nl, q4_K/q5_1).
`expert_parity` and `pool_test` were skipped: there is no canonical pack.
The integration commit checked that, with the 8 GiB limit, no XMX and two CPU workers, the same 16 tokens come out with and without `--coupled-draft`.
On the UHD 770 the free build answered with a two-token MTP window.
The nonfree build's four-token window stopped inside the Intel runtime.

## Runtime contract

What the engine requires of the GPU and the host, and the rules it keeps.

- BIOS: a discrete card needs Above 4G Decoding and Re-Size BAR enabled and CSM disabled.
  Otherwise the B70's BARs stayed unassigned and the xe driver did not bind.
- Choosing the GPU: the runtime drives one GPU (several with a layer split, [MULTIGPU](MULTIGPU.md#layer-split-and-helper-cache)): an Intel GPU through Level Zero, an NVIDIA GPU through the CUDA backend (not OpenCL, which lists the same Intel GPUs again).
  It is chosen by what it reports, never by its maker or device ID.
  It needs 32-wide sub-groups, FP16, and device and host USM, and the executable must carry code for it (an NVIDIA GPU with a build without `STRATA_CUDA_ARCHS` is refused).
  `XESTRATA_GPU_PCI` (setup writes it) names the card by PCI address.
  Without it, a discrete card is taken before the processor's own graphics (Level Zero's integrated flag; the other backends' GPUs count as discrete cards),
  then the one with the most memory, then the most compute units (whose size differs between makers).
  There is no CPU fallback.
  A GPU without what it needs is refused with the reason.
- Queues: one context owns an in-order compute queue and an in-order transfer queue.
  `copy_async` returns an event; `compute_after` inserts the cross-queue dependency.
  For readback, pass the compute completion event to `copy_async` and wait before reading the host buffer.
  The existing parity harness takes this path with separate host USM staging allocations.
  `create_stream` makes further in-order queues on the same context, for the work CUDA put on its own streams.
  `destroy_stream` drains and releases one, and `finish()` drains them all.
  A kernel's `void* stream` is resolved by `Runtime::stream`:
  an engine stream, the compute queue, or null (the compute queue, with synchronous completion where CUDA synchronized); any other pointer is refused.
  Work on different streams is ordered only through events, as with CUDA's non-blocking streams.
- Allocations: device allocations are 4096-byte aligned; bump allocations validate capacity without wrapping.
- The expert arena: `PinnedArena` is one 2 MB-aligned anonymous mapping with `MADV_HUGEPAGE`.
  It is registered with `prepare_for_device_copy` before the loader fills it; a failed mapping or registration throws.
  Host USM is not used for it:
  Level Zero refuses a single USM allocation above `max_mem_alloc_size` (32.5 GB on the B70), and every model's arena but the Coder's is larger.
  The registration is split into pieces no larger than the device's largest allocation, ending at layer starts.
  Past that size the UHD 770 (4 GiB) registered without an error and copied wrong bytes.
  `registered_bytes` is the whole capacity. No hugetlbfs pool is used; transparent huge pages back the arena.
  The registration needs no memlock limit (the B70 registered a 47.46 GiB arena under an 8 MiB limit).
  Level Zero's registration (an xe or i915 userptr) follows the pages instead of pinning them, so when memory compaction moves one page, the driver maps the whole registration again for the GPU at the next copy (#42).
  The filled arena is therefore locked with `mlock` (`locked_bytes`) where `vm.compact_unevictable_allowed` is 0, else pinned with io_uring's fixed buffers.
  Because the default seccomp profiles of Docker (`EPERM`) and plain `podman run` (`ENOSYS`) block io_uring, in containers use the official Podman compose setup (which applies the bundled `seccomp-io_uring.json`) or Incus/LXC (allowed by default), or set `vm.compact_unevictable_allowed=0` on the host with `--ulimit memlock=-1` (the engine and setup warn without stopping when blocked).
  A shared arena (memfd) is moved even when pinned, so only `mlock` with `vm.compact_unevictable_allowed=0` holds it. Both need a memlock limit as large as the arena.
- **Following the device**: kernels take what the device reports.
  A work-group of 1024 work-items only where the device takes one (the UHD 770 takes 512).
  FP64 only where the device has it; on the UHD 770 and the Arc A series those kernels sum in FP32.
- The verify window's wait: the verify window's GPU waits for the CPU's experts by spinning on a flag in host memory.
  That needs a running kernel to see the host's writes.
  The verifier checks that at start (`doorbell_visible`).
  Where it fails (the UHD 770), each window runs as segments the host launches one after another, with no waiting kernel: the same results, slower.
  `XESTRATA_VERIFY_SEGMENTED=1` / `0` forces either.
  A window whose verifier layers have every expert in VRAM runs as another graph that plans the experts on the GPU and never waits for the host (upstream cfd3b72; no segments either).
  On the B70 the Coder IQ1_M went from 28.0 to 28.5 tok/s with the same logits.
  `XESTRATA_VERIFY_RESIDENT_GRAPH=0` turns it off.
- **Lifetimes**: every source, destination and reader stays alive until its final consumer completes.
  A copy-complete event alone does not allow reuse while a kernel still reads the destination.
  Arena destruction drains every owned queue before freeing USM or releasing the registration.
  USM pointers are used in their allocation context, and their dependencies are the application's responsibility
  (see the [Khronos USM reference](https://github.com/KhronosGroup/SYCL_Reference/blob/main/source/iface/usm_basic_concept.rst)).
- Errors and waits: synchronous SYCL failures propagate to the CLI; asynchronous errors are kept and checked at waits.
  Waits block in the driver; a watchdog thread reports the named wait and ends the process when one lasts 120 s.
  The xe driver resets a job after `job_timeout_ms` (5 s here), so a healthy wait returns well inside that limit.
  A hang or an unsafe teardown failure ends the process without unwinding through live GPU allocations.
  Driver job timeouts are not modified; CTest uses an outer 60-second timeout.

The parity harness also keeps its small embedding-plus-scale capture/replay check through the experimental [oneAPI graph extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc).
This does not validate a whole-token graph or a CPU/GPU doorbell protocol.

## Implemented arithmetic

### Elementwise operations

The Xe library exports the embedding gather `embed_rows` (`iq_kernels.hpp`), `scale_inplace` and `f32_to_f16_bulk`.
The other declarations in `elementwise.hpp` are not ported and not provided by the library.
These kernels and the parity oracle are compiled without fast math and without multiply/add contraction.

All device code is built with `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`.
CUDA divides and takes square roots with IEEE rounding by default; SYCL device code does not.
`quantize_act_parity` sees the one-ulp difference in Q8_K's `1/iscale`.

| Operation | Reference and unchanged gate |
| --- | --- |
| Packed embedding row | Independent scalar unpacker; separate multiply/add rounding; bitwise equality, signed zero, guards; 108 row cases plus captured executions |
| GDN gate | CPU double softplus with the `x > 20` branch; relative L1 ≤ `1e-6`, negative gates |
| SiLU | CPU double formula; relative L1 ≤ `1e-7`; Xe uses a stable FP32 formula |
| Scaling | CPU FP32 multiplication; bitwise equality |
| FP32 → FP16 | Shared integer conversion; bitwise agreement |
| RMS norm | CPU FP64 sum/mean, epsilon, and optional weight; relative L1 < `1e-6`, finite output, original null-weight check |

No test cases were added; fixture inputs, CPU expected values and tolerances are unchanged.
`quantize_act_parity`, which also carries NumPy-derived FP16 boundary checks, passes on the B70.
New cases require approval.

### i-quants and MMVQ

All of `iq_kernels.hpp` is ported (`src/kernels/xe/iq_kernels.cpp`):
the q8_1 quantizer, dequantization of IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q3_K and Q2_0, their MMVQ,
embedding rows, the prefill path's gate/up expansion, and the grouped native experts.
A warp is a sub-group of 32; its sums use CUDA's butterfly order, and CUDA's byte intrinsics are written out.
SwiGLU in the grouped experts uses the precise exponential where CUDA used `__expf`.

All of `native_mmvq.hpp` is ported too (`src/kernels/xe/native_mmvq.cpp`):
the llama.cpp MMVQ adapters for Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, IQ4_NL and IQ4_XS (1–8 columns, in the exact and upstream layouts), and the dispatcher.
The dispatcher sends the other i-quant types to `iq_mmvq`, as the CUDA one does.
One column also runs the multi-column kernel in the CUDA single-column layout; there are no separate single-column kernels.
The CUDA file kept the two bitwise equal as well.
Calls require an explicit runtime stream and enqueue without waiting, as the CUDA contract required a non-null stream.

The i-quant measurements show all ten formats dequantizing real model rows exactly as gguf-py does (Q2_0: the definition mirrored from ggml).
Their MMVQ is within `iq_parity`'s `2e-2` bound (4.2e-3–5.8e-3), and `iq_parity` reports 0 failures.
Q6_K, Q8_0, Q4_K, Q5_K, Q4_0 and Q5_0 MMVQ are within `2e-2` of FP64 on random blocks.
Columns 2–8 are bitwise equal to single-column calls in the exact layout.

### Other decode kernels

- `src/kernels/xe/rope.cpp`: `rope.hpp`, `native_rope.hpp` and the M-RoPE table of `mrope.hpp` (one pointer: one Xe device)
- `src/kernels/xe/router.cpp`: `router_top10.hpp` and `native_router.hpp`
- `src/kernels/xe/bf16_gemv.cpp`: `bf16_gemv.hpp`, including the ggml mmvf kernels
- `quantize_act.cpp`, `qsa.cpp`, `kv_q8.cpp`, `kv_q4.cpp`, `qsa_decode_attn.cpp`, `kv_stream.cpp`: the headers of the same names.
  The QSA entry points throw `DeviceError` where CUDA exited

The KV host pools (`KvHostPools`) are read and written by kernels, so on Xe they must be host USM.
Memory registered only for device copies is not kernel-addressable.
`native_rope` and `native_router` use precise `pow`/`cos`/`sin`/`exp` where CUDA used fast math.
The decode-kernel checks record `rope_parity`, `router_top10_parity` and `bf16_gemv_parity` passing; all are registered in CTest.

## Models on the B70

Each model went through the same checks (the procedure):

- `native_expert_parity` on layers covering every expert type pairing, and `dequant_bf16_test`
- a short prompt, and 96 greedy tokens against llama.cpp at the pinned commit on the CPU
- the three draft modes with fixed residency
- the server (streaming, a cancel, a three-turn conversation)
- a 26,293-token prompt with and without KV streaming

The tensor inventory pins the files.

| Model | Result | Against llama.cpp: tokens before the first split (the reference's top-two gap there) | Draft modes |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next IQ2_XS | runs | 96 of 96 without drafts | the same tokens |
| Qwen3.8-Flash-Next IQ3_XXS | runs | 6 (0.090) | differ; see below |
| Qwen3.8-Flash-Next IQ3_S | runs | 61 (0.051) | no drafts = suffix; MTP differs at the same near-tie |
| Qwen3.8-Flash-Next Q2_0 | runs (the native pack; the canonical AVX-512 pack is not run on this CPU) | 47 (0.050) | the same tokens |
| Qwen3.8-Flash-Next Coder IQ1_M | runs | 20 (0.238) | the same tokens |
| Swift 1.5 IQ2_XS | runs | 7 (0.151) | no drafts = suffix; MTP differs |
| Swift 1.5 IQ3_XXS | runs | 62 (0.058, three candidates) | differ (the cache size also differed between runs) |
| Swift 1.5 Q2_0 | runs (note) | 25 (0.273) | no drafts = suffix; MTP differs |

Note: in Swift 1.5 Q2_0, layer 13's expert tensors span both shards.
The pack index names a shard per tensor.
Packs from before 2026-10-02 say v4, newer ones XeStrata's own xs1.
xs1 is numbered apart from upstream's v&lt;N&gt;, so neither is taken for the other.

Every split from llama.cpp comes at a near-tie of the reference; after it the comparison says nothing.
The native path writes `--dump-logits` rows from the last prompt token on (its prompt is read batched, without the head).
The records above were taken before that and compare tokens only.

Where the draft modes differ, there are two causes:

- The MTP runs had fewer cached experts (the drafter takes VRAM), so some experts ran on the CPU instead of the GPU.
  From 2026-10-17 the CPU and the GPU (Intel, NVIDIA, AMD) compute the experts whose gate and up rows are i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), IQ4_XS or Q2_0 and whose down rows are IQ4_NL or Q2_0 (every layer of the four Qwen3.8 files) alike, and an expert gives the same bits on either (`canon_math.hpp`, `canon_expert.cpp`).
  The SwiGLU and the int8 scale are built from additions, multiplications and fmas only, the gate/up activations take one scale for each 256 values, and the integer sums of what shares a scale add first, then go into the GPU's lanes with fmas in the GPU's order.
  The answer stays the same when the window, the PCIe split or the tier changes move an expert between the CPU and the GPU.
  K-quant and BF16 experts (Unsloth's files, Ornith, llm-jp) are not covered.
  `XESTRATA_CANON=0` takes the CPU's former kernels (for comparisons; the GPU's stay, so the CPU's and the GPU's results then differ).
- On Qwen IQ3_XXS, the suffix run differed from the no-draft run even with the same cache.
  The CPU took its multi-token expert kernels (i-quant gate/up and IQ4_NL down) from two tokens on and ggml's single-token dot for one, so a token's rows were summed in a different order when it ran alone than when it ran in a window.
  From 2026-10-16 the CPU computes these and Q4_K, Q5_K and Q6_K with the multi-token kernels from one token on, and Q2_K, Q3_K and Q8_0 with ggml's dot at every token count. A token's rows are the same alone and in a window, and with the same cache the draft modes give bit-identical logits (the GPU side of a multi-token window added no difference before either).
  `XESTRATA_IQ_MT_MIN=N` takes the multi-token kernels from N tokens as before (for comparisons).
- On an AVX-512 CPU the i-quant grid lookups can go through one gather instruction (a port of upstream 0.2.5). The same words are loaded, so the results are bit for bit the scalar lookups'.
  It is on by default only on the performance cores of a CPU whose CPUID reports AVX-VNNI and hybrid (`cpu_gather_fast`; never a vendor name or a model number), and off on Zen 4 and Zen 5, whose gathers are microcoded and slow. `STRATA_IQ_GATHER=1` / `0` force either.
  With gathers on, an AVX-512 CPU computes one token's gate and up rows of an IQ3_XXS or IQ3_S expert on the exact rows (`iq512x_rows`), bit for bit ggml's single-token dot. The first use checks them against ggml and leaves them out when they differ. `STRATA_NO_IQ512X1=1` turns them off.
  The layers the canonical rows take (this fork's default) use neither.

### Why outputs change from run to run

Which experts run on the CPU follows the cache size, and that changes the output's last bits.
`auto` sizes the cache from the free VRAM, so free VRAM moving between starts moves it by a slot or two and can change the output.
Rounding it down to 64 slots gave every start on a machine the same cache, but it slowed the RTX 4070's decode by 3-4%, so it is not rounded.
Setup's warm-up instead writes the VRAM free at its start, less 32 MiB, into the run config (`--vram-free-mib`): the engine does not count more free at its start than that, so a start with a little more free VRAM gets the same cache (on the B70 it moved by about 20 MiB between starts, 15 slots). A start with less free gets a smaller cache.
When the same output is needed (comparisons across machines or settings too), fix it with `--expert-cache N`.

The dense products' path changes from start to start too.
The prompt's and the verify windows' dense products are timed at start per shape (kind, the rows' power-of-two class, N, K) against oneMath's, and take XeStrata's kernels only where they are 5% faster.
The library's speed moves by up to 2x from start to start (RX 9060 XT, 4096 x 320 x 10240 in BF16: rocBLAS 13.1 to 25.5 TFLOPS, XeStrata's kernels 16.8 to 21.3), and a class that changes sides changes the output's last bits (the same binary and settings split a 64K greedy answer at token 18).
The library's fast and slow states gave the same bits (`XESTRATA_BLAS=1`'s two runs matched for the first 48 windows).

The verify windows' sizes change from start to start too.
`--spec-window auto` sizes each window from round times measured per size (wall clock), and `--suffix-draft` widens a window past `--spec` at a repeated position.
A window's size is part of its rows' computation: the same position's row gave different argmaxes in a 3-token and a 4-token window (XeStrata's own kernels alone too), so the last bits move with the sizes.

A run whose answer must be the same every time (comparisons across machines or settings, the md5 watch) fixes all three (RX 9060 XT, 64K):

- `XESTRATA_NO_BLAS=1`: every dense product on XeStrata's own kernels (the library is not timed).
- `--spec-window min-p --spec-min-p 0`: every window at `--spec`'s size (no measured times).
- `--suffix-draft 0`: the suffix drafts do not widen a window.

The three gave the same answer in five 64K A/A runs (2026-11-14).
Prefill ran at 890 to 906 tokens/s and decode at 34.2 to 34.9 (the default: 962 to 977 and 37.5 to 40.7), 6 to 7% and 8 to 10% slower, so the default keeps the measured path for speed.

In a short prompt (a chunk whose experts the CPU shares) the CPU's share is measured chunk by chunk, and its movement changes the answer too (the CPU and the GPU round an expert's rows differently).
`XESTRATA_EXACT=1` computes the experts' rows in the same fixed-point integer sums on the CPU and the GPU, so the answer stays as it is when the share moves (Qwen3.8 IQ3_XXS on Strix Halo: five 1K greedy runs gave one answer, against four in five by default).
It costs the 1K prefill about 7% and decode about 3%, so it is not the default.

### The output head's VRAM refusal

Sometimes the upload of the output head is refused VRAM at start.
About 27 GiB is free then, and it is always the first device allocation after the arena is registered for device copies.
The same settings then start normally.
On the development machine it happened 3 times in about 120 starts.

### The VRAM reserve on a small card

The default reserve is a 32nd of the device's memory, between 700 MiB and 768 MiB (the same expression as the plain engine's: core::vram_room; a 16 GiB card takes the 700 MiB floor, a card past 24 GiB the 768 MiB ceiling). On a small card (upstream #496) that 700 MiB can leave the cache too few slots to lend the prefill path a 256-token chunk.
The engine then lowers the reserve to what leaves that many:
down to 300 MiB, and not below a reserve given with `--vram-reserve-mib`.
When even that is not enough, the start stops and says how many MiB are short and what makes room.
Checked with `XESTRATA_VRAM_LIMIT_MIB`:
at 4,608 MiB (IQ2_XS, 32K, MTP) the reserve became 482 MiB, leaving the 368 slots it needs;
at 4,096 MiB the start stopped 330 MiB short.

## Splitting the missed experts between the CPU and PCIe

In a verify window the experts missing from VRAM are computed by the CPU or read over PCIe and computed by the GPU.
How many go each way is chosen from times measured at start (after [Project Maya](https://github.com/mw00/project-maya)'s CPU lane; the code is written anew).
Before, it was a share from the link's speed alone (0.55 from 20 GB/s, below that in proportion).

- Measured: the CPU pool's time for an expert (64 taken in turn, past the CPU's cache), the window's copy kernel (`fetch_blobs`) reading one over PCIe,
  the window's expert kernel computing one from VRAM, and the memory's rate as the CPU reads experts.
- Sharing the memory: the CPU and PCIe read the same memory; when their rates together pass the memory's, both are taken as slowed by that factor.
  On the B70 that gives 0.13 ms an expert over PCIe (0.066 alone), as the decode's waits work out.
  The memory's rate is the fastest of five readings 100 ms apart, taken once the kernels' preload thread is done, and in generate before the prompt is read.
  A single reading beside other work came out up to 3x low, and on the RX 9060 XT some starts then gave the CPU every miss, the 64K decode at 21 tok/s (38-41 once steady).
- The split: for each group of a window, the GPU computes its VRAM hits, then (beside them where the window's fetch branch runs) reads and computes the PCIe experts,
  and the CPU computes the rest; the number read over PCIe makes the later side earliest.
  Experts go over PCIe only when that is at least 10% earlier than the CPU taking them all.
- Refined from the decode: the CPU's time at start is measured a token at a time, and the window's pool calls can run slower (1.27-1.29x on the RX 9060 XT, 3.5x beside a busy host).
  The decode's calls are set against the time the split expected for them, and when they are more than 15% off, the CPU's times are scaled by the ratio (after 512 calls with experts on the CPU, then 1,024 and 2,048 more, three updates at most; as upstream's PcieAuto refines its share).
  On the RX 9060 XT, IQ3_XXS decodes at 52.2 instead of 50.3 tok/s at 1K, 51.3 instead of 48.5 at 64K and 44.7 instead of 42.5 at 262K; on the B70 and the RTX 4070, whose times at start match the decode's, nothing changes. `XESTRATA_PCIE_SPLIT_REFINE=0` keeps the times taken at start.
- **The arena**: on Level Zero, GPU kernels cannot read the arena registered for device copies.
  Only when the split reads experts over PCIe, the arena moves into host USM a layer at a time (about 7.5 s for IQ3_XXS's 40 GB). `XESTRATA_ARENA_HOST_USM` copies 16 MiB to the GPU from both places at start and takes host USM only when it is 2% faster (a tie keeps the mapping, whose pages the OS can take back); 0 or 1 fixes it.
- **The wait before READY**: the engine waits, before it says READY, until the kernel has stopped moving host pages (`pgmigrate_success` in `/proc/vmstat` below 10,000 pages a second for 2 seconds, at most 30 seconds; Linux only).
  The compaction right after the load can move the registered arena's pages as well, so it is over before the first request. `XESTRATA_SETTLE_S` sets the most seconds, 0 no wait.
- **The share stays**: with `--pcie-frac` (also as `--calibrate` saved it), over a layer split, with `--pcie-mode dma` or `direct`, and when the times cannot be measured.

The RTX 4070 (PCIe 4.0 x4) now computes every miss on the CPU: IQ3_XXS 32K 49.9 -> 57-58.6 tok/s, UD-Q4_K_XL 32K 22.0 -> 25.7.
The B70 keeps every miss on the CPU, as before; the RX 9060 XT reads 1.0 instead of 4.7 experts a layer over PCIe; neither changes speed.

## Images

Images are available only when chosen in setup (off by default).
When they are, the image encoder runs on the GPU by default (`./setup.sh --vision yes` or `gpu`).
The encoder is XeStrata's own vision encoder (shared with the image engine, `src/core/vision.cpp`: Qwen3-VL's ViT and merger from the model's mmproj), and one program built with the engine (`xestrata-vision`) runs it on the GPU (`--gpu`) or on the CPU.
When it cannot run on the GPU, the CPU encoder takes over; `--vision cpu` uses the CPU encoder alone.
The CPU encoder makes the weights int8 when it loads them, quantizes the activations a row at a time, and computes with XeStrata's int8 product for the CPU (AVX2, AVX-VNNI or AVX-512 VNNI, chosen from what the CPU reports).
Both encoders make a picture into the grid llama.cpp's mtmd makes of it (its size rule and its black border).
Every model that runs was checked with images:
two grid shapes, two images in one request, and a conversation that sends the image again and reuses its cache.

It takes the GPU by its PCI address (`xestrata-vision --gpu --gpu-pci`, from the config's `vision.gpu_pci`):
the first GPU can be the processor's graphics or another card.
The GPU encoder encodes about 20× faster than the CPU encoder (8 threads; a 1,024-token picture in 0.2–0.3 s on an RX 9060 XT, in 5.3 s on a Ryzen 7 5700X), and its embeddings repeat bit for bit.
The CPU encoder is about twice as fast as the CPU encoder before it (llama.cpp's mtmd: 10.2–11.2 s on the same 5700X with 8 threads; 5.3 s for a 1,024-token picture, 1.1 s for a 300-token one), and its embeddings have a mean cosine of 0.9964 per image token to mtmd's.
The answers to 36 questions are 18 at 300 tokens and 28 at 1,024 (19 and 26 in BF16).
With the environment variable `XESTRATA_VISION_CPU_I8=0` the CPU encoder's products are BF16 (weights BF16, activations FP32), about twice as slow (2.5 s for 300 tokens, 9.4 s for 1,024 on the same 5700X), and the mean cosine to mtmd's rises to 0.9998.
(The SYCL build of the contrib-icpx mode, ggml-sycl with oneMKL, was removed with that mode on 2026-10-15.)

The server starts the encoders in this order until one is ready:

1. the GPU encoder
1. the CPU encoder (the config's `vision.fallback`)

The console and `/v1/status` (`vision.encoder`, `vision.fallback`) say which one serves and why the ones before it did not start.
When none starts, or the serving encoder stops later, the server keeps serving text and `vision.error` says why.

## The IQ2_XS file's tensors

The frozen model inventory records the Hugging Face revision and the SHA-256 of each complete GGUF header.
The tensor CSV records every tensor's actual type, shape, offset and byte size.
Only headers were fetched for that inventory; a header prefix is not a usable model shard.
Generation with the complete model, the prefill path, MTP and prompt-lookup drafts, the server, and a 26k-token prompt with KV streaming were checked
with IQ2_XS too.
Greedy tokens were compared with llama.cpp on the CPU.

The `IQ2_XS` distribution at the recorded revision holds 1,224 tensors in 12 storage types, with **no tensor stored as IQ2_XS**.
The name describes the quantization budget of a mixed-precision model.

| Tensor role | Observed storage | Required operations and reference |
| --- | --- | --- |
| Routed expert gate and up | IQ2_S in 34 layers, IQ2_XXS in 11, IQ1_M in 3 | Per-format decode, activation quantization, selected rows/GEMV and batched GEMM; pinned ggml `to_float` and CPU FP64 math |
| Routed expert down | Q2_0 in all 48 layers | Native Q2_0 decode/dot and CPU AVX2 path; the same pinned ggml expert oracle |
| Quantized dense/shared expert weights | IQ3_S, IQ4_XS, IQ4_NL, Q6_K, Q8_0, Q2_0 | Per-type decode, dense GEMV/GEMM and SwiGLU; pinned ggml plus FP64 accumulation |
| Token embedding and output head | IQ4_XS | Row decode, projection, sampling; pinned ggml decode and host arithmetic |
| HC/router/SSM/indexer/PLE projections | BF16 | BF16 activation rounding and projection; existing BF16/GR/router/GDN/QSA parity |
| Norms, biases, recurrence parameters | F32; PLE convolution F16 | RMS, gate, convolution, recurrence, indexing; existing host references |
| PLE n-gram table, second shard | IQ4_NL | Integer n-gram hash, selected row reads/decode; existing PLE vectors and actual table rows |

The native expert oracle in `src/kernels/native_expert_parity.cpp` uses ggml dequantization and host FP64 dot products before comparing the CPU and GPU paths.
On the layers of the types above, it also checks that the CPU's rows and the GPU's are the same bits, the tokens at once and one at a time.
Its per-expert relative L1 bound of `3e-2` belongs to that comparison and is not a universal kernel tolerance.
The GPU's q8_1 activation contract and the CPU's activations (`canon_expert.cpp`'s form for the experts of the types above, ggml's `vec_dot_type` for the others) stay explicit.

## Validation inventory

| Tests and assets | Status and limits |
| --- | --- |
| `xestrata-device --selftest`, `elementwise_parity` | Ported; pass on the B70. The device selftest checks allocation, alignment and capacity, not numerical readback |
| `gguf_reader_test`, `suffix_drafter_test`, `controller_test`, `draft_policy_test`, `conv_cache_test` | Pass with the current toolchain; they do not establish full engine integration |
| `s_gemv_parity`, `s_gemv_q8k_parity` | Ported, registered in CTest, pass on the B70; `--bench` also checks `s_gemv_split`, `s2_gemv_quads` and `s2_gemv_fast` against the naive kernel |
| `dequant_s2_parity`, `s2_gemv_parity`, `s2_gemv_q8_parity` | Ported, registered in CTest, pass on the B70 |
| `rope_parity`, `router_top10_parity`, `bf16_gemv_parity`, `quantize_act_parity`, `qsa_parity`, `kv_q8_parity`, `kv_q4_parity`, `kv_stream_parity`, `gdn_parity`, `gr_parity`, `cvec_parity` | Ported, registered in CTest, pass on the B70 |
| `shared_expert_parity` | Ported, registered in CTest, passes on the B70, including the SYCL-graph replay of the native scalar gate |
| `sampler_parity` | Ported, registered in CTest, passes on the B70 |
| `qsa_prompt_attn_parity` | The existing FP64 reference and FP32 baseline, ported to SYCL (built, not a CTest case: it is also a benchmark). The XMX kernel passes it at int8 and FP16 KV, the tensor-core one at INT8, FP16 and K8V4 (Q4_0 skipped); without the matrix engines the caller keeps `qsa_decode_attn_batch` |
| `native_moe`, `native_gdn`, `native_gdn_preprocess`, `native_ple_postops`, `native_qsa`, `native_qsa_score`, `native_qsa_indexer`, `native_flash_attn`, `qsa_select`, `fused_gdn` (no in-tree parity) | Probes against ggml-cpu at the pinned commit pass on the B70; not registered in CTest |
| `native_expert_parity`, `dequant_bf16_test` | Ported, built with `STRATA_NATIVE_EXPERTS`, not registered (they need the model shards). Pass on the B70 with the shards of every model under [Models](#models-on-the-b70) |
| `iq_parity` | Ported and built, not registered. `tools/iq_fixture.py` writes `logs/iq_fixture` from ranged reads of the pinned model revision. All 10 formats pass. Q6_K/Q8_0 are not in its list |
| `ple_parity` | Has the checked-in `ple_oracle_vectors.inc`; full checks also need the actual table and reference artifacts |
| CPU expert/pool tests and `pool_stress` | Not in this inventory: the canonical expert tests need AVX-512 and/or a pack. The AVX-512 paths run under Intel SDE as AGENTS.md says |
| `serve.test_server`, `serve.test_detok`, `serve.test_mcp` | Pass with the mock engine |
| `tools/test_iq_pack.py`, `tools/test_shards.py`, `tools/test_calibrate.py` | Pass under `python -m unittest` (2026-10-04) |
| `src/ngram/ple_reader_test.cpp`, `src/platform/memory_test.cpp` | Built again; `ple_reader_selftest` passes, `platform_memory_test` fails under the 8 MiB memlock limit. Neither is evidence for the registered arena |

## Upstream settings not remeasured on Xe

These settings were chosen by upstream Strata on CUDA, mostly on a Ryzen 5 7600 with an RTX 5070.
XeStrata uses them as they are; only some have been tuned on Xe.

| Source | Setting | On Xe |
| --- | --- | --- |
| `src/program/generate.cpp` | Native missed-expert PCIe share 0.55 (canonical 0.2), scaled by min(1, link GB/s / 20), the link read as the best of four 256 MiB bursts | On the new development machine 0.15 was 2–4% faster and every larger share slower; the measurement does not support 0.55 |
| `tools/calibrate.py` | Baseline Ryzen 5 7600 + RTX 5070; PCIe candidates 0/0.2/0.35/0.55/0.75, draft floor 0.3/0.5/0.7, worker candidates; interleaved confirmation requires >3% gain | Candidates and baseline unchanged from upstream |
| `setup.py` | `--spec 4`, `--spec-min-p 0.5`, `--expert-cache auto`, `--prefill auto` | `--prefill auto` now picks chunks up to 32768 tokens; a chunk that does not fit with the default ring takes a 96-slot ring (upstream #583; IQ3_S on the B70 limited to 8 GB: 8K and 32K prompts 1.5-2x); one that still does not fit is planned again with the int8 products' group scratch (GU, H, Hq) sized for one group's rows instead of the chunk's (RTX 4070, IQ3_XXS 32K: the chunk 8192 -> 16384, prefill 1,194 -> 2,058 tok/s; a group's tile shape rounds its sums, so the answer can differ a little from the uncapped run's); the window's size comes from the output per ms at the measured window times and the corrected probabilities, not from the `--spec-min-p` floor (`--spec-window auto`, [DETAILS](DETAILS.md#tuning-for-your-pc---calibrate)); the rest as upstream |
| `src/program/generate.cpp` | the VRAM reserve (a 32nd of the device's memory, 700 to 768 MiB; down to 300 on a small card); prefill borrowing and chunk selection; cache adaptation every 4 rounds and up to 96 swaps | the reserve's size now comes from the device's report (upstream keeps it at a fixed 700 MiB); the rest as upstream |
| `src/program/generate.cpp` and the CPU pool | Physical-core worker heuristic plus host worker; cache-hit pokes and graph/doorbell scheduling | The worker count was measured on the new machine: 7 to 19 workers decode equally fast, so the default stays |
| `src/kernels/cpu/iq_avx512.cpp` | Software prefetch distance and AVX-512-specific tuning; the IQ4_XS gate/up rows in 512-bit lanes (upstream 55dc17697, on by default; `XESTRATA_IQ512_IQ4XS=0` turns them off) | Not measured: the development machine has no AVX-512. By llvm-mca, the IQ4_XS rows take 35.3 cycles a 256-value block at one token (ggml's dot 31.8, -11%), 41.0 at two (63.6: +35%) and 54.3 at four (127.2: +57%) |
