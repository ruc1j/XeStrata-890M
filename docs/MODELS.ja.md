<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# モデルの一覧と選び方

[English](MODELS.md) | 日本語

`xestrata --setup` が扱うすべてのモデルと、自動推薦の決まり・必要メモリの目安をまとめています。
**迷ったら `xestrata --setup` の質問でそのまま Enter を押してください。**

## 自動推薦の優先順と尋ね方

1. **複数 GPU 構成（2 枚以上で収容可能なとき）**: **SC117 Swift**（`IQ3_S` → `IQ3_XXS`）を最優先します。
1. **通常の構成**: PC に収まる最初の系統を、次の順で勧めます（Hugging Face が 401 を返す系統は自動スキップします）。
   1. **Sync**（XS / S / M）
   1. **Qwen3.8-27B YASAKANI Loop QSA**（`qwen38-yasakani-loop-qsa`）
   1. **SenseNova-Loop-9B (QSA)**
   1. **Qwen3.5-2B**（GPU なし・CPU のみでも動作）
1. **手動選択専用（初回自動推薦には含めない）**: Signal-2-Flash-Next、ERNIE-5.5、GigaChat 4 37B-A4B、Edge0、Usuzumi-Inkling-2-Mini-A2.5B (v2)、Suzume-1Bv0（Original / SFT）。

- **3 種バッジ**: モデル一覧は **`[画像入力対応]`** / **`[テキスト専用]`** / **`[画像生成専用・LLMなし]`** で機能を表示します。テキストモデルを入れずに画像・動画・道具だけを使う **`image-only`** も選べます。
- **既定 ON の拡張**: 適用可能なモデルでは、QSA・Loop・LLKV・拒否の方向の除去（`--refusal-removal`）・Twindex（`.twx`）自動チューニングがいずれも既定で有効になります。ただし、統合 GPU の AMD の GPU（890M など）では、Qwen3.8-Flash-Next の系統の Loop は `--loop on` を付けたときだけ入ります。すでに非検閲済みのモデルでは 4 層ガードが `cvec` の二重適用を防ぎます。
- **量子化サイズの選び方**: モデル → 版 → 配布元 → サイズの順に尋ねます。GSQ-RCO 系は収まれば `IQ3_S`、次に `IQ3_XXS`、それ以外は収まるうち最高品質を選びます（Ryzen AI Max + RAM 80 GB 以上では `UD-IQ4_XS`）。
- **追加導入と手元 GGUF**: 別のモデルの追加も `xestrata --setup` で行います。手元の GGUF は `xestrata --setup --gguf <ファイル> --name <名前>` で登録できます（[DETAILS](DETAILS.ja.md#手元の-gguf-から入れる--gguf)）。

## Qwen3.8-Flash-Next（125B MoE）

エキスパートは RAM に置き、GPU・CPU・SSD で分担します（[しくみ](../README.ja.md#しくみ)）。ダウンロードと RAM の単位は GB（Sync のみ GiB）。

| 系統 | サイズ | ダウンロード | RAM 目安 | 特徴 |
| --- | --- | ---: | ---: | --- |
| 元のモデル / Swift 1.5 | **Q2_0** | 66 GB | 48 GB | 最速・高品質 |
| 元のモデル / Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | Q2_0 に近い速度でやや高品質 |
| 元のモデル / Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | バランス良好・非常に高品質 |
| 元のモデル / Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | 元モデル同等品質 |
| Coder | **IQ1_M** | 58 GB | 32 GB | コード特化・高速（コード外は弱め） |
| Signal-2（Gyro） | **S** | 59.5 GB | 36 GB（合計 38 GB） | 手動選択専用・画像入力対応（TQK6/7） |
| Sync | **Sync-XS / S / M** | 58 / 62 / 68 GB | 24 / 32 / 48 GiB | `bih3` 混合ビットパック。通常推薦 1 位 |
| Gyro | **Gyro-S / M / L** | 58 / 92 / 108 GB | 36 / 43 / 59 GB | RAM 不足分を VRAM で補完 |
| Gyro-Coder | **Coder / Coder-L** | 76 / 84 GB | 26 / 35 GB | コード特化の Gyro 量子化 |
| Unsloth | **UD-Q2_0〜UD-Q3_K_XL** | 71〜90 GB | 48 GB | Dynamic v3.1。RAM 61〜80 GB 未満で減速 |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | RAM 84 GB 未満で減速。IQ3_S より高品質 |
| Unsloth（実験的） | **UD-Q4_K_XL〜Q8_0** | 111〜188 GB | 48〜136 GB | 大容量 RAM 向け |
| AtomicChat | **AD-4.27bpw / AD-5.00bpw** | 94 / 110 GB | 61 GB | IQ3_S 相当の速度・品質（AD-3.84bpw は非対応） |

- **主な配布元**: [ISTA-DASLab（元モデル / Coder）](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、[UkisAI（Swift 1.5）](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、[hiruhiru2005 / sync-strata（Sync）](https://huggingface.co/sync-strata/Sync-M)、[agentionai（Signal-2 / Gyro）](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)、[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)、[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF)。
- **非検閲済み版**: [SC117（Swift 1.5 / 元モデル）](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)・[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF) は重みに非検閲が反映済みのため、`cvec` は自動で抑止されます。
- **自動取得される補助ファイル**: 非検閲未済の系統では [MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)（`cvec`）と [MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)（`.twx`）を SHA-256 検証付きで自動取得します。

## Qwen3.8-27B（通常・QSA・Looped・Looped + QSA）

Qwen の 27B 密モデル（64 層: GatedDeltaNet 48 層 + 全注意 16 層、256K 文脈、**`[画像入力対応]`**、Apache-2.0）。
`xestrata --setup` の `qwen3.8-27b` 配下で **4 配布元**（YASAKANI `.yskn` / IQR-V4 `.rad` v2 / Unsloth GGUF / ConceptCountry GGUF）× **4 系統**（`original` / `qsa` / `loop` / `loop-qsa`）を選べ、同じベース重みを共有します。**YASAKANI Loop QSA** が通常推薦 2 位です。

| 系統 | 構成 | 追加ファイル | 特徴 |
| --- | --- | --- | --- |
| **original** | 通常の 64 層密モデル | なし | ベースライン（MTP / DFlash 2 下書き対応） |
| **qsa** | 全注意 16 層に QSA を適用 | `qsa-indexers.safetensors`（約 210 MB） | 長文 prefill / decode を高速化 |
| **loop** | 核の 16 層（24..39）を 3 周実行 | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B アダプター + 較正済み MTP |
| **loop-qsa** | Looped（3 周）+ QSA 併用（既定） | 上の両方 | pass 独立の KV / GDN / QSA 状態 + Twindex `.twx` |

- 全系統で MTP・Twindex `.twx`（[MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)）・拒否除去 `cvec`（[MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal)、既定スケール `:1.3`）が有効になります。
- 直接エンジンを指定する場合は `--qsa-indexer`、`--loop-ckpt`、`--loop-passes <1|2|3>`、`--mtp-safetensors`、`XESTRATA_QSA_MODE=all|pre_loop|off` を使います。Looped モードは KV が約 +50% 増え、長文で収まらない場合は `--kv-resident auto` でストリーミングします。

## Inkling-2-Mini

Thinking Machines の 1.8B 稼働モデル（128 エキスパート、3 周ループ、混合注意、**`[画像入力対応]`**）。
5 配布元を選べ、いずれも **QSA**・**Twindex `.twx`**（[MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)）・拒否除去 `cvec`（[MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)）が既定 ON です。

| 配布元 | 形式・大きさ | 特徴 |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2（14.43 GiB） | トークナイザ・テンプレート・Vision を単一ファイルに収録 |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | トレリス量子化 + Vision + `mtp_d4` 投機 + QSA |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF（`UD-Q4_K_XL` 等） | `dspark` 下書き + `mmproj` 画像入力 |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | `dspark` 下書き + `mmproj` 画像入力 |
| **[公式 `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20`（22.5 GiB〜） / `SQ-15`（17.9 GiB〜） / `SQ-10`（14.3 GiB〜） | NVFP4 / MXFP8・4〜5 bit・2〜3 bit パック |

## そのほかの主要モデル

| モデル | パラメーター | RAM / VRAM 目安 | 特徴・備考 |
| --- | --- | --- | --- |
| **SenseNova-Loop-9B (QSA)** | 9B（密・32 層 × 56 通過） | VRAM 20 GB で Q5_K_M | **`[画像入力対応]`**・512K 文脈・Apache-2.0。通常推薦 3 位。公式 QSA GGUF + Twindex `.twx` |
| **Qwen4-35B-A3B** | 35B（稼働 3B・40 層・256 エキスパート） | RAM 16〜48 GB（MIX1 `.mix`: 4〜16 GB VRAM ハイブリッド〜32 GB 全常駐 / `UD-Q4_K_XL` で 30 GB） | **`[画像入力対応]`**・256K 文脈・Apache-2.0（`qwen4exp`: PLE + GDN + QSA + HC）。[MIX1 `.mix`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-MIX1)（`mix-xs` 10.4 GiB / `mix-s` 12.4 GiB / `mix-m` 15.2 GiB は `PLE-IQ4_NL`、`mix-l` 18.9 GiB / `mix-xl` 27.0 GiB は `PLE-Q8_0` を自動ペアリング）・[Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)・[AtomicChat AD GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)（`Quality` / `v2` 含む）+ 専用 MTP / DFly2-KV + [Twindex `.twx`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Twindex) + 拒否除去 `cvec`（[MistVVK/Qwen4-35B-A3B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Refusal-Removal)、SC117 `P3` Rank-2 split・L8–L33・既定スケール `:1.0`）+ [Loop アダプター](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)（`--loop`、MTP 有効/無効は起動時計測と実行時ガードで自動調整） |
| **Usuzumi-Inkling-2-Mini-A2.5B (v2)** | MoE（CED-MoE） | 8 GB RAM + VRAM | 手動選択専用・Apache-2.0・**`[画像入力対応]`**。`CED θ=0.22` + Coda-Preserving LLKV + QSA v3 既定 ON（非検閲済みのため `cvec` 非適用） |
| **ERNIE-5.5** | MoE | NVMe 3 階層ストリーミング対応 | 手動選択専用。Maya-XS/S/M（Maya-GGUF + DSpark）・IndrasMirror（10 分割非検閲 GGUF）・公式 MXFP4 safetensors |
| **Edge0** | 145B / 120B（Latent MoE） | ディスク 86〜105 GB | 手動選択専用（`--family edge0 --agree-edge0`）。**`[画像入力対応]`** + 拒否除去 `cvec` 既定 ON |
| **GigaChat 4 37B-A4B** | 37B（稼働 4B） | RAM 24〜77 GB | 手動選択専用。GDN + MLA/DSA 混在・1M 文脈・MTP 対応（個人非商用ライセンス） |
| **Ornith-1.5** | 35B（稼働 3B） | RAM 21〜80 GB | **`[画像入力対応]`**。小 RAM PC 向け |
| **llm-jp-4.1** | 32B（稼働 3B） | RAM 30〜73 GB | 日本語・英語向け思考モデル |
| **Qwen3.6-35B-A3B** | 35B（稼働 3B） | RAM 31〜46 GB | **`[画像入力対応]`**。小 RAM PC 向け思考モデル |
| **Qwen3.5-9B** | 9B（密） | RAM 8 GB + VRAM 8〜20 GB | **`[画像入力対応]`**。全重みを GPU 常駐 |
| **Qwen3.5-2B / 0.8B** | 2B / 0.8B（密） | RAM 4〜8 GB / VRAM 2〜6 GB | **`[画像入力対応]`**（CPU 専用時はテキスト限定）。通常推薦 4 位 |
| **Suzume-1Bv0 / Suzume-1Bv0-SFT** | 1.2B（密・18 層） | VRAM 約 3 GB | 手動選択専用・**`[テキスト専用]`**・MIT。[Suzume-1Bv0](https://huggingface.co/summerAIO/Suzume-1Bv0) / [Suzume-1Bv0-SFT](https://huggingface.co/summerAIO/Suzume-1Bv0-SFT) の公式 BF16 safetensors を直接読込。Reservoir 12 層 + SWA-512 6 層 + CausalSDAMemory + TokenBinding、日英バイリンガル、推奨サンプリング（`no_repeat_ngram_size=3` 含む）既定適用 |
| **GLM-5.3-Flash** | 320B（稼働 18B） | RAM + VRAM 101〜165 GB | 大容量 RAM PC 向け思考モデル |

## Qwen4-35B-A3B

`qwen4exp` の q4_lite の形のモデルです（35B、稼働 3B、エキスパート 256）。setup ではまだ選べないので、次の手順で動かします。

勧める組み合わせは [yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF)（UD-Q4_K_XL）と、Unsloth が 2026-12-07 に差し替えた MTP ブロックです。
元の Qwen4-35B-A3B は、日本語の答えに簡体字、ハングル、英単語が混ざることがあります（下の計測）。
Enpitsu-JA は出力の重みを直してこの混入を減らした、個人による非公式の派生版です。拒否しにくくした版をもとに作られているので、使う前にモデルカードを読んでください。
元の重みのまま使うときは、[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) から量子化を 1 つ選びます。手順は同じです。
Enpitsu-JA の日本語向けの変更は出力の head だけにあるので、ほかのビルドに移せます（[Enpitsu-JA の出力の head を移す](#enpitsu-ja-の出力の-head-を移す)）。

1. エンジンを q4_lite の形でビルドします（`-DSTRATA_GEOMETRY=q4_lite`、たとえば `build/free-q4lite` にターゲット `xestrata-engine`）。
   形はコンパイルのときに決まるので、このエンジンでは Qwen3.8-Flash-Next を動かせません。
1. モデルの 2 つのシャードを取ります。
   Enpitsu-JA の UD-Q4_K_XL は 24.7 GB と 11.5 GB、Unsloth の UD-IQ4_XS は 20.5 GB と 11.5 GB です。
   シャード 2 は PLE の表で、Enpitsu-JA と Unsloth で同じファイルです。
1. 公開されたファイルは llama.cpp の配置です（幹の 40 層とファイルの中の MTP ブロック、まとめたテンソル）。
   `python3 tools/qwen4_split_gguf.py --gguf <シャード 1> --out <幹のファイル>` で、エンジンが読む幹だけのファイルを書きます（UD-Q4_K_XL で 24.1 GB、UD-IQ4_XS で 19.9 GB）。
   PLE の表はシャード 2 に残り、エンジンは `--ple-gguf` で読みます。
1. `python3 tools/qwen4_mtp_rt.py --gguf <MTP ブロックのあるファイル> --out <MTP のフォルダ>` で、MTP ブロックから、下書きの層が読むファイルを書きます（約 290 MB）。
   `--gguf` には、Unsloth のリポジトリの `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf`（1.7 GB）を渡します。2026-12-07 に差し替えられた MTP ブロックを収めたファイルで、古い MTP ブロックより下書きが多く採用されます。
   Enpitsu-JA のシャード 1 と、2026-12-07 より前に取った Unsloth のシャード 1 に入っているのは、古い MTP ブロックです。`--gguf` にシャード 1 を渡すと、その中の MTP ブロックから書きます。
   幹のファイルには MTP ブロックが入りません。幹のファイルと MTP のフォルダを書いたあと、シャード 1 は要りません。
1. pack とエキスパートのプロファイルを作ります。
   `python3 tools/iq_pack.py --gguf <幹のファイル> --out <pack> --compat-bf16` と、
   `python3 tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out <pack>/expert-profile.bin` です。
1. エンジンには `--pack <pack> --native <幹のファイル> --native-dense-gguf <幹のファイル> --ple-gguf <シャード 2>
   --expert-profile <pack>/expert-profile.bin --expert-cache 10240 --mtp <MTP のフォルダ> --spec 4 --spec-min-p 0.5
   --mtp-hnorm pooled --prefill auto --kv int8` を渡します。
   内蔵 GPU では `--mtp-hnorm` の既定が Flash-Next に合わせた stream です。この手順では pooled を渡します（新しい MTP ブロックでは、どちらでも速さは変わりませんでした）。
   MTP を使わないときは、`--mtp`、`--spec-min-p`、`--mtp-hnorm` を省き、`--spec 2` にします。native の pack には `--spec` が 2 以上要ります。
   `--native-dense-gguf` を省くと、`--ple-gguf` のファイルも密なテンソルとして読まれ、同じテンソルが 2 つあると断られます。

Radeon 890M での速さです（エキスパートの 10,240 枠すべてを RAM に置く。decode は 6 つの会話、greedy、200 トークン）。

| モデル | decode（新しい MTP） | decode（古い MTP） | decode（MTP なし） | prefill（3,389 トークン） | prefill（14,468 トークン） |
| --- | --- | --- | --- | --- | --- |
| Enpitsu-JA の UD-Q4_K_XL | 42.1 tok/s | 38.2 tok/s | 26.9 tok/s | 608 tok/s | 598 tok/s |
| Unsloth の UD-IQ4_XS | 47.2 tok/s | 43.7 tok/s | 30.1 tok/s | 589 tok/s | 592 tok/s |

新しい MTP ブロックでは、出したトークンの 6 割ほどが下書きから採用されます。greedy の答えは MTP の新旧と有無で変わりません。

日本語の答えにほかの言語が混ざる回数も測りました。日本語の質問 20 個と英文和訳 10 個を、思考なし、指定のないサンプリング、500 トークンまでで 2 巡送り、混ざった答えを数えたものです。

| モデル | 簡体字かハングルの入った答え（30 個のうち） | 日本語の文に英単語の入った答え（30 個のうち） |
| --- | --- | --- |
| Unsloth の UD-IQ4_XS | 15 個、14 個 | 11 個、8 個 |
| Unsloth の UD-IQ4_XS、`script_guard` が `ja` | 0 個、0 個 | 12 個、9 個 |
| Enpitsu-JA の UD-Q4_K_XL | 0 個、0 個 | 0 個、2 個 |

元の重みで簡体字とハングルを止めるには、要求の `script_guard` に `ja` を指定します（[DETAILS.ja.md](DETAILS.ja.md) の「答えに他の言語の文字を混ぜない」）。英単語は止まりません。

serve は、pack のチャットテンプレートから Qwen4-35B-A3B を見分けます。このテンプレートが受ける思考の深さは off、low、high、xhigh だけなので、要求の `medium` は `high` に、`max` は `xhigh` に読み替えます。
画面と `/health` に出る段階は none、low、high、max で、既定は high です。
サンプリングを指定しない要求には、モデルカードの値を使います（思考ありは temperature 1.0、top_p 0.95、top_k 20、思考なしは 0.7、0.8、20 と presence_penalty 1.5）。
Enpitsu-JA の作者は presence_penalty を 0 か 0.5 にするよう勧めています。要求の `presence_penalty` で指定できます。上の計測では、0、0.5、1.5 のどれでも、混ざった答えは 30 個のうち 0〜2 個でした。
設定の `"effort_position": "end"` は、このモデルでは使われません。

### ISTA-DASLab の GSQ-RCO のビルド

[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) の 4 つのビルド（IQ2_S、Q2_K_XL、IQ3_XXS、IQ3_S）も、同じエンジンで動きます。
テンソルごとに量子化の型を選んだ GGUF で、エキスパートの型は層ごとに違います（gate と up は IQ1_S から IQ3_S、down は IQ1_S と IQ2_XXS から IQ3_S）。
エンジンは、どの型もファイルの量子化のまま GPU で計算します。
元の重みを量子化したものなので、日本語の答えに簡体字やハングルが混ざる点は Unsloth のビルドと変わりません。上の計測と同じ 30 個の質問を 1 巡送ると、混ざった答えは IQ2_S で 12 個、IQ3_XXS で 11 個でした。

手順は上と同じで、違うのは次の 2 点です。

- n-gram の表（PLE の表）は、ビルドとは別のファイルで配られていて、どのビルドにも同じものを使います。
  `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`（21.8 GB）か `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`（41.0 GB）を取り、エンジンの `--ple-gguf` に渡します。
  Unsloth のシャード 2（同じ表の IQ4_NL、11.5 GB）も使えます。下の表は、シャード 2 を使って測った値です。
  RAM が 64 GB の PC では、BF16 の表はエキスパートと一緒には RAM に入らないので、エンジンは表の行を SSD から読みます。
  IQ3_XXS の decode（MTP あり、なし）と 3,389 トークンの prefill は、シャード 2 で 53.7、34.5、610 tok/s、Q8_0 の表で 53.1、34.3、610 tok/s、BF16 の表で 52.8、32.9、548 tok/s でした。
  `tools/qwen4_split_gguf.py` と `tools/qwen4_mtp_rt.py` は、表をシャード 2 の名前で横に置かなくても動きます。
- MTP ブロックはシャード 1 に入っています（2026-12-07 の新しいもので、4 つのビルドで同じです）。
  `tools/qwen4_mtp_rt.py --gguf <シャード 1>` で書きます。

Radeon 890M での速さです（条件は上の表と同じ。MTP は `--spec 4`）。

| ビルド | シャード 1 | decode（MTP あり） | decode（MTP なし） | prefill（3,389 トークン） | prefill（14,468 トークン） |
| --- | --- | --- | --- | --- | --- |
| IQ2_S | 13.4 GB | 62.7 tok/s | 36.6 tok/s | 622 tok/s | 609 tok/s |
| Q2_K_XL | 14.5 GB | 55.6 tok/s | 35.4 tok/s | 621 tok/s | 612 tok/s |
| IQ3_XXS | 15.5 GB | 53.7 tok/s | 34.5 tok/s | 610 tok/s | 605 tok/s |
| IQ3_S | 16.6 GB | 53.4 tok/s | 33.0 tok/s | 607 tok/s | 604 tok/s |

greedy の答えは、どのビルドでも MTP ありとなしで同じでした。

decode の速さは、1 トークンで読む重みの量でほぼ決まります。
`python3 tools/decode_bytes.py --gguf <シャード 1 か幹のファイル>` が、その量を役割ごとに数えます（ルーターが選ぶエキスパートだけを数え、密なテンソルは全部を数えます）。
IQ2_S は 1 トークンで 2.1 GB、Unsloth の UD-IQ4_XS は 2.7 GB、Enpitsu-JA の UD-Q4_K_XL は 3.1 GB を読みます。
MTP なしの decode（36.6、30.1、26.9 tok/s）に当てると、どれも 77〜84 GB/s で読んでいる計算です。
読む量のうち、ルーターが選ぶエキスパートは 15〜22% で、残りを注意と再帰の層の射影（4 割ほど）、hyper-connection、出力の head が占めます。
GSQ-RCO のビルドが速いのは、エキスパートに加えて、これらの密なテンソルも小さいからです。

#### Enpitsu-JA の出力の head を移す

Enpitsu-JA の日本語向けの変更は、出力の head の 4 つのテンソル（`output.weight`、`output_hc_norm.weight`、`output_hc_down.weight`、`output_hc_up.weight`）だけに入っています。
`output.weight` を Enpitsu-JA と同じ型（Q6_K）で持つビルドには、この 4 つを幹のファイルにそのまま書き込めます。GSQ-RCO の Q2_K_XL、IQ3_XXS、IQ3_S と、Unsloth の UD-IQ4_XS がそうです。
`output.weight` の型が違う組み合わせ（Enpitsu-JA v2 の Q8_0 や、GSQ-RCO の IQ2_S の Q5_K など）では、`--out <新しい幹のファイル>` を渡すと、メタデータと幹のテンソルをそのままに head の 4 テンソルだけ donor の型と大きさで書き直した GGUF を作れます。
本体は書き込まれる側のビルドのままです。Enpitsu-JA がもとにしたモデルの、拒否しにくくする変更（中間の層にあります）は入りません。

1. 同じ型で上書きする場合は幹のファイルを写し（`cp --reflink=auto <幹のファイル> <写し>`）、
   `python3 tools/qwen4_output_head.py --donor <Enpitsu-JA のシャード 1> --gguf <写し>` を実行します。
   テンソルの型と場所は写しのままで、型が同じテンソルにはバイト列を、型が違う小さいテンソルには値を書きます。数秒で終わります。
   型が違う場合は写しを作らず `python3 tools/qwen4_output_head.py --donor <donor のシャード 1> --gguf <幹のファイル> --out <新しい幹のファイル>` を実行します。
1. 写し（または新しい幹のファイル）から pack を作ります（上の手順の `tools/iq_pack.py`）。pack は小さい 3 つのテンソルを自分でも持つので、head を書いたあとで作ります。
   MTP のフォルダと n-gram の表は、元のビルドのものをそのまま使います。

Radeon 890M で、GSQ-RCO の IQ3_XXS に書き込んで測りました（混ざった答えは 30 個のうちの数で、head を移したビルドは 2 巡、配布のままのビルドは 1 巡。速さの条件は上の表と同じ）。

| | 簡体字かハングルの入った答え | 日本語の文に英単語の入った答え | decode（MTP あり） | decode（MTP なし） |
| --- | --- | --- | --- | --- |
| GSQ-RCO の IQ3_XXS | 11 個 | 7 個 | 53.7 tok/s | 34.6 tok/s |
| 同じビルドに Enpitsu-JA の head | 0 個、0 個 | 0 個、0 個 | 53.6 tok/s | 34.6 tok/s |

head の大きさは変わらないので、速さも変わりません。MTP の下書きも、同じ程度に採用されます。
head を移したビルドの 60 個の答えのうち 3 個には、文脈に合わない短い断片が 1 か所ずつありました（「荊州・益州を;base=得て」など）。同じ質問では、Enpitsu-JA の答えにも同じ形の断片が出ることがあります（「益州（蜀）を;base>として」）。

head を移したビルドは、韓国語と中国語（簡体字）へ訳せなくなります。Enpitsu-JA も同じです。
3 文ずつ訳させると、韓国語は 3 文とも日本語で返り、中国語は 2 文が英語で、1 文が繁体字で返りました。配布のままのビルドは 6 文とも訳しました。
ほかの応答は、163 個の依頼（日本語と英語の答え、Python のコード、文章題、ツール呼び出し、JSON スキーマに沿った出力、思考あり、38,000 トークンの文脈）で比べて、配布のままのビルドと同じ数だけ正しく返りました。
このうち日本語の答え 84 個では、簡体字かハングルの入った答えが、配布のままのビルドで 33 個、head を移したビルドで 1 個（韓国料理の説明の中の料理の名前）です。

### upstream の `.strata` のビルド

upstream が [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) で配る Compact、Balanced、Ultra（形式は strata_v1.2）も、同じエンジンで動かせます。
エキスパートの重みは、ファイルの量子化のまま GPU で計算します。エキスパートごとに量子化が違うので、pack には 1 個ずつ大きさの違うエキスパートが並びます。

1. `.strata` のファイルを 1 つ取ります（Balanced は 22.6 GB）。PLE の表は、Unsloth のシャード 2 か、同じリポジトリの `Qwen4-35B-A3B-PLE-Q4.gguf` を使います。
1. 密なテンソルを GGUF にします。upstream のソースの `terminal/tools/qwen4_strata_to_gguf.py` を使います。
   `python3 qwen4_strata_to_gguf.py --strata <.strata> --hf-dir <トークナイザーのフォルダ> --ple-gguf <PLE の定数を持つ GGUF> --out <密なテンソルの GGUF>` です（Balanced で 3.6 GB）。
   `--hf-dir` には、リポジトリの `tokenizer/` の 3 つのファイルを `tokenizer-compat/` に、`generation_config.json` をその上に置いたフォルダを渡します。
   `--ple-gguf` はヘッダーの `qwen4exp.ple.*` を読むだけなので、上の手順 3 で書いた幹だけのファイルでも通ります。
1. pack を作ります。
   `python3 tools/iq_pack.py --gguf <密なテンソルの GGUF> --out <pack> --compat-bf16` のあと、
   `python3 tools/qwen4_strata_pack.py --strata <.strata> --out <pack>` でエキスパートを詰め直します（Balanced で 19.5 GB の `experts.v2.bin`）。
   プロファイルは `python3 tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out <pack>/expert-profile.bin` です。
   pack ができたあと、`.strata` のファイルは要りません。
1. エンジンには `--pack <pack> --native <密なテンソルの GGUF> --native-dense-gguf <密なテンソルの GGUF> --ple-gguf <PLE の表の GGUF>
   --expert-profile <pack>/expert-profile.bin --expert-cache 10240 --prefill auto --kv int8 --spec 2` を渡します。
   エキスパートはすべて GPU で計算するので、`--expert-cache` は 10240（全部）にします。
   MTP は、上の手順 4 で Unsloth のファイルから書いたフォルダがそのまま使えます（`--mtp <MTP のフォルダ> --spec 4 --spec-min-p 0.5 --mtp-hnorm pooled`）。

Radeon 890M（Balanced）では、decode が MTP ありで 38.0 tok/s、なしで 26.2 tok/s（6 つの会話、greedy、200 トークン）、
prefill が 3,389 トークンで 612 tok/s、14,468 トークンで 597 tok/s でした。greedy の答えは、MTP ありとなしで同じです。
同じファイルを upstream の単体のエンジン（HIP）で動かすと、decode が 27.3 と 23.9 tok/s、prefill が 285 と 280 tok/s でした。

## 画像・動画・翻訳モデル

- **画像生成・編集・SVG**: Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、P-H3-Image（Mode C 既定 ON）、Nemotron-Labs-Image-30B-A3B（英語特化・NVIDIA 非商用）、Tools タブの **Unlimited-SVG**（MIT）。詳細は [IMAGE.ja.md](IMAGE.ja.md)。
- **翻訳**: PLaMo 3 Translate（2B / 0.8B / 8B）。詳細は [TRANSLATE.ja.md](TRANSLATE.ja.md)。
- **ライセンス**: 各モデルには配布元のライセンスが適用されます（[DETAILS のクレジット](DETAILS.ja.md#クレジットとライセンス)・[NOTICE](../NOTICE)）。
