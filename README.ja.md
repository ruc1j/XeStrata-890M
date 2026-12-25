<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata-890M

[English](README.md) | 日本語

**XeStrata-890M は、[XeStrata](https://github.com/MistVVK/XeStrata) を AMD Radeon 890M（Ryzen AI 9 HX 370 の内蔵 GPU、gfx1150、RDNA3.5）向けに徹底最適化したフォークです。**
64 GB のユニファイドメモリを積んだノート PC 1 台で、1,250 億パラメーターの **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** や 350 億パラメーターの **Qwen4-35B-A3B** を実用速度で動かします。

> [!NOTE]
> このフォークの対象は **AMD Radeon 890M（gfx1150）+ RAM 64 GB + Fedora 44 / 45** に限定しています。ほかの GPU（Intel Arc・NVIDIA・ディスクリート AMD など）や他ディストリビューションでは元の [XeStrata](https://github.com/MistVVK/XeStrata) を利用してください。

## 890M での速さ

測定環境: Ryzen AI 9 HX 370 / Radeon 890M / RAM 64 GB / Fedora 45（ROCm 7.2.2）/ APU 電力 28 W（既定）。GPU を 50 °C 未満に冷まして交互に測定しています（2026-12-10〜12-12。Qwen4-35B-A3B の表は 2026-12-25）。

### Qwen3.8-Flash-Next（IQ2_XS、全 24,576 エキスパート RAM 常駐）

| 項目 | 元の XeStrata（`xe0.2.23-3`） | XeStrata-890M（`xe0.2.29-3`） |
| --- | ---: | ---: |
| decode（短い会話 6 つ、200 トークン、greedy、3 周平均） | 25.5 tok/s | **43.9 tok/s** |
| decode（短い会話 6 つ、400 トークン、temp 0.7、2 周平均） | — | **40.6 tok/s** |
| prefill 3,378 トークン（2 回平均） | 12.3 s（275 tok/s） | **10.0 s（338 tok/s）** |
| 起動時間（全エキスパート常駐まで） | — | **30 s** |

元の XeStrata の列は `xe0.2.23-3`（`4fab388cd`）を本機でビルドし、Loop アダプターと制御ベクトルを外した設定で測定した値です（エキスパートキャッシュは約 9,000 枠）。XeStrata-890M は全 24,576 枠を RAM（host USM）に常駐させます。

### Qwen4-35B-A3B（`q4_lite`、全 10,240 エキスパート RAM 常駐）

SC117 abliterated GSQ-RCO IQ3_XXS に Enpitsu-JA v2 の `Q8_0` 出力ヘッド（540 MB）を移植し、MTP ブロックを有効にした構成での測定です。

| 項目 | `xe0.2.37-1` | `xe0.2.42-1` |
| --- | ---: | ---: |
| decode（短い会話 6 つ、200 トークン、greedy、3 周平均） | 64.3 tok/s | 64.2 tok/s（ほぼ同じ、揺れの範囲） |
| decode（短い会話 6 つ、400 トークン、temp 0.7、3 周平均） | 62.7 tok/s | 62.1 tok/s（ほぼ同じ、揺れの範囲） |
| prefill 3,389 トークン（3 回平均） | 4.10 s（827 tok/s） | **3.91 s（867 tok/s、+4.8%）** |
| prefill 14,468 トークン（3 回平均） | 18.1 s（798 tok/s） | **16.8 s（862 tok/s、+8.0%）** |
| 長い会話の prefill（124,625〜175,900 トークン目、1 回） | 82.7 s（620 tok/s） | **66.5 s（771 tok/s、+24%）** |

> **目次:** [XeStrata-890M とは](#xestrata-890m-とは) · [必要なもの](#必要なもの) · [モデル](#モデル) ·
> [インストール](#インストール)（[Releases](https://github.com/ruc1j/XeStrata-890M/releases)） · [使い方](#使い方) · [困ったとき](#困ったとき) · [しくみ](#しくみ) ·
> [開発する人へ](#開発する人へ) · [詳しい説明](docs/DETAILS.ja.md) · [モデルの一覧](docs/MODELS.ja.md) · [画像の生成](docs/IMAGE.ja.md) · [翻訳](docs/TRANSLATE.ja.md)

## XeStrata-890M とは

XeStrata は [Strata](https://github.com/Niko1221/Strata) の GPU 計算をオープン標準の SYCL へ書き直した推論エンジンです。AMD GPU では intel/llvm（DPC++）の HIP ターゲットで SYCL コードをコンパイルし、ROCm 上で実行します。

このフォークは、自由ソフトウェアのみの **free 方式**（oneMKL・CUDA 不使用、ROCm は自由ソフトウェア）で Radeon 890M 向けに計算経路とメモリ運用を再設計しています。元の XeStrata の `xe0.2.23-3`（2026-12-10）および upstream Strata 0.2.42（エンジン 0.1.94）までのエンジン・serve・setup の変更と、`xe0.2.23-4` の一部を取り込んでおり（[docs/XE.ja.md](docs/XE.ja.md)）、画像生成・SVG 変換・動画拡大・翻訳・LoRA 学習・各種テキストモデルもそのまま利用できます。

### 890M のハードウェア特性と最適化の柱

Radeon 890M には 4 つの明確な制約と強みがあり、このフォークの最適化はすべてそれに沿って設計しています（分岐は機種名ではなく `integrated_gpu` や HIP バックエンドなどデバイス報告値で自動選択します）。

1. **ユニファイドメモリ（LPDDR5X 64 GB）の活用**
   - カーネル既定の GTT プール（約 31 GiB）に収まらない全エキスパート（Qwen3.8 IQ2_XS で約 34 GiB）を、GPU からキャッシュ可能な host USM（`hipHostMalloc` の NonCoherent、`XESTRATA_CACHE_HOST=1`）に常駐させ、decode を CPU フォールバックなしで GPU 単独実行します。
   - キャッシュ充填時に不要なファイルページを OS へ返却し、待機中の CPU スピンを止めて APU の電力枠を GPU に譲ります。
1. **decode パイプラインの帯域・起動回数削減**
   - **2-Stage グローバルヒストグラム Top-K 出力ヘッド（`XESTRATA_HEAD_SKETCH`）**: ロード時に出力ヘッド（`Q8_0` / `Q6_K` / `IQ4_XS` 等）の 1-bit 符号スケッチを GPU で作成し、グラフキャプチャ可能な 5 サブステップで上位 `12288` 候補を選出（`XESTRATA_HEAD_SKETCH_CAND`）。Stage 2 は SLM ステージング付き `native_mmvq_indexed` で候補行のみ厳密計算します。
   - **MTP ドラフタ高速化（`XESTRATA_MTP_Q4`・1-bit スケッチ・`XESTRATA_DRAFT_PENALTY`）**: MTP の `Q8_0` 密射影 9 本を GPU で `Q4_1` へ変換し、`kNativeQ8Rows` / `kNativeQ6KRows` を含む全ヘッド形式で 1-bit ドラフトスケッチとペナルティ適用、確率的採択（`XESTRATA_SPEC_PROB`）、コストベースの窓長制御（`XESTRATA_SPEC_COST`）を動かします。
   - **密射影・Hyper-Connection・MMVQ 最適化**: ルータ・indexer・GDN α/β・PLE 等の残存 BF16 射影を GPU で decode 用 Q8_0 化（`XESTRATA_BF16_Q8`、prefill 用 BF16 は保持）。Hyper-Connection は GPU 量子化（`XESTRATA_HC_Q8`、任意で `XESTRATA_HC_FMT=q6_0` 等も選択可）と 1 起動融合カーネル（`XESTRATA_HC_FUSE`）で計算します。`Q4_K` / `Q5_K` / `IQ4_XS` / `Q8_0` のペア MMVQ 融合と 3 列以上の SLM ステージング、GDN 状態書き戻しの遅延バッチ化（`XESTRATA_GDN_ACC=6`）、shared expert のグラフ側枝並列化、エキスパートの LDS 統合カーネル（mode 8）を組み合わせます。
1. **prefill の RDNA3.5 WMMA 活用**
   - ディストリビューションの hipBLASLt には gfx1150 カーネルがなく rocBLAS が汎用カーネルへ落ちるため、密な行列積は XeStrata 独自の WMMA（16×16×16 f16 / int8）カーネルを起動時に自動選択します（rocBLAS 比約 3 倍）。
   - 全エキスパート常駐時のその場読み MMQ、密射影の int8 MMQ、16 トークンチャンクの WMMA DeltaNet、FP16 prompt attention・down 出力、およびワークグループサイズ属性（`reqd_work_group_size` と intel/llvm の `hip-reqd-work-group-size` パッチ）による VGPR 退避ゼロ化を行います。
1. **28 W APU 電力・熱特性への適合**
   - 28 W 既定のまま Zen5c コアへのホストスレッド固定や CPU 周波数上限管理と組み合わせ、95 °C スロットリングを避けながら持続速度を維持します。CPU 側処理は Ryzen AI 9 HX 370 の AVX-512 経路を使います。

各最適化の詳細と切替環境変数は [docs/XE.ja.md](docs/XE.ja.md) を参照してください。

## 必要なもの

| 項目 | 要件 |
| --- | --- |
| GPU | AMD Radeon 890M（Ryzen AI 9 HX 370 内蔵 GPU、gfx1150）。[AMD の GPU](#amd-の-gpu) も参照。 |
| CPU | Ryzen AI 9 HX 370（12 コア 24 スレッド、AVX-512）。 |
| RAM | 64 GB（Qwen3.8 IQ2_XS の全エキスパート約 34 GiB を RAM に常駐）。 |
| ディスク | NVMe SSD（Qwen3.8 IQ2_XS 本体 68 GB + MTP 層約 6 GB）。 |
| OS | Fedora 44（ROCm 7.1.1）または Fedora 45（ROCm 7.2.2）。rpm は Fedora 44 向けです。 |
| BIOS | VRAM 割り当ては既定（512 MB）のままで問題ありません。`ttm.pages_limit` 等のカーネル引数変更も不要です。 |

### AMD の GPU

このフォークの対象は Radeon 890M（gfx1150）のみです。

- Fedora 44 / 45 の rocBLAS には gfx1150 コードが含まれます。hipBLASLt には含まれませんが、密な行列積は XeStrata 自身の WMMA カーネルを使うため問題ありません（起動ログの `rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` は無害です）。
- Ubuntu 26.04 の rocBLAS には gfx1150 コードがないため動作しません。Fedora 44 / 45（または下の Podman コンテナ）を使ってください。
- 搭載 GPU の gfx 番号は `./setup.sh --check` で確認できます。

## モデル

既定の検証対象は **Qwen3.8-Flash-Next IQ2_XS**（[ISTA-DASLab GSQ-RCO 版](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、68 GB）です。`--expert-cache 24576` で全エキスパート（約 34 GiB）を RAM に常駐させます。

> [!NOTE]
> Qwen3.8-Flash-Next は、xe0.2.34-1（upstream Strata 0.2.34 の取り込み）で凍結しました。これからも起動して使えるように保ちますが、速さの改善はしません。改善は Qwen4-35B-A3B に絞ります。

元の XeStrata が扱うその他の文章モデル（SC117 Swift、Signal-2、Sync、Qwen3.8-27B YASAKANI、Inkling-2-Mini、SenseNova-Loop-9B、ERNIE-5.5、GigaChat 4 37B-A4B 等）や、画像・動画・翻訳のみを使う `image-only` モードも `setup` から選択可能です（一覧: [docs/MODELS.ja.md](docs/MODELS.ja.md)）。

### Qwen4-35B-A3B

**Qwen4-35B-A3B**（35B、稼働 3B）も 890M で高速に動作します。`setup` には未統合のため、`-DSTRATA_GEOMETRY=q4_lite` を指定してソースからエンジンをビルドして使います（`q4_lite` ビルドでは Qwen3.8-Flash-Next は動きません）。構築手順とヘッド移植の詳細は [docs/MODELS.ja.md](docs/MODELS.ja.md#qwen4-35b-a3b) を参照してください。

- **推奨構成**: [SC117 abliterated GSQ-RCO IQ3_XXS](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF)（または [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）+ [Enpitsu-JA v2](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-v2) の `Q8_0` 出力ヘッド（`tools/qwen4_output_head.py --out` で異型ヘッドを移植）+ PLE 表（Unsloth シャード 2、11.5 GB）+ MTP ブロック。
- Enpitsu-JA v2 ヘッドを使うと、日本語での簡体字・ハングル混入を防ぎつつ（スクリプトガード OFF でも 0/30 問）、日→韓・日→簡体字中国語を含む翻訳も正常にこなせます。
- 890M 実測（全 10,240 エキスパート常駐、xe0.2.42-1）: greedy **64.2 tok/s**、temp 0.7 **62.1 tok/s**、3.4K prefill **867 tok/s**。

### 画像の生成（任意）

Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、P-H3-Image、Nemotron-Labs-Image-30B-A3B を `xestrata --setup` から追加できます。ブラウザからの LoRA 学習（[LORA_TRAIN](docs/LORA_TRAIN.ja.md#ブラウザからの作成と-api)）や、Unlimited-SVG による SVG 変換（`POST /v1/images/vectorize`）も利用できます。詳細は [docs/IMAGE.ja.md](docs/IMAGE.ja.md) を参照してください。

### 翻訳（任意）

PLaMo 3 Translate（2B / 0.8B / 8B）を導入すると、DeepL・LibreTranslate・OpenAI 互換 API および Web の Translate タブでローカル翻訳が使えます（[docs/TRANSLATE.ja.md](docs/TRANSLATE.ja.md)）。

## インストール

Fedora 44 では rpm がもっとも簡単です。rpm・Podman・ソースのいずれでも、`setup` が GPU の性質を自動判定して [890M 向けの設定](#890m-向けの設定)を書き込みます。

### 1. rpm（Fedora 44）

1. [Releases](https://github.com/ruc1j/XeStrata-890M/releases/latest) から `xestrata-free-0.2.42-1.fc44.x86_64.rpm` と `SHA256SUMS` をダウンロードし、チェックサムを確認します。

   ```bash
   sha256sum -c SHA256SUMS --ignore-missing
   ```

1. パッケージをインストールし、自分のユーザーを `render` / `video` グループへ追加してログインし直します。ROCm ライブラリ（HIP・rocBLAS・hipBLASLt）は推奨依存として一緒に入ります。

   ```bash
   sudo dnf install ./xestrata-free-0.2.42-1.fc44.x86_64.rpm
   sudo usermod -aG render,video $USER
   ```

1. 端末で `xestrata --setup` を実行し、質問に答えます（Enter で推奨値を選択）。GPU・RAM・CPU の確認、モデルのダウンロード（68 GB）、起動まで自動で行い、ブラウザで `http://127.0.0.1:8095` を開きます。
1. 次回からは `xestrata` だけで起動します。

- **データの場所**: モデルは `~/.local/share/xestrata`、設定は `~/.config/xestrata`、ログは `~/.local/state/xestrata` に保存されます（`/usr` へは書き込みません）。
- **更新**: 新しい rpm を `sudo dnf install ./<ファイル>.rpm` で上書きインストールします（`xestrata --check-update` で新版の有無を確認できます）。
- **削除**: `xestrata --remove-data` でデータを削除してから `sudo dnf remove xestrata-free` を実行します。

### 2. Podman

ホスト側には Podman と `podman-compose` のみ入れます。Fedora 44 コンテナ内に最新リリースの rpm と ROCm をまとめて導入するため、ホストの ROCm バージョンを問いません（rootless）。

```bash
git clone https://github.com/ruc1j/XeStrata-890M.git && cd XeStrata-890M/container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # 最新リリースの rpm と ROCm を含むイメージを作成
podman compose run --rm xestrata --setup     # 初期設定とモデルダウンロード
podman compose up -d                         # http://127.0.0.1:8095（停止は podman compose down）
```

ホストには `amdgpu` カーネルドライバーと、ユーザーの `render`・`video` グループ所属が必要です。設定・モデルはホストの `~/.config/xestrata`・`~/.local/share/xestrata`・`~/.local/state/xestrata` を rpm 版と共有します（詳細: [docs/BUILD.ja.md](docs/BUILD.ja.md#podman)）。

### 3. ソースから

1. ビルド依存パッケージと ROCm をインストールします（`./setup.sh --packages fedora44/amd --license free` でも同じコマンドを表示できます）。

   ```bash
   sudo dnf install python3 git cmake ninja-build gcc-c++ lld hwloc-devel libzstd-devel libzstd-static \
     vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers blosc2-devel \
     rocm-hip-devel rocm-device-libs rocm-clang rocm-clang-runtime-devel rocblas-devel hipblaslt-devel hipblas-common-devel
   sudo usermod -aG render,video $USER
   ```

1. リポジトリを取得し、`setup.sh` を free 方式で実行します。

   ```bash
   git clone https://github.com/ruc1j/XeStrata-890M.git
   cd XeStrata-890M
   ./setup.sh --license free
   ```

   intel/llvm（v7.2.1、HIP ターゲット付き）とエンジンのビルド、モデル取得、起動までを対話的に進めます。途中で中断しても再実行すれば続きから再開します。

- 次回起動は `./setup.sh`、端末チャットは `.venv/bin/python chat.py`、更新は `git pull && ./update.sh`、削除は `./setup.sh --remove-data` です。
- ビルド手順の詳細は [docs/BUILD.ja.md](docs/BUILD.ja.md) を参照してください。

### 890M 向けの設定

`setup` は統合 AMD GPU かつ 64 GB RAM の環境を自動検出し、`~/.config/xestrata/xestrata-iq2_xs.json` に以下の設定を書き込みます。

```json
"args": [ ..., "--expert-cache", "24576", ..., "--mmap-experts", "--no-prefill-borrow" ],
"env": { "XESTRATA_CACHE_HOST": "1" }
```

- **KV キャッシュ**: 8K を超える文脈では既定で `--kv int8` を選びます（`i6r` は `--kv i6r` で指定可）。
- **Looped 推論**: 890M では既定で off です（有効にする場合は `xestrata --setup --loop on`）。
- **日本語向け下書き語彙**: `xestrata --setup --draft-vocab ja` を選ぶと日本語・英語向けの `data/draft_vocab_ja.bin`（56,554 トークン）を使います。
- **RAM の余裕調整**: 既定のシステム予約は 6 GiB です。他アプリをあまり開かない場合は `"env"` に `"XESTRATA_UMA_HEADROOM_GIB": "3"` を足すと文脈やキャッシュ枠を増やせます。
- **常駐・調整・計測**: `systemctl --user enable --now xestrata` で常駐、`xestrata --calibrate` で環境ごとの自動調整、`xestrata --bench` で実測レポート生成ができます（[docs/BENCH.ja.md](docs/BENCH.ja.md)）。
- **既定の統合 GPU 最適化を個別に切る場合**: 2-stage 出力ヘッドは `XESTRATA_HEAD_SKETCH=0`（候補数は `XESTRATA_HEAD_SKETCH_CAND`）、MTP の `Q4_1` 化は `XESTRATA_MTP_Q4=0`、BF16 射影の Q8_0 化は `XESTRATA_BF16_Q8=0`、host USM キャッシュは `xestrata --setup --host-cache off` で元に戻せます。

## 使い方

- **Web UI**: `http://127.0.0.1:8095`（**Chat** / **Images** / **Tools** / **Video** / **Translate** / **Monitor** / **About** の 7 タブ）
- **端末チャット**: `xestrata chat`（ソースからは `.venv/bin/python chat.py`）
- **外部アプリ・コーディングエージェント**:
   - OpenAI 互換 API: `http://127.0.0.1:8095/v1`（API キー・モデル名は任意）
   - Anthropic 互換 API: `http://127.0.0.1:8095/v1/messages`
   - Responses API: `http://127.0.0.1:8095/v1/responses`
- **思考の深さ**: **Off / Low / Medium / High**（Web UI、`chat.py` の `/think low`、API の `reasoning_effort`）
- **画像入力・生成・翻訳・LoRA・MCP**: Web UI または `/v1/images/generations`・`/v1/images/vectorize`・`/v1/videos`・`/v2/translate`・`/v1/lora/jobs`・`/v1/skills` から利用可能。他端末からのアクセスは `./setup.sh --host 0.0.0.0 --api-key <秘密の文字列>` を指定します（詳細: [docs/DETAILS.ja.md](docs/DETAILS.ja.md#api)）。
- **並列バッチ処理・Web 検索・llama-swap**: [BATCHING](docs/BATCHING.ja.md) / [Web 検索](docs/DETAILS.ja.md#web-検索) / [LLAMA_SWAP](docs/LLAMA_SWAP.ja.md) を参照してください。

## 困ったとき

- **初回起動で PC が重くなる**: 全エキスパート（約 34 GiB）を RAM へ読み込み中です。ウィンドウを閉じずに数分待ってください。改善しない場合は他アプリを閉じるか `--expert-cache` を小さくしてください。
- **GPU が認識されない**: ROCm パッケージの導入と、`render` / `video` グループ追加後の再ログインを確認してください。
- **ログに `rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` が出る**: 無害です。密な行列積は XeStrata 自身の WMMA カーネルで実行されます。
- **途中で `the engine stopped unexpectedly` が出る**: 主に RAM 不足による OOM です。同じメッセージを再送すると自動再起動します。頻発する場合は他アプリを閉じるか `--expert-cache` を下げてください。
- **`gpu-failsafe` で起動し直さない**: GPU 停止検知時に `~/.config/xestrata/gpu_hang_<PCIアドレス>.txt` を残して再起動を止めます。PC を再起動すると解消します（手動解除は `--clear-hang` または `XESTRATA_IGNORE_HANG=1`）。
- **長い生成の後半で速度が落ちる**: GPU 温度が 95 °C に達するとクロックが絞られます。吸気口を塞がないようにしてください（APU 電力は 28 W 既定を推奨）。
- **解決しないとき**: [docs/DETAILS.ja.md](docs/DETAILS.ja.md#困ったとき)・[docs/DIAGNOSE.ja.md](docs/DIAGNOSE.ja.md) を確認のうえ、`~/.local/state/xestrata/xestrata-<モデル>.log` を添えて [issue](https://github.com/ruc1j/XeStrata-890M/issues) へ報告してください。

## しくみ

通常は数百 GB の VRAM を必要とする超大型 MoE モデルを、890M のユニファイドメモリ特性を活かしてノート PC 1 台へ収めています。

- **RAM（host USM）**: MoE の全エキスパート（Qwen3.8 で 24,576 個 / 約 34 GiB、Qwen4 で 10,240 個 / 約 11 GiB）をキャッシュ可能なホストメモリに常駐させ、GPU が直接読み込みます。1 トークンごとに動かすのは選ばれた数個のエキスパートだけです。
- **GTT（GPU プール）**: 全トークン共通の密層・KV キャッシュ・出力ヘッド・MTP 層・作業バッファを配置します。
- **SSD**: 巨大な PLE 埋め込み表を置き、トークンごとに必要な行だけを読み出します。
- **推測デコード（MTP）**: 小さな MTP 層が次の数トークンを先読み提案し、本体モデルが 1 ウィンドウで一括検証します。採用可否は常に本体が決めるため、応答品質を保ったまま decode を高速化できます。
- **共通計算基盤**: テキストエンジン（Qwen3.8 / Qwen4 / `PlainModel`）も画像エンジン（DiT / VAE）も、行列積・注意（XeFlash）・Walsh-Hadamard 変換・MMVQ などの共有カーネル基盤の上で動作します（詳細: [docs/DETAILS.ja.md](docs/DETAILS.ja.md#しくみ)）。

## 開発する人へ

貢献前に [CONTRIBUTING.ja.md](CONTRIBUTING.ja.md) と [AGENTS.md](AGENTS.md) を確認してください。

- **ビルド**: intel/llvm v7.2.1（HIP ターゲット付き、`tools/intel_llvm_build.py`）を使い、`free`（`-DSTRATA_LICENSE=free`）および `contrib-llvm`（`-DSTRATA_LICENSE=contrib`）でビルドします。Qwen4-35B-A3B 向けは `-DSTRATA_GEOMETRY=q4_lite` を追加します（手順: [docs/BUILD.ja.md](docs/BUILD.ja.md)）。機械固有のパス・設定は git 管理外の `LOCAL.md` に記録します。
- **テスト・リント**:
   - 890M 上の CTest は並列実行すると GPU が停止するため、必ず **`ctest -j1`** で実行します（`LD_LIBRARY_PATH=.tools/intel-llvm/install/lib` 指定）。
   - 単体ベンチ: `gemm_bench` / `iq_mmq_parity --bench` / `gr_parity` / `mmvq_parity` / `bf16_gemv_parity` / `mtp_glue_parity`。
   - コミット前に `tools/lint/run.sh`・`tools/settings_register.py --check`・`tools/license_class.py`・`reuse lint` を通します。
- **計測規律**: 95 °C スロットリングを避けるため、A/B 比較は GPU を 50 °C 未満に冷やして交互実行します。計測記録は git に入れずデータフォルダの `records/` へ保存します。
- **ISA 確認**: `-fsycl-device-only` の bitcode を `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1150` で逆アセンブルし、`.vgpr_count` / `.vgpr_spill_count` を確認します。AMDGPU バックエンドへレジスタ予算を伝えるため、カーネルにはワークグループサイズ属性（`reqd_work_group_size`）を付けます。
- **ドキュメント**: 日本語（`README.ja.md`・`docs/*.ja.md`）を原本とし、英語版（`README.md`・`docs/*.md`）を同一コミットで同期します。

## クレジット

- 元のソフトウェア: MistVVK と XeStrata の貢献者による [XeStrata](https://github.com/MistVVK/XeStrata)、その元の Niko1221 と Strata の貢献者による [Strata](https://github.com/Niko1221/Strata)。
- モデル:
   - Qwen チームの [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) および Qwen4-35B-A3B。
   - [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)（GSQ-RCO 量子化版・[Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)・[Qwen4-35B-A3B-GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）。
   - [yasono-enpitsu](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-v2)（Enpitsu-JA v2）、[SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF)、[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)、UkisAI、agentionai、huihui-ai、Ornith AI、LLM-jp、Z.ai、Thinking Machines、Preferred Networks ほか各モデル制作者（一覧は [docs/MODELS.ja.md](docs/MODELS.ja.md) と [docs/DETAILS.ja.md](docs/DETAILS.ja.md#クレジットとライセンス)）。
   - 画像生成モデル: Qwen-Image-2.1、Mage-Flow、MageTrail、Flux2 VAE、HunyuanImage 3.0、MOSS-Image、P-H3-Image、Nemotron-Labs-Image-30B-A3B（[docs/IMAGE.ja.md](docs/IMAGE.ja.md#ライセンス)）。
- 主要な利用部品・参考実装:
   - [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)（MIT）、[Project Maya](https://github.com/mw00/project-maya)（MIT）、[oneMath](https://github.com/uxlfoundation/oneMath)（Apache-2.0、[MistVVK/oneMath](https://github.com/MistVVK/oneMath)）、[intel/llvm](https://github.com/intel/llvm) DPC++（Apache-2.0 WITH LLVM-exception）、ROCm device-libs（NCSA）、[oneDNN](https://github.com/uxlfoundation/oneDNN)（Apache-2.0）、[AOTriton](https://github.com/ROCm/aotriton)（MIT）、[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)（Apache-2.0）、[stb_image](https://github.com/nothings/stb)、[py3langid](https://github.com/adbar/py3langid)（BSD-3-Clause）、[mermaid](https://mermaid.js.org/)（MIT）、[quantscope](https://github.com/1872183316/quantscope)、[Outfit](https://github.com/Outfitio/Outfit-Fonts)（OFL-1.1）、[KaTeX](https://katex.org/)（MIT）。
   - 参考にした設計: [Splash](https://github.com/incoai/splash)、[ninfer](https://github.com/Neroued/ninfer)、[HyperQwen](https://github.com/syv-ai/HyperQwen)、[nextsycl](https://github.com/maxfridbe/nextsycl)、[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)。
   - 詳細は [third_party/main/README.md](third_party/main/README.md) と [docs/DETAILS.ja.md](docs/DETAILS.ja.md#クレジットとライセンス) を参照してください。

## ライセンス

XeStrata は自由ソフトウェアです。MistVVK と XeStrata の貢献者が XeStrata のために書いたコードおよび組み合わせた全体は [GNU Lesser General Public License v3.0 以降](COPYING.LESSER)（`COPYING.LESSER`・`COPYING`）で配布します。このフォークも同じライセンスです。Strata と ggml / llama.cpp 由来のコード（MIT）および `third_party/` の各部品はそれぞれのライセンスを維持します（著作権表示・GPL 第 3 版第 7 条の追加許可は [NOTICE](NOTICE)、部品一覧は [third_party/main/README.md](third_party/main/README.md)）。`third_party/nonfree/` がなくてもビルド・実行でき、パッケージには自由ソフトウェア以外の成分を含みません。モデルのファイルには各モデルのライセンスが適用されます。
