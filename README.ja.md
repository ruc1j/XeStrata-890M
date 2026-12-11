<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata-890M

[English](README.md) | 日本語

**XeStrata-890M は [XeStrata](https://github.com/MistVVK/XeStrata) を AMD Radeon 890M（Ryzen AI 9 HX 370 の内蔵 GPU、gfx1150、RDNA3.5）だけに特化させたフォークです。**
1,250 億パラメーターの AI モデル **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** を、
Radeon 890M と 64 GB の RAM を積んだノート PC 1 台で動かします。
対象はこの GPU だけです。元の XeStrata が扱うほかの GPU のことは、このフォークでは扱いません。

890M での速さ（Ryzen AI 9 HX 370、RAM 64 GB、Fedora 45（ROCm 7.2.2）、Qwen3.8-Flash-Next IQ2_XS、APU の電力 28 W）

| | 元の XeStrata | XeStrata-890M |
| --- | ---: | ---: |
| decode（短い会話 6 つ、200 トークンずつ、3 周の平均） | 22.8 tok/s | 42.7 tok/s |
| prefill 3,378 トークン（2 回の平均） | 20.0 s（169 tok/s） | 9.82 s（344 tok/s） |
| prefill 14,456 トークン（2 回の平均） | 80.6 s（179 tok/s） | 43.1 s（335 tok/s） |

2026-12-04 に、元の XeStrata とこのフォークを同じ PC で交互に動かして測りました（greedy）。元の XeStrata は 2026-11-25 の main（aadd4f9fe）をこの PC でビルドし、その setup がこのモデルに書く引数で動かしました。
元の XeStrata のエキスパートのキャッシュは自動で 9,123〜9,330 枠になり、使うエキスパートの 67〜84% がそこにありました。XeStrata-890M は 24,576 枠すべてを RAM に置きます。答えは 2 つで違います。

> **目次:** [XeStrata-890M とは](#xestrata-890m-とは) · [必要なもの](#必要なもの) · [モデル](#モデル) ·
> [インストール](#インストール)（[Releases](https://github.com/ruc1j/XeStrata-890M/releases)） · [使い方](#使い方) · [困ったとき](#困ったとき) · [しくみ](#しくみ) ·
> [開発する人へ](#開発する人へ) · [詳しい説明](docs/DETAILS.ja.md) · [モデルの一覧](docs/MODELS.ja.md) · [画像の生成](docs/IMAGE.ja.md) · [翻訳](docs/TRANSLATE.ja.md)

## XeStrata-890M とは

XeStrata は [Strata](https://github.com/Niko1221/Strata)（NVIDIA の GPU 向け）の GPU の計算を、オープンな標準の SYCL に書き直したものです。
AMD の GPU では intel/llvm の DPC++ の HIP のターゲットでその SYCL のコードをコンパイルし、ROCm の上で動かします。
このフォークはその AMD の経路を Radeon 890M に合わせて作り直したものです。
モデル、インストールの流れ、画面、API は Strata と XeStrata のままです。

ビルドは自由ソフトウェアだけの free 方式だけです（ROCm は自由ソフトウェアです）。oneMKL や CUDA は使いません。
元の XeStrata の xe0.2.23-3（2026-12-10 の main）までの変更と、upstream の Strata 0.2.29（エンジン 0.1.77）のエンジン・serve・setup の変更を取り込んでいます（[docs/XE.ja.md](docs/XE.ja.md)）。
元の XeStrata から来た機能、つまり画像の生成、画像の SVG への変換、動画の拡大、翻訳、LoRA の学習、ほかの文章のモデル（Qwen3.8-27B、Inkling-2-Mini（QSA）など）も入っています。
ただし、このフォークが 890M で速さを詰めているのは Qwen3.8-Flash-Next だけです。

**890M の性質と、このフォークの使い方**

- **CPU と GPU が同じメモリ（LPDDR5X）を使います。** GPU が自分で確保できる共有のプール（GTT）は、カーネルの既定では RAM の約半分です。
  このフォークはモデルの 24,576 個のエキスパート（約 34 GiB）をすべてホストのメモリ（host USM）に置き、GPU がそこを直接読みます。
  GPU にないエキスパートを CPU が計算することはなくなり、decode は GPU だけで回ります。
- **行列エンジンは WMMA（16 x 16 x 16 の f16 と int8）です。** ディストリビューションの hipBLASLt は gfx1150 のカーネルを持たず、
  rocBLAS は行列命令を使わない汎用カーネルに落ちます。このフォークは密な行列積を XeStrata 自身の WMMA のカーネルで計算します（rocBLAS の 3 倍の速さ）。
- **電力と熱で速さが決まります。** decode の速さは APU の電力の上限（PPT、既定で 28 W）で決まり、熱ではありません。
  33 W にすると短い会話は 3.5% 速くなりますが、長い生成では 92 度まで上がって遅くなるので、既定の 28 W のままにしています。
  95 度でクロックが絞られるので、速さの比較は交互に、GPU を冷ましてから測ります。
- **CPU の Ryzen AI 9 HX 370 は AVX-512 を持ち**、CPU 側の計算は AVX-512 の経路を使います。

**890M 向けの主な変更**（コミットの順ではなく、部分ごと）

- エキスパートのキャッシュを host USM に（`STRATA_CACHE_HOST=1`、`--mmap-experts --expert-cache 24576 --no-prefill-borrow` と組み合わせます。
  setup が統合 GPU の性質を見てこの設定を書きます: [890M 向けの設定](#890m-向けの設定)）。
  統合 GPU では GPU を待つ間に CPU を空回りさせず、host USM のキャッシュを詰めるときにファイルのページを OS に返します。
- **decode:**
   - エキスパートの積: 1 レーンが受け持つ行のロードを先にまとめて出します（Q2_0 の down、IQ2_S・IQ2_XXS・IQ1_M の gate/up）。
     AMD では gate/up と SwiGLU を 1 つのカーネルで計算し、活性と格子表をローカルメモリ（LDS）に置く形（mode 8）を既定にしています。
     重みのアドレスはグローバルアドレス空間のポインタとして作り、IQ4 の表引きは `v_perm_b32` のバイト指定で行います。
   - ハイパーコネクションの読み出し: 高速版（gr_fast）を既定にし、BF16 の行列を Q8_0 にして（`STRATA_HC_Q8`、統合 GPU で既定）、
     up は 1 行 8 レーンで 4 行を同時に計算します。読み出しは 3 つのカーネルに分け（`STRATA_HC_V2`、既定）、
     正規化で x = R' w_norm rs をストリームごとの作業バッファに 1 回だけ書き、down は 1 レーン 16 バイトのロードで
     4 行ずつ（5 トークン以上は 2 行）、トークンの引数を読まずに x を読み、20 の列の塊の部分和を最後に終わった
     ワークグループが足して lo にします。up はそれを読むだけにしています（`STRATA_HC_V2=0` で前の 2 カーネルの形）。
     3 つは 1 回の起動にまとめます（`STRATA_HC_FUSE`、既定）: down のワークグループは自分の行を読んでから正規化の終わりを、
     up のワークグループは自分の行を読んでから down の和の終わりを待つので、行の読み込みが前の段と重なります。down は
     2 行グループで x を 1 回だけ載せ、次の行グループを読みながら今の行グループを計算します。計算は同じでビット単位で
     同じです（`STRATA_HC_FUSE=0` で 3 つの起動）。
   - 複数トークンの IQ4_XS の GEMV（3 列以上）は、ワークグループの 8 行で活性を 1 回だけ LDS に載せて共有します
     （`STRATA_MMVQ_LDS`、既定。各行の計算は同じでビット単位で同じ。`STRATA_MMVQ_LDS=0` で元の形）。
   - サブグループの xor の交換を DPP と `v_permlanex16` で行います。
   - GDN の step と commit はトークンの入力を先に LDS へ載せ、トークンごとのバリアを減らします。
   - GDN の commit を次の窓に畳みます（`STRATA_GDN_DEFER`、既定）: commit は採用した行の k・v・gate・beta だけを退避し、
     次の窓の step が状態を読むついでにそれを当てて 1 回だけ書き戻します。状態（36 層で約 113 MB）の読み書きが窓あたり 3 回から 2 回になり、
     計算の順は同じなので答えはビット単位で同じです（`STRATA_GDN_DEFER=0` で元の commit）。
   - 退避した行を数窓ぶんためて、状態の書き戻しをまとめます（`STRATA_GDN_ACC=K`、HIP の統合 GPU では既定 6、ほかは 1）: commit は退避した行を
     足していき、窓の step はたまった行を全部当ててから、K 行以上たまった窓だけ状態を書き戻します。書き戻しは 36 層で約 1.4 ms ですが、
     ためた行は次の窓でもう一度当てるので（1 行あたり約 0.18 ms）、2 窓に 1 回の書き戻しが釣り合います。890M の decode は K=6 で +0.7%
     （35.7 → 36.0 tok/s）、12 で −0.3%、24 で −1.0%。計算の順は同じなので答えはビット単位で同じです（`STRATA_GDN_ACC=1` で窓ごとの書き戻し）。
   - shared expert（gate・up・down の小さい GEMV 3 本）をグラフの側枝でエキスパートの段と並べます（`STRATA_SH_BRANCH`、側枝が効く GPU で既定。
     上流の SH_STREAM に当たります）。同じカーネルを同じ順で使い、combine の前で合流するので答えはビット単位で同じです。890M の decode は
     +2.5〜3.0%（35.5 → 36.5 tok/s）。`STRATA_SH_BRANCH=0` で元の順。
   - 全エキスパートが cache にある窓は、入れ替えの写しを待たない既定の設定でも、host に聞かない 1 つのグラフで動かします。HIP の統合 GPU では、
     このグラフは起動時の計測の結果にかかわらず側枝を使います（`STRATA_DF_BRANCH=0` で切れます）。AMD の GPU が統合 GPU だけの機械では、
     ROCm のランタイムが別のキューを待つ所を CPU の側で待たせます（エンジンが `ROC_CPU_WAIT_FOR_SIGNAL=1` を置きます。利用者が設定していればその値のまま）。
     推測デコードの費用の表は、乱れた 1 周で外れたままにならない数え方にし、`--lookup-chain 2` を既定にしました。QSA の索引では、点数のカーネルの格子を固定にし、
     文脈が選択の幅（2,051 セル）以下の間は query 側の積と点数を計算しません。続けて、shared expert の側枝を分ける位置、PLE の表の読みと射影、
     MTP の窓の上限（`--spec` より 1 行広く）、下書きの層の正規化の既定（`--mtp-hnorm stream`）、GDN の step のバリア、窓の幅の選び方も見直しました。
     そのあと、カーネルの gfx1150 の ISA を読んで、ハイパーコネクションの読み、エキスパートの行、GDN の量子化、層ごとの計画から、要らない読みと乗算とバリアを除きました。
     さらに、router の top-10、エキスパートの入力と注意の出力の量子化、MTP の層と窓の始めと終わりの小さい起動を、隣の起動にまとめました。
     890M の decode は、合わせて 36.3 → 42.3 tok/s で、答えは同じです（[XE](docs/XE.ja.md#890m-の-decode-の見直し)）。
   - 下書きの鎖と窓の長さを、下書き 1 つずつの確率（`--spec-min-p`）ではなく、ここまでの下書きの確率の積で切ります
     （`STRATA_SPEC_CUM=c`、HIP の統合 GPU では既定 0.5、ほかは 0 で従来の規則。`--spec-min-p` が 0 のときは使いません。HIP の統合 GPU では 2026-10-31 から、費用を見て窓を決める `STRATA_SPEC_COST` が既定で、この規則はその上に `STRATA_SPEC_COST=0` で戻ります）。
     head が自信のある間は長く下書きし、迷い始めたら短く切ります。`--spec 6` と組み合わせて使います。abliterated 版の 6 チャット（28 W）では、
     `--spec 4`・`--spec-min-p 0.5` の 32.18 / 31.99 tok/s に対し、`--spec 6` と 0.5 で 32.76 / 32.67（+2.0%）でした。0.45 は +2.3%（別の回の比較）、
     0.55 は +1.1% で、0.4 以下と `--spec 8` は遅くなります（外れる行が 1 行あたり 9.5 ms かかるため）。`--spec 4` のままでは 0.45 で +1.3%。
     下書きは提案だけなので、答えは変わりません。
   - 下書きに終わりのトークン（`<|im_end|>` など）が出たら、窓をその行で切ります。答えはそこで終わるので、その先の行は確かめても使われません。
   - 標本抽出の要求（temperature > 0）で、下書きの採否を棄却サンプリングで決めます（`STRATA_SPEC_PROB`、上流 33356f72 の移植。HIP の統合 GPU では
     既定でオン、`STRATA_SPEC_PROB=0` で従来の「本体の標本と一致したら採択」）。下書きの層は自分の分布 q から下書きを引き、verify は
     本体の分布 p に対して確率 min(1, p/q) で採り、外れたら残り max(0, p − q) から引き直します。出力の分布は本体のままです（`spec_prob_parity` で確かめています）。
     q は head の 1 ビットの写しが選んだ候補だけで作り、ペナルティを掛けません（どの q でも出力の分布は変わらないため。
     `STRATA_SPEC_PROB_SKETCH=0` で上流と同じく head 全体から）。既定でオンのときは temperature 0.7 以上の要求だけに使い（`STRATA_SPEC_MIN_TEMP`）、
     その要求の窓は 4 トークンまでにします（`STRATA_SPEC_PROB_MAX_T`。標本抽出の下書きは 4 まで、greedy は 6 まで伸ばすと速いため）。
     abliterated 版の 6 チャット（28 W、temperature 1.0、seed 4 つの平均）で、従来の 28.61 tok/s に対し 30.54（+6.7%）。
     seed ごとの差（答えの文章の違い）は従来の 26.2〜30.3 から 29.9〜31.3 に縮みます。temperature 0.7 では差がありません。
     下書きの確からしさの関門は、既定では引いたトークンを試します（upstream #3416 の移植）。関門を通った下書きの確率の質量と、通らなかった行（NULL）を verify に渡し、通らなかった試みも提案の 1 回に数えます。
     `STRATA_SPEC_PROB_GATE=top` にすると、引く前に q のいちばん大きい確率を試す、前の形に戻ります。
     verify は提案の行の種類（mu の提案、点の提案、NULL の末尾、ただの追加）ごとに規則を変え、提案になかったトークンを下書きに受け取ったときは誤りのトークンを返して窓をそこで切ります。
     下書きの方針は、採られた行の数と提案が通らなかった回数を見て、次の窓の大きさを決めます。
     推測の確率を使うときは、CPU のエキスパートの行を窓の大きさに依らない計算で求めます（canonical の行はもともとそうなので、`STRATA_CANON=0` のときだけ変わります）。
   - 要求のペナルティ（repeat、frequency、presence）を、head の 1 ビットの写しが選んだ下書きの候補にも掛けます。HIP の統合 GPU では既定で入り、`XESTRATA_DRAFT_PENALTY=0` で外せます。ほかの GPU では `XESTRATA_DRAFT_PENALTY=1` で入ります。
     greedy の下書きはペナルティを掛けたあとの最大を選び、標本抽出の q はペナルティを掛けた候補から作ります。下書きは提案だけなので、答えと出力の分布は変わりません。
     Radeon 890M の presence_penalty 1.5 で、greedy は 39.75 から 40.93 tok/s（+3.0%）になり、temperature 0.7 は +0.2% で揺れの中でした。
   - `XESTRATA_SPEC_PROB_LENIENCE=l`（opt-in、出力の分布が変わります）: 標本抽出の下書きの受け入れ min(1, p/q) を、min(1, p/(l q)) に緩めます（0 < l < 1）。
     各語彙の確率は q と p の間に入り、増えても p/l までで、p が 0 の語彙は出ません。出力と p の KL は log(1/l) 以下です（0.8 で 0.22、0.5 で 0.69）。
     Radeon 890M の temperature 0.7 では、下書きの受け入れが 60.8% から 64.5%（0.8）、66.2%（0.5）に増え、decode は 0.8 が +3.6%、0.5 が +6.4% でした。
   - `STRATA_VERIFY_MARGIN=a,pmin`（opt-in、答えが変わります）: greedy の要求で、下書きが本体の argmax でなくても、本体の確率が argmax の a 倍以上かつ
     pmin 以上なら採って先へ進みます。abliterated 版の 6 チャット（28 W、`--spec 4`）で、0.5,0.3 は decode +3.3%（緩めて採った下書き 37 個、
     1 トークンあたり手放した対数確率 0.005）、0.3,0.2 は +6.2%（76 個、0.020）。答えは最初に緩めた所から別の言い回しになります。
     手放した対数確率の合計は serve のログに出ます。
   - 推測の層の head を 1 ビットの写しで絞ります（`STRATA_MTP_SKETCH`、既定）: 起動時に head の各行の符号と平均の大きさを作り、
     下書きの各段でそれで 128 行ごとに 4 つの候補を選び、候補の行だけを元の head で計算して選びます。head の読みが約 4 分の 1 になり、
     下書きが同じ確率で当たります（候補から外れるのは約 0.7%）。下書きは提案だけなので答えは変わりません（`STRATA_MTP_SKETCH=0` で全体の head）。
   - 日本語と英語の draft の語彙（`data/draft_vocab_ja.bin`、56,554 トークン）: 推測の層が読むバイトが既定の語彙の約半分になります。
   - `STRATA_EXPERT_KEEP=N`（opt-in、答えが変わります）: トークンごとに重い順の N 個のエキスパートだけを計算します。
   - `STRATA_EXPERT_SER=Kmin,t`（opt-in、答えが変わります）: トークンごとに重い順の Kmin 個と、重みがそのトークンの最大の t 倍以上の
     エキスパートだけを計算します（ik_llama.cpp の SER）。28 W、rt、--spec 4 の 6 チャットで、6,0.2 は decode +1.4%（35.8 → 36.3 tok/s、
     教師強制の次のトークンの KL 0.056、top-1 92.8%）、4,0.4 は +5.1%（KL 0.218、top-1 83.6%）。同じ速さの `STRATA_EXPERT_KEEP` と比べ、
     穏やかな側（keep 8: +0.8%、KL 0.074）では質がよく、強い側（keep 6: +9%、KL 0.18）では劣ります。
   - `XESTRATA_TAIL_SKIP=kmin,tau[,L0[,L1]]`（opt-in、答えが変わります）: 層 L0〜L1（既定はすべての層）で、トークンごとに重い順の kmin 個より後ろの
     エキスパートのうち、重みが tau 以下のものを省きます（上流の Inkling-2-Mini の `--turbo` の規則。decode の窓だけに効き、MTP の層と prefill では省きません）。
     `XESTRATA_EXPERT_SER` は最大に対する比で省きますが、こちらは重みそのもので省きます。残した重みは調整しません（`XESTRATA_TAIL_RESCALE=1` で、省く前の合計に合わせます）。
     Radeon 890M では、6,0.08 が greedy +3.7%、temperature 0.7 +5.2% でした（1 トークンごとに読むエキスパートが 33.7% 減り、教師強制の KL 0.113、top-1 88.3%）。
     6,0.06 は KL 0.052 ですが、MTP の下書きの採択が減った分で、速さは −1.6% でした。`XESTRATA_TAIL_STATS=1` で、省いた割合を要求ごとに出します。
   - `STRATA_VERIFY_ECAP=N`（opt-in、答えが変わります）: 推測の窓が読むエキスパートの選択を、トークン 0 の全部と、下書きの行の重い順 N−10 個
     までに抑えます（上流 PR #3545 の移植）。上限つきの行（トークン 1 以降）は停止トークンを選びません: 落としたエキスパートなしの
     logits が停止トークンに当たると答えが途中で終わるためで（PR の追記にある不具合）、本当の停止は次の窓のトークン 0 で出ます。
     890M では窓が短いので（平均 3 行）効きません: 16 / 20 / 26 で decode 35.7 / 36.1 / 35.9 tok/s（何もなし 35.8）、教師強制の
     KL 0.456 / 0.275 / 0.136（ガードを入れる前の値）、下書きの採択率 75% → 69%（16）。
- **prefill:**
   - 密な行列積は起動時に oneMath のライブラリ（rocBLAS）と自身の WMMA のカーネルの速さを比べて速い方を取ります
     （HIP の GPU のみ）。`STRATA_BLAS=1` でライブラリ、`STRATA_NO_BLAS=1` で自身のカーネルに固定できます。
   - 自身の WMMA のカーネル（mma_gemm）は、同時に走るワークグループが出力の小さな四角を受け持つ順（8 x 8 タイルのブロック、`STRATA_MMA_BLOCK`）で、
     2 MB の L2 に読む行が残るようにします。
   - エキスパートの int8 の積（MMQ）は、層のエキスパートがすべてキャッシュにあれば blob をその場で読みます（グループへの gather や
     MMQ ring へのコピーを省く、`XESTRATA_PREFILL_MMQ_INPLACE=0` で元に戻せます。1 回に積むエキスパートの数は `XESTRATA_PREFILL_MMQ_GROUP` で、HIP の内蔵 GPU では既定 32、ほかの GPU では 16）。
     WMMA 版は出力の staging をローカルメモリに取らず、WGP に 2 ワークグループが載るようにします。
   - 密な射影（attn_qkv・attn_gate・ssm_out・attn_q/k/v・attn_output・shared expert）も、型と形が合うもの（出力が 128 の倍数）は
     FP16 に戻さず同じ int8 の積で掛けます（1 つのエキスパートに T 行、128 行のタイル）。523 トークンの prefill 2.68 → 2.44 s、
     3,481 トークン 13.4 → 12.8 s。答えは int8 の丸めの分だけ変わることがあります（523 トークンは同一、3,481 トークンは 2 語）。
     `STRATA_PREFILL_DENSE_MMQ=0` で FP16 に戻せます。hyper-connection の down/up（BF16、出力 320）を Q8_0 の写しから同じ形で掛ける
     `STRATA_PREFILL_HC_MMQ=1` もありますが、890M では hc read が 1,313 → 1,397 ms と遅くなるので既定はオフです。
   - AMD のデバイスコンパイルではカーネルに必要なワークグループの大きさを付け（`STRATA_AMD_REQD_WG`）、intel/llvm への修正
     `hip-reqd-work-group-size` がそれをバックエンドのレジスター予算に渡します（それまでは全カーネルが 128 VGPR で spill していました）。
     そのため密な積は長い prompt の大きい積に 64 x 128 のタイル（`STRATA_MMA_SHAPE=7`、2048 行以上かつ 2048 列以上など）を取り、
     MMQ は decoder を load と decode に分けてステップの load を先に出し、格子表をローカルメモリに置き、スケールを 1 つの fma で掛けます。
   - エキスパートのキャッシュの host USM は、HIP では GPU がキャッシュできるメモリ（`hipHostMalloc` の NonCoherent、`STRATA_HOST_NC=0` で元の
     host USM）に取ります: その場で読む MMQ が 2 倍ほど速くなります（523 トークンの prefill 3.16 -> 2.68 s）。
   - 必要なワークグループの大きさは QSA の prompt attention（PromptAttnMma: spill 83 → 0、3,474 トークンの attention 1.99 → 1.22 s）、
     GDN の key-head の recurrence（908 → 602 ms）、decode の密な GEMV と HC の読みにも付けてあります。
     prompt attention の p.v の累積は WMMA の累積器の配置のままレジスターに置き、staging のタイルとサブグループのバリアを外しています（1.22 → 1.15 s）。
   - prompt の DeltaNet の再帰は 16 トークンのチャンクで RDNA3 の WMMA に載せます（`STRATA_GDN_CHUNKED`、既定、64 トークン以上）: 準備のカーネルが
     各チャンクの T = (I + A)^-1 と P を先に作り、スキャンは value head ごとに状態を WMMA の累積器に持ちます。1 層の再帰と norm が
     3,481 トークンで 14.4 → 8.0 ms、prefill は 2〜3% 短くなります。k・q・T・P と状態を FP16 に丸めるので、答えが変わることがあります
     （20 の prompt の次のトークンの KL 平均 0.020、最も確率の高いトークンは同じ）。`STRATA_GDN_CHUNKED=0` で FP32 のカーネル。
   - gfx1150 では、QSA の prompt attention の q と p を FP16 の 1 枚で持ち（`STRATA_PA_FAST`）、ハイパーコネクションの読みの up と mix を
     1 つのカーネルにしています（`STRATA_HC_UPMIX`）。Strata-rdna3 からの移植で、prefill は合わせて 4〜5% 速くなります（[XE](docs/XE.ja.md#strata-rdna3-からの移植)）。
   - HIP の統合 GPU では、エキスパートの int8 の down の積が行を FP16 で書き、combine がそれを読みます（`STRATA_PF_DM16`、既定）。1 層が書いて読み戻す
     行の量が半分になり、15,251 トークンの prompt の prefill は 313.3 → 316.5 tok/s（+1.0%）です。FP16 の丸めのぶん答えが変わることがあります。
     `STRATA_PF_DM16=0` で FP32 の行に戻せます。
   - 自身のカーネルは rocBLAS と足す順が違い、MMQ のスケールの fma も丸めが変わるので、答えが丸めの差で変わることがあります（`STRATA_BLAS=1` なら密な積は元のまま）。

## 必要なもの

| | |
| --- | --- |
| GPU | AMD Radeon 890M（Ryzen AI 9 HX 370 の内蔵 GPU、gfx1150）。[AMD の GPU](#amd-の-gpu) も見てください。 |
| CPU | Ryzen AI 9 HX 370（12 コア 24 スレッド、AVX-512）。 |
| RAM | 64 GB（IQ2_XS のエキスパート約 34 GiB をすべて RAM に置きます）。[モデル](#モデル)。 |
| ディスク | モデルに 68 GB、MTP 層に約 6 GB。NVMe の SSD。 |
| OS | Fedora 44（ディストリビューションの ROCm 7.1.1）。上の表の XeStrata-890M の列は、Fedora 45（ROCm 7.2.2）でソースからビルドして測りました。 |
| BIOS | GPU へのメモリの割り当て（VRAM）は既定（512 MB）のままで構いません。エキスパートは host USM に置くので、割り当てを増やす必要はありません。カーネルの起動オプション（`ttm.pages_limit` など）も変えません。 |


### AMD の GPU

このフォークが対象にするのは Radeon 890M（gfx1150）だけです。

- Fedora 44 の ROCm 7.1.1 の rocBLAS は gfx1150 のコードを持ちます。hipBLASLt は持ちませんが、密な行列積は自身の WMMA のカーネルで計算するので構いません
  （起動のログの `rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` は無害です）。
- Ubuntu 26.04 の rocBLAS は gfx1150 のコードを持ちません。Fedora 44 を使ってください。
- 自分の GPU の gfx は、`./setup.sh --check` が GPU の名前の後ろに出します。

## モデル

このフォークで動かして測っているのは、Qwen3.8-Flash-Next の **IQ2_XS**（[ISTA-DASLab の GSQ-RCO の圧縮版](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、
ダウンロード 68 GB）です。`--expert-cache 24576` でエキスパートをすべて RAM に置き、約 34 GiB を使います。
ほかの大きさや版はこのフォークでは動かしていません。エキスパートの全部を RAM に置けなければ、`--expert-cache` を小さくします
（起動時のログの空きのメモリを見て決めます）。
元の XeStrata が扱うほかの文章のモデル（SC117 Swift、Signal-2、Sync、Qwen3.8-27B YASAKANI、Inkling-2-Mini（QSA）、SenseNova-Loop-9B、ERNIE-5.5、GigaChat 4 37B-A4B ほか）も setup で選べます。
このフォークでは動かしていません。一覧は [docs/MODELS.ja.md](docs/MODELS.ja.md) にあります。
文章のモデルを入れずに、画像の生成と道具と動画だけを使う `image-only` も選べます。

### Qwen4-35B-A3B

Qwen4-35B-A3B（35B、稼働 3B）も 890M で動きます。
setup ではまだ選べないので、エンジンを Qwen4-35B-A3B の形（`-DSTRATA_GEOMETRY=q4_lite`）でビルドし、モデルのファイルを変換して使います。
この形でビルドしたエンジンでは、Qwen3.8-Flash-Next は動きません。手順は [docs/MODELS.ja.md](docs/MODELS.ja.md#qwen4-35b-a3b) を見てください。

890M での速さです（エキスパートはすべて RAM に置きます。decode は短い会話 6 つ、greedy、200 トークン）。

| ビルド | シャード 1 | decode（MTP あり） | decode（MTP なし） | prefill 3,389 トークン |
| --- | ---: | ---: | ---: | ---: |
| [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) の IQ2_S | 13.4 GB | 62.7 tok/s | 36.6 tok/s | 622 tok/s |
| GSQ-RCO の IQ3_XXS | 15.5 GB | 53.7 tok/s | 34.5 tok/s | 610 tok/s |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) の UD-IQ4_XS | 20.5 GB | 47.2 tok/s | 30.1 tok/s | 589 tok/s |

どのビルドにも、別に PLE の表（Unsloth のシャード 2、11.5 GB）が要ります。
元の Qwen4-35B-A3B は、日本語の答えに簡体字やハングルが混ざることがあります。
[Enpitsu-JA](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF) の出力の head をほかのビルドに移すと（`tools/qwen4_output_head.py`）、速さは同じまま混入が止まりました。
その代わり、韓国語と簡体字の中国語へは訳せなくなります。

### 画像の生成（任意）

文章のモデルと一緒に（`image-only` なら画像のモデルだけを）、Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、
P-H3-Image、Nemotron-Labs-Image-30B-A3B（英語のプロンプトだけ。NVIDIA の非商用のライセンス）から
画像のモデルを入れられます。`xestrata --setup` で選ぶか、`xestrata --setup --images qwen-image-turbo` のように指定します。
画像のモデルには文章のモデルとは別に 16〜20 GB の RAM が要ります（HunyuanImage 3.0 は約 50 GB）。
LoRA の学習もブラウザからできます（[LORA_TRAIN](docs/LORA_TRAIN.ja.md#ブラウザからの作成と-api)）。
既定の組み合わせは -uncensored 版です。
Tools のタブの 5 つ目の道具 Unlimited-SVG（MIT）は、画像を編集できる SVG に変えます（`POST /v1/images/vectorize`、同梱のスキル `vectorize-image`）。
選び方、使い方、API、同梱のスキル（`p-h3-image`、`nemotron-labs-image`、`vectorize-image` など）は [docs/IMAGE.ja.md](docs/IMAGE.ja.md) にあります。

### 翻訳（任意）

PLaMo 3 Translate の 2B・0.8B・8B を入れると、DeepL と LibreTranslate の API、OpenAI 互換の API、
Web の Translate タブで訳します。既定は RAM に合わせて 2B か 0.8B です（[docs/TRANSLATE.ja.md](docs/TRANSLATE.ja.md)）。

## インストール

Fedora 44 で、次の 3 つのどれかで入れます。rpm がいちばん簡単です。
どれも、setup が GPU を見て [890M 向けの設定](#890m-向けの設定)を書きます。

### 1. rpm（Fedora 44）

1. [Releases](https://github.com/ruc1j/XeStrata-890M/releases/latest) から `xestrata-free-<版>.fc44.x86_64.rpm` と `SHA256SUMS` をダウンロードし、確かめます。

   ```bash
   sha256sum -c SHA256SUMS --ignore-missing
   ```

1. 入れます。ROCm のライブラリ（HIP、rocBLAS、hipBLASLt）は rpm が推奨の依存として一緒に入ります。

   ```bash
   sudo dnf install ./xestrata-free-0.2.29-2.fc44.x86_64.rpm
   sudo usermod -aG render,video $USER    # /dev/kfd と /dev/dri/renderD* を開けるように。ログインし直します
   ```

1. 端末で `xestrata --setup` を実行し、質問に答えます。質問は Enter を押せばおすすめの選択になります。
   setup は GPU と RAM と CPU を確かめ、モデルをダウンロードして起動し、ブラウザで `http://127.0.0.1:8095` を開きます。
   足りないものがあれば、入れるコマンドを出して止まります。
   - モデルと大きさ: Qwen3.8-Flash-Next の IQ2_XS。
   - 文脈の長さ: 一度に覚えておける文章の量です。Enter でこの PC への推奨になります（RAM 64 GB の 890M では 128K）。
   - 画像: 画像も読ませるかどうか。
   - 画像を作るモデル: どのモデルを入れるか。none で入れません（[画像の生成](docs/IMAGE.ja.md)）。
   - 翻訳のモデル: 既定は auto（RAM に合わせて PLaMo 3 Translate の 2B か 0.8B）で、no で入れません（[翻訳](docs/TRANSLATE.ja.md)）。
   - 拒否の方向の除去: モデルが要求を断ることを減らす制御ベクトルです。Qwen3.8-Flash-Next など対応するモデルでは既定で使い、答え方が変わります。
     off で使いません。使う前に[説明](docs/DETAILS.ja.md#拒否の方向の除去--refusal-removal)を読んでください。
   - Looped の推論: Qwen3.8-Flash-Next に 2 周のアダプターを足すかどうか。890M では既定で off です（[890M 向けの設定](#890m-向けの設定)）。
1. 次からは `xestrata` で起動します。止めるときはそのウィンドウを閉じます。

- 置き場所: モデルのファイルは `~/.local/share/xestrata`（68 GB と MTP 層の約 6 GB）、設定は `~/.config/xestrata`、ログは `~/.local/state/xestrata` です。
  `/usr` には何も書きません。
- 更新: 新しい rpm を同じように `sudo dnf install ./<ファイル>.rpm` で入れます。サーバーは新しいリリースが出ると About に知らせます（`xestrata --check-update` でいつでも確かめられます）。
- 消す: `xestrata --remove-data` でモデルのファイル・設定・ログを消してから（大きさを見せて確かめます）、`sudo dnf remove xestrata-free` です。

### 2. Podman

ホストには Podman と podman-compose だけを入れます。XeStrata は Fedora 44 のコンテナに入り、最新のリリースの rpm をコンテナの中で取ってきます（rootless）。
ROCm はコンテナの中に入るので、ホストの ROCm の版は問いません。

```bash
git clone https://github.com/ruc1j/XeStrata-890M.git && cd XeStrata-890M/container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # イメージ。最新のリリースの rpm と ROCm のライブラリを入れます
podman compose run --rm xestrata --setup     # 質問に答えます。モデルをダウンロードします
podman compose up -d                         # http://127.0.0.1:8095（podman compose down で止めます）
```

- **podman-compose**: `PODMAN_COMPOSE_PROVIDER` で `podman compose` が podman-compose を使います。Docker の compose プラグインも入っていると、
  指定しなければそちらが使われ、Podman の API ソケットが動いていないと止まります。
- **ホストに要るもの**: amdgpu のカーネルドライバー（Fedora 44 なら元から）と、自分のユーザーが `render` と `video` のグループにいること
  （`sudo usermod -aG render,video $USER`）。ROCm はコンテナの中に入ります。
- **設定とモデル**: ホストの `~/.config/xestrata`・`~/.local/share/xestrata`・`~/.local/state/xestrata` をそのまま使います。
  rpm と同じモデルのファイルと設定を共有します。
- 詳しくは [docs/BUILD.ja.md](docs/BUILD.ja.md#podman) にあります。

### 3. ソースから

1. Fedora 44 で、ビルドに要るパッケージと ROCm を入れます（`./setup.sh --packages fedora44/amd --license free` も同じ 1 行を出します）。

   ```bash
   sudo dnf install python3 git cmake ninja-build gcc-c++ lld hwloc-devel libzstd-devel libzstd-static \
     vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers blosc2-devel \
     rocm-hip-devel rocm-device-libs rocm-clang rocm-clang-runtime-devel rocblas-devel hipblaslt-devel hipblas-common-devel
   ```

   自分のユーザーが `/dev/kfd` と `/dev/dri/renderD*` を開けるようにします（`sudo usermod -aG render,video $USER` のあと、ログインし直します）。
1. リポジトリを取ってきて、setup を実行します。

   ```bash
   git clone https://github.com/ruc1j/XeStrata-890M.git
   cd XeStrata-890M
   ./setup.sh --license free
   ```

   setup は GPU と RAM と CPU を確かめ、intel/llvm（v7.2.1、ROCm の HIP のターゲット付き）をここでビルドするかを尋ね、
   エンジンをビルドし、モデルをダウンロードして起動し、ブラウザで `http://127.0.0.1:8095` を開きます。質問は rpm のときと同じです。

- 時間: 初回はダウンロード（68 GB）と intel/llvm とエンジンのビルドに時間がかかります。途中で止めても、次は続きから始まります。
  GPU のコードは初めて使うときにドライバーがコンパイルするので、最後にモデルを一度動かしてそれを済ませます。
- 置き場所: モデルのファイルは XeStrata のフォルダーの隣の `XeStrata-data`、モデルの設定（`xestrata-<モデル>.json`）は `~/.config/xestrata`、ログは `~/.local/state/xestrata` に置きます（rpm と同じ）。
- **次からは** `./setup.sh` を実行すると、すぐに起動します。止めるときはそのウィンドウを閉じます。
  端末での会話は `.venv/bin/python chat.py` です。
- **更新**: `git pull` のあと `./update.sh` を実行すると、エンジンと Python のパッケージとモデルの設定を更新します（モデルは起動しません）。
- **消す**: `./setup.sh --remove-data` でモデルのファイル・設定・ログを消してから（大きさを見せて確かめます）、フォルダーを消します。

ビルドの詳しい説明（free 方式、intel/llvm のビルド、setup の振る舞い）は [docs/BUILD.ja.md](docs/BUILD.ja.md) にあります。

### 890M 向けの設定

setup は、GPU の名前ではなく性質を見て、890M 向けの設定を書きます。
統合 GPU の AMD の GPU で、BIOS の割り当て（VRAM）がエキスパートを収めず、RAM がモデルを収める PC（この 890M の PC）では、
モデルの設定 `xestrata-iq2_xs.json`（`~/.config/xestrata/`）に次が入ります。

```json
"args": [ ..., "--expert-cache", "24576", ..., "--mmap-experts", "--no-prefill-borrow" ],
"env": { "STRATA_CACHE_HOST": "1" }
```

エキスパート 24,576 個（約 34 GiB）をすべて RAM（host USM）に置き、GPU がそこを直接読みます（[しくみ](#しくみ)）。
エキスパートはモデルのファイルから OS のファイルキャッシュを通して読み（`--mmap-experts`）、prompt の経路は自分のバッファーを持ちます（`--no-prefill-borrow`）。
起動時の空き RAM が足りなければ、エンジンが個数を減らします。
元の XeStrata と同じ経路（decode 15〜22 tok/s）に戻すには、`xestrata --setup --host-cache off`（ソースからは `./setup.sh --setup --host-cache off`）で設定を書き直します。
RAM がモデルを収めない PC（low-RAM モード）では、この設定は書かず、元の経路のままです。

- KV キャッシュ（`--kv`）: 統合 GPU の AMD の GPU では、setup は 8K を超える文脈で 8 ビット（`int8`）を書きます。
  元の XeStrata の既定の回転した 6 ビット（`i6r`）は、この fork の prompt の注意が読めず、prefill が少し遅くなるためです。
  `i6r` にするときは `xestrata --setup --kv i6r` で設定を書き直します。
- Looped の推論（`--loop`）: 統合 GPU の AMD の GPU では、setup は Qwen3.8-Flash-Next に Looped のアダプターを既定で足しません。
  2 周ではトークンごとにループする層を 2 回通り、KV キャッシュも約半分増えます。890M ではこのアダプターを測っていません。
  入れるときは `xestrata --setup --loop on` で設定を書き直します。
- 日本語で使うなら、`xestrata --setup --draft-vocab ja` で、推測の層の語彙を日本語と英語のもの（`data/draft_vocab_ja.bin`）にします。
  答えは変わらず、少し速くなります。選んだ語彙は次の setup でも保たれます。
- 起動中は PC が重くなります: モデルを起動すると、エキスパート約 34 GiB を RAM に読み込みます。初回はとくに時間がかかり、
  1〜3 分ほど PC の反応が遅くなることがあります。ウィンドウを閉じずに待ってください。
- RAM の余裕: エンジンは Linux が返せるメモリから 6 GiB（`STRATA_UMA_HEADROOM_GIB`）を引いた分を GPU の空きとして数えます。
  64 GB の PC でほかのプログラムをあまり動かさないなら、`"env"` に `"STRATA_UMA_HEADROOM_GIB": "3"` を足すと文脈に使えるメモリが増えます
  （setup は `"env"` を `STRATA_CACHE_HOST` だけで書き直すので、setup のあとに足します）。
- エキスパートは RAM に固定します: エンジンは、RAM に置いたエキスパートを `mlock` で固定し、OS が swap に出さないようにします（swap に出ると、ページが戻るまで GPU が待ちます）。
  memlock の上限（`ulimit -Hl`）がエキスパートの大きさより小さいと、固定できず、setup が警告します（[詳細](docs/DETAILS.ja.md#ram-がモデルより少ないとき省-ram-モード)）。

**ログインしている間ずっと動かす**: `systemctl --user enable --now xestrata` で、最後に設定したモデルを起動しておきます
（ブラウザは開きません）。先に一度設定しておきます。
そのモデルをもう一度起動すると（`xestrata`）、2 つ目のサーバーは立てずに、動いているものにつなぎます。

**自分の PC に合わせる**: `xestrata --calibrate`（ソースからは `./setup.sh --calibrate`）は、エンジンの設定のいくつかをこの PC で測り、速いものを残します（5〜10 分ほど）。

**速さを測る**: `xestrata --bench` は、入れたモデル（`--model IQ2_XS` などで指定）のこの PC での速さと、どこに時間がかかっているかを測り、
データフォルダの `records/bench-<日時>/` に記録を書きます（40 分ほど。動いている XeStrata は先に止めます）。
記録はどこにも送りません。測るものと記録の中身は [docs/BENCH.ja.md](docs/BENCH.ja.md) にあります。

## 使い方

- ブラウザ: `http://127.0.0.1:8095`（モデルが起動すると自動で開きます）。**Chat**（会話）、**Images**（画像）、
  **Tools**（拡大、修復、マスク、背景の除去、SVG への変換の道具）、**Video**（動画）、**Translate**（翻訳）、**Monitor**（モデルと GPU・CPU・RAM の様子）、
  **About**（設定とアドレス）の 7 つのタブがあります。
- 端末で会話: `xestrata chat`（ソースから入れたときは `.venv/bin/python chat.py`）
- アプリやコーディングエージェント: 「OpenAI 互換」の接続先として、ベース URL **`http://127.0.0.1:8095/v1`** を指定します。
  API キーとモデル名は何でも構いません。Anthropic の API を使うアプリは `http://127.0.0.1:8095/v1/messages` です。
  Responses API（`/v1/responses`）もあります。
- 思考の深さ: モデルは答える前に考えます。深さは **Off、Low、Medium、High** から選べます。チャットの画面のメニュー、
  `chat.py` の `/think low`、アプリの「reasoning effort」の設定で変えられます。Off がいちばん速く、難しい質問には High が向きます。
- 画像: チャットの画面では **Picture** を押します。`chat.py` では `/image <パス>` と入力します。アプリでは添付します。
- 画像を作る: Images のタブか、チャットで頼みます（[画像の生成](docs/IMAGE.ja.md)）。
- 画像・動画・翻訳の API: `/v1/images/generations`、`/v1/images/vectorize`、`/v1/videos`、`/v2/translate` のほか、LoRA の学習は
  `/v1/lora/jobs` から使えます（[IMAGE](docs/IMAGE.ja.md#api)、[TRANSLATE](docs/TRANSLATE.ja.md)、
  [LORA_TRAIN](docs/LORA_TRAIN.ja.md)）。
- スキルと MCP: 同梱のスキルは `GET /v1/skills`、`GET /v1/skills/<name>` で外から読み、
  XeStrata は MCP のツールを呼び、MCP サーバーとしても動きます（[DETAILS](docs/DETAILS.ja.md#api)）。
- スマートフォンや別の PC から: `./setup.sh --host 0.0.0.0 --api-key <秘密の文字列>` を実行し、
  サーバーのウィンドウに出るアドレスを開きます（[詳細](docs/DETAILS.ja.md#ストリーミングと接続)）。

**知っておくと良いこと**: 要求は 1 つずつ処理します（複数をまとめて decode するには `"parallel": N`、
[BATCHING](docs/BATCHING.ja.md)）。会話の最初のメッセージはすべて読み、あとは足された部分だけを読むので、
続きの返事はすぐに始まります。SearXNG 互換の検索サーバーを設定すると Web を検索できます
（[Web 検索](docs/DETAILS.ja.md#web-検索)）。llama-swap との組み合わせは
[LLAMA_SWAP](docs/LLAMA_SWAP.ja.md) にあります。

## 困ったとき

**最初の起動で PC が固まった、とても遅くなった**
起動中、とくに初回はよくあります。エキスパートを RAM に読み込んでいるところです。
ウィンドウを閉じずに待ってください。10 分たっても固まったままなら、PC を再起動し、ほかのプログラム
（とくにブラウザ）を閉じてからやり直してください。何度も起きるなら、小さい大きさ（Q2_0 か IQ2_XS）を選んでください。

**ダウンロードやインストールの途中で止まった**
`./setup.sh` をもう一度実行してください。止まったところから続けます。

**GPU が見つからない、使えないと言われた**
次の 2 つを確かめてください。

- ROCm のライブラリ（HIP、rocBLAS、hipBLASLt）が入っているか。[インストール](#インストール)のパッケージの行です。
- 自分のユーザーで `/dev/kfd` と `/dev/dri/renderD*` を開けるか（`render` と `video` のグループ）。

**起動のログに `rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1150.dat` と出る**
無害です。hipBLASLt が gfx1150 のカーネルを持たないという知らせで、密な行列積は自身の WMMA のカーネルで計算します。

**ポート 8095 はすでに使われていると言われた**
XeStrata がすでに動いています。そのウィンドウを探してください。ほかのプログラムが使っているなら、
`./setup.sh --port 8081` のように別のポートを選べます。

**とても遅く、ディスクのランプが点きっぱなし**
RAM が足りていません。ほかのプログラムを閉じるか、`--expert-cache` を小さくするか、小さい大きさ（Q2_0）を選んでください。

**答えの途中で「the engine stopped unexpectedly」と出た**
たいていは RAM 不足です（Linux がエンジンを止めます）。同じメッセージをもう一度送れば、エンジンは自動で起動し直します。
何度も起きるなら、ほかのプログラムを閉じるか、`--expert-cache` を小さくしてください。

**エンジンが止まり、ログに `gpu-failsafe` と出て、起動し直さない**
要求の途中で 60 秒進まないときや、GPU を 120 秒より長く待ったとき、エンジンは GPU が止まったという印
（`~/.config/xestrata/gpu_hang_<PCI のアドレス>.txt`）を残して止まります。
890M のような統合 GPU では、画面ごと固まるのを避けるため、PC を起動し直すまでエンジンは GPU を開かず、サーバーも起動し直しません。
PC を起動し直すと印は消えます。起動し直さないときは、GPU が動いていることを確かめてから印のファイルを消すか、
エンジンの環境に `XESTRATA_IGNORE_HANG=1` を置きます（エンジンの `--clear-hang` も印を消します）。

**長い生成の途中で遅くなる**
GPU が 95 度に達するとクロックが絞られます。ノート PC の吸気を塞がないでください。
APU の電力の上限（PPT）を上げても、長い生成では熱で遅くなります（28 W のままを勧めます）。

**プロンプトが文脈の長さを超えると言われた**
会話が、選んだ文脈の長さより長くなっています。新しい会話を始めるか、`./setup.sh` で長い文脈を選び直してください。

**解決しないとき**
[詳しい対処の表](docs/DETAILS.ja.md#困ったとき)を見てください（画像の生成は [IMAGE](docs/IMAGE.ja.md#困ったとき)）。
  端末を操作できる LLM エージェントには、[復旧と原因調査の指示書](docs/DIAGNOSE.ja.md)と症状を渡せます。
[issue](https://github.com/ruc1j/XeStrata-890M/issues) を立て、`~/.local/state/xestrata` の `xestrata-<モデル>.log` を添付してください。

## しくみ

このようなモデルはふつう数百 GB の GPU のメモリを持つサーバーで動かします。890M では CPU と GPU が 1 つの RAM を分け合うので、
XeStrata-890M は **RAM 全体を GPU のメモリとして使います**。

- **モデルは 24,576 個の小さな専門家（エキスパート）の集まり**で、1 語を書くのに使うのはそのうち 10 個だけです。
  このフォークはすべてのエキスパート（IQ2_XS で約 34 GiB）をホストのメモリに置き、GPU が直接読みます。
  GPU のプール（GTT）にはどの語にも必要な層、KV キャッシュ、作業用のメモリを置きます。
- **GPU** がどの語にも必要な計算とエキスパートの計算をすべて受け持ちます。decode では CPU はほとんど働きません。
- **SSD** には大きな表を置き、1 語ごとにその数行だけを読みます。
- 推測してから確かめる: モデルに組み込まれた小さな助手（MTP 層）が次の数語を推測し、大きなモデルがそれをまとめて確かめます。
  合っているものは残し、次の 1 語は自分で書きます。決めるのはいつも大きなモデルなので、答えの品質は変わりません。
- **長い文章は大きな塊で読みます**（一度に最大 32,768 トークン）。prefill の密な行列積は 890M の WMMA で、
  エキスパートの積は int8 の WMMA で計算します。

文章の 2 つのエンジンも、画像の DiT や VAE も、行列積・注意（XeFlash）・Walsh-Hadamard 変換・エキスパートの配分などの部品は共通です。
カーネルのレジスターの退避をドライバーに尋ねる `--spill-scan` と、GPU が止まったあとの起動を守る仕組み（`--clear-hang`）も共通です。
各部分の詳しい説明は [docs/DETAILS.ja.md](docs/DETAILS.ja.md#しくみ) にあります（元の XeStrata の説明です）。

## 開発する人へ

報告やプルリクエストを送る前に、[CONTRIBUTING.ja.md](CONTRIBUTING.ja.md)（機器に依存しないこと、ライセンス、
GPL 第 7 条の追加の許可、取り込む変更の条件、報告の仕方）を読んでください。

- ビルド: free 方式だけです（`build/free`、`-DSTRATA_LICENSE=free`、intel/llvm v7.2.1 を `tools/intel_llvm_build.py` で HIP 付きにビルドしたもの）。
  手順は [docs/BUILD.ja.md](docs/BUILD.ja.md) にあります。この機械の事実（パス、設定、道具）は `LOCAL.md`（git には入れません）に書きます。
- カーネル単体の計測: `build/free/gemm_bench`（密な積）、`iq_mmq_parity --bench`（エキスパートの int8 の積）、`expert_bench`、`gdn_bench`、`gr_bench`、`mmvq_bench`。
  単体はクロックを固定せず高い側（`dpm high`）で測り、A/B は同じ条件で交互に、GPU を冷ましてから測ります（熱で数 % 動きます）。
  `STRATA_PREFILL_TIMING=1` で prefill の段階ごとの GPU 時間がログに出ます。
- ISA の確認: `-fsycl-device-only` で bitcode を出し、intel/llvm の `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1150` でアセンブリにして、
  メタデータの `.vgpr_count` と `.vgpr_spill_count` を見ます。AMD の backend はカーネルのレジスター予算を必要なワークグループの大きさから決めるので
  （intel/llvm への修正 `hip-reqd-work-group-size`）、カーネルには `STRATA_AMD_REQD_WG` を付けます。付けないカーネルは 1024 ワークアイテム分の
  128 VGPR に抑えられ、溢れます。
- 守ること: [AGENTS.md](AGENTS.md)。890M 向けの分岐は GPU の名前ではなく報告される性質（統合 GPU、HIP の backend、WMMA の有無）か環境変数の opt-in で選びます。
  リント（`tools/lint/run.sh`）、テスト（CTest、`python -m unittest`）、ライセンスの表示もそこにあります。
  計測の記録は git に入れません。
- モデルの情報: 版・大きさ・勧め方は [docs/MODELS.ja.md](docs/MODELS.ja.md) にあります（元の XeStrata のものです）。
- README と docs: 日本語版（README.ja.md、docs/*.ja.md）を先に書き、英語版（README.md、docs/*.md）はその訳です。
  `docs/` は元の XeStrata のものです。

## クレジット

- 元のソフトウェア: MistVVK と XeStrata の貢献者による [XeStrata](https://github.com/MistVVK/XeStrata)、
  その元の、Niko1221 と Strata の貢献者による [Strata](https://github.com/Niko1221/Strata)。
- モデル:
   - Qwen チームの [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)。
   - [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) による圧縮版（IQ2_XS）と、
     [Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)。
   - UkisAI による [Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)。
   - [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) による UD-IQ4_XS、UD-Q4_K_XL、UD-Q5_K_XL、UD-Q6_K_XL、Q8_0。
   - agentionai による [Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) と [Gyro-Coder](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF)。
   - huihui-ai による [abliterated 版](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)。
   - Ornith AI の [Ornith-1.5](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)（GSQ-RCO は pfeifferj）、LLM-jp の [llm-jp-4.1](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf)、
     Qwen の [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)、Z.ai の [GLM-5.3-Flash](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)（どちらも GGUF は Unsloth）。
   - Thinking Machines の [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（`.strata` のファイルは upstream の [Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)）。
   - Qwen の [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)（GGUF は Unsloth）と、HauhauCS による拒否を外した版の [Qwen3.5-9B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive)。
   - 元の XeStrata から来たほかのモデル: Qwen の Qwen3.8-27B、hiruhiru2005、SC117、yasakani-dev、shibadogcap（Usuzumi）、Edge0、
     Baidu（ERNIE-5.5 と Unlimited-SVG）、SaluteDevices（GigaChat 4 37B-A4B）、alesha-pro の Looped-Qwen3.8-Flash-Next、
     sliderforthewin の Looped-Qwen3.8-27B、higa2515 と tamanekokoro の QSA の indexer、SenseNova、Preferred Networks（PLaMo 3 Translate）、CircleStone Labs ほか。
     個別の名前とライセンスは [モデルの一覧](docs/MODELS.ja.md) と [DETAILS のクレジット](docs/DETAILS.ja.md#クレジットとライセンス) にあります。
   - 画像の生成: Qwen の Qwen-Image-2.1、Microsoft の Mage-Flow、RicemanT の MageTrail と Black Forest Labs の Flux2 VAE、Tencent の HunyuanImage 3.0、OpenMOSS の MOSS-Image、PrunaAI の P-H3-Image、NVIDIA の Nemotron-Labs-Image-30B-A3B、文の読み手の Qwen3-VL と Qwen3.5-9B（[IMAGE](docs/IMAGE.ja.md#ライセンス)）。

  モデルのファイルには、それぞれのライセンスが適用されます。
- 使っている部品:
   - [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)（MIT）の一部。Gyro の形式は agentionai の llama.cpp のフォーク（MIT）から。
   - Peasant Smith と Project Maya の貢献者による [Project Maya](https://github.com/mw00/project-maya)（MIT）: server のループ対策（`serve/loop_guard.py`）。
   - [oneMath](https://github.com/uxlfoundation/oneMath)（Apache-2.0）: rocBLAS の後端（起動時の比較と `STRATA_BLAS=1`）。
     CMake が XeStrata の変更の入ったフォーク（[MistVVK/oneMath](https://github.com/MistVVK/oneMath)、同じライセンス）から取得します。
   - [intel/llvm](https://github.com/intel/llvm) の DPC++（Apache-2.0 WITH LLVM-exception）: コンパイラと SYCL の実行時。
     XeStrata の修正（`third_party/main/intel-llvm/patches/`、同じライセンス）を当ててビルドします。
   - AMD による [ROCm のデバイスライブラリ](https://github.com/ROCm/llvm-project/tree/f30ae3e6b680ad23dcf522e668c6d4c5c90838d0/amd/device-libs)（University of Illinois/NCSA）:
     intel/llvm と一緒にビルドし、AMD の GPU 向けのコードがリンクします。
     そのビルドに渡す機能の指定は、Debian の [rocm-llvm](https://salsa.debian.org/rocm-team/rocm-llvm) のパッケージ（Expat）の `debian/rules` から写しました。
   - 画像のエンジンの注意の計算: [oneDNN](https://github.com/uxlfoundation/oneDNN)（Apache-2.0、Intel の GPU）、[AOTriton](https://github.com/ROCm/aotriton)（MIT、AMD の GPU）、
     [cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend)（Apache-2.0、一部 MIT、NVIDIA の GPU）。参照画像の読み込みに [stb_image](https://github.com/nothings/stb)（MIT か Unlicense）。
   - AMD の GPU の int8 の積と注意: Comfy Org の [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)（Apache-2.0）。
   - 翻訳の言語の判定: [py3langid](https://github.com/adbar/py3langid)（BSD-3-Clause）。チャットの図: [mermaid](https://mermaid.js.org/)（MIT）。
   - YASAKANI、Sync-Strata、Edge0、radiance、vllm-hf-int4-g16-xpu、SageAttention、ai-toolkit、vLLM-Omni、jasontitus の loopedqwen（ループのモデルのもとの考え）など、元の XeStrata が取り込んだもの（[NOTICE](NOTICE)）。
   - [quantscope](https://github.com/1872183316/quantscope)（MIT か Apache-2.0）: `setup.py --inspect` が GGUF の中身を確かめるのに使います。
   - 画面のフォント [Outfit](https://github.com/Outfitio/Outfit-Fonts)（SIL Open Font License 1.1）。
   - チャットの数式を描く [KaTeX](https://katex.org/)（MIT）。
- 参考にした考え方: 元の XeStrata の[クレジット](https://github.com/MistVVK/XeStrata#credits)にあるもの。
   - Inco AI と Splash の貢献者による [Splash](https://github.com/incoai/splash)。
   - Neroued による [ninfer](https://github.com/Neroued/ninfer)。
   - syv.ai と HyperQwen の貢献者による [HyperQwen](https://github.com/syv-ai/HyperQwen)。
   - Peasant Smith と Project Maya の貢献者による [Project Maya](https://github.com/mw00/project-maya)（VRAM にないエキスパートを CPU と PCIe に分ける数の決め方、SSD から読むエキスパートを順位で飛ばすやり方）。
   - maxfridbe による [nextsycl](https://github.com/maxfridbe/nextsycl)（Qwen3.5 系のモデルの decode でカーネルをまとめるやり方）。
   - nicejunjie による [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) と、xyzzing による [Strata](https://github.com/xyzzing/Strata) の RDNA の移植（prefill の 3 つのカーネル: [XE](docs/XE.ja.md#strata-rdna3-からの移植)）。
  IQ4 の表引きの形は llama.cpp の HIP 版を参考にしています。
- 部品の一覧は [third_party/main/README.md](third_party/main/README.md)、詳しくは [docs/DETAILS.ja.md](docs/DETAILS.ja.md#クレジットとライセンス) にあります。

## ライセンス

XeStrata は自由ソフトウェアです。MistVVK と XeStrata の貢献者が XeStrata のために書いたコードは
[GNU Lesser General Public License の第 3 版以降](COPYING.LESSER)（`COPYING.LESSER` と `COPYING`）で、
それらを組み合わせた XeStrata 全体も同じライセンスで配布します。このフォークも同じです。ただし、Strata と ggml / llama.cpp から来たコード（MIT）と
下に挙げる部品は、元のライセンスのままです。

- **メーカーの計算ライブラリと OS のランタイムとのリンク**: GPU や CPU のメーカーが自社の製品向けに出している計算ライブラリとその実行時ライブラリ
  （oneMKL や Intel oneAPI のコンパイラの実行時ライブラリ、cuBLAS や CUDA のランタイムとドライバなど）、
  OS とその標準のコンパイラの C・C++ の実行時ライブラリ（Microsoft の Universal C Runtime や Visual C++ の実行時ライブラリなど）とリンクしたものも配布できます。
  GPL 第 3 版の第 7 条による追加の許可で、文面は [NOTICE](NOTICE) にあります。このフォークが使う ROCm は自由ソフトウェアなので、この許可は要りません。
- **Strata と ggml から来たコード**: MIT ライセンスの Strata と ggml / llama.cpp から来たコード（`src/` に書き写したカーネルを含む）は、
  MIT のままです。XeStrata が変えていない Strata のファイルは MIT だけで、XeStrata が手を入れたファイルや書き写したコードを含むファイルは、
  XeStrata の変更とファイル全体が LGPL です（ヘッダーは `LGPL-3.0-or-later AND MIT`）。著作権表示と許諾表示は [NOTICE](NOTICE) にあります。
  Debian の rocm-llvm のパッケージ（Expat）から `tools/intel_llvm_build.py` に写した部分も同じです。
- **例外**: `third_party/` の次のものは、元のライセンスのままです。プロジェクトごとのフォルダーに、ライセンスの文書と一緒に置いています。
   - intel/llvm への XeStrata の修正のパッチ（`third_party/main/intel-llvm/`）: Apache-2.0 WITH LLVM-exception。
   - oneMath への XeStrata の変更（フォーク、`third_party/main/oneMath/`）: Apache-2.0。
   - oneDNN に当てるパッチ（`third_party/main/oneDNN/patches/`、oneDNN の pull request を CMake が取る tag に移したもの）: Apache-2.0。
   - comfy-kitchen に当てる XeStrata のパッチ（`third_party/main/comfy-kitchen/patches/`）: comfy-kitchen のライセンス（Apache-2.0）。
   - AOTriton を Windows 向けにビルドするための XeStrata のパッチ（`third_party/main/aotriton/`）: AOTriton のライセンス（MIT）。
   - Podman の seccomp の設定に io_uring を足したもの（`third_party/main/containers-common/`）: Apache-2.0。
   - 変えていない写し: ggml の `ggml-common.h` と、agentionai の llama.cpp の `ggml-common-tq.h`（`third_party/main/ggml/`、MIT）、
     `quantscope.py`（`third_party/main/quantscope/`、MIT か Apache-2.0）、`stb_image.h`（`third_party/main/stb/`、MIT か Unlicense）、
     py3langid（`third_party/main/py3langid/`、BSD-3-Clause）、mermaid の `mermaid.min.js`（`third_party/main/mermaid/`、MIT。束ねたパッケージのライセンスは `BUNDLED.md`）。
   - 画面のフォント Outfit（`third_party/main/outfit/`）: SIL Open Font License 1.1。
   - チャットの数式を描く KaTeX（`third_party/main/katex/`）: MIT。
   - `third_party/nonfree/`: 自由ソフトウェアでないもの。元のモデルのチャットテンプレートで、Qwen Community License 1.0 です。
- **`third_party/nonfree/` がなくても**、XeStrata はビルドでき、動きます。パッケージには入れていません。
- **パッケージに入れているほかのもの**: intel/llvm の SYCL の実行時（Apache-2.0 WITH LLVM-exception）、llama.cpp の gguf-py（MIT）、
  oneMath（Apache-2.0）、oneDNN（Apache-2.0）、AOTriton のライブラリとカーネル（MIT。中のカーネルは aiter（MIT）、FlyDSL（Apache-2.0）、Triton（MIT）の一部を含むことがあります）、
  comfy-kitchen の AMD の GPU 向けのモジュール（Apache-2.0）、py3langid（BSD-3-Clause）、mermaid（MIT ほか）を、それぞれのライセンスの文書と一緒に入れています。
  AMD の GPU 向けのコードは ROCm のデバイスライブラリ（NCSA）の一部を、画像のエンジンは stb_image（MIT）と、contrib-llvm の版では cuDNN Frontend（Apache-2.0、一部 MIT）を含むので、そのライセンスの文書も入れています。
  contrib-llvm の版の NVIDIA の GPU 向けのコードは、NVIDIA の libdevice の一部を含むことがあり、その部分は NVIDIA の CUDA Toolkit の使用許諾契約に従います。
  そのほかの自由ソフトウェアでないもの（oneMKL、cuBLAS、cuDNN、NVIDIA のドライバー）は入れていません。
- **モデル**: このリポジトリには含みません。モデルのファイルには、それぞれのライセンスが適用されます。
