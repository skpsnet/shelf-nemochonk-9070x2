# Shelf — NemoChonk Nano Dual RX 9070 / 9070 XT Fork

**日本語** | [English](README.en.md)

> **Summary (EN)**: A fork of [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf) optimized to run **NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview`, Mistral 5, EXL3-INT8)** on **dual 16 GB AMD RDNA4 GPUs (RX 9070 / RX 9070 XT × 2, TP=2)** using host-RAM expert offload and AVX-512 CPU split MoE (`130.36 tok/s` short decode / `120.10 tok/s` at 64K context). For general Shelf architecture, supported models, and full documentation, see the [upstream repository](https://github.com/kusuriya-labs/shelf).

## 概要・上流クレジット

本リポジトリは [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf)（MIT License、ベースコミット `4d17155`）のフォークです。**Radeon RX 9070 / RX 9070 XT（16 GB × 2, TP=2）環境で NemoChonk Nano（Mistral 5 系統, EXL3-INT8 3.25bpw）を高速に動かすための差分**のみをまとめています。

Shelf 本体および EXL3-INT8 推論基盤の設計・実装は上流作者（[kusuriya-labs](https://github.com/kusuriya-labs) — **CopenDeCamp**, **jyohukuchan**）によるものです。一般的な機能説明・対応モデル一覧・詳細ドキュメントは [上流 README](https://github.com/kusuriya-labs/shelf#readme) を参照してください。

## 本文中の指標の定義

- `pf4k`: 4K トークン級（実測 6,009 tok）プロンプトのプリフィル速度
- `dec3`: 短文 3 種（英語・日本語・コード）のデコード平均速度
- `64K Prefill / Decode`: 64K 文脈（実測 60,384 tok）でのプリフィル／デコード速度

## フォークでの主な変更点

1. **Expert Offload（TP=2, EXL3-INT8）**
   - **仕組み**: NemoChonk Nano（EXL3-INT8 3.25bpw）の重みは約 40 GiB あり、RX 9070 / 9070 XT（16 GB × 2 = 合計 32 GB VRAM）には収まりません。そこで使用頻度の高い hot エキスパートを VRAM へ常駐（C4 自動予算配分、既定 `SHELF_MISTRAL5_HOT_HEADROOM_MIB=448`）させ、残りの cold エキスパートをホスト RAM に置いて必要時のみ参照します。
   - **なぜ効くか**: 事前に計測した頻度プロファイル（`SHELF_MISTRAL5_MOE_PROFILE`）と層ごとの不均等割当てにより、発火が偏る層へ重点的に VRAM を配分してホスト RAM からの転送量そのものを大きく減らせます。
   - **効果の目安**: プロファイル適用時の decode VRAM ヒット率は約 **89.3%**（未指定の均一配置では約 63.6%）へ向上し、未指定比で `dec3` が約 96 → 約 130 tok/s へ改善します。

2. **AVX-512 CPU 分担 MoE（cold エキスパート CPU 計算 + hot MK 整合）**
   - **仕組み**: cold エキスパートを PCIe 経由で GPU へ運ぶ代わりに、ホスト RAM 上の重みを CPU 側（AVX-512 dequant + GEMV、3-TU 実行時 ISA ディスパッチ、TP=2 向け Disjoint L3/CCD `4T + 4T` ピン留め）で直接計算し、同一層内で GPU 側の hot エキスパート計算（MK オフロードカーネル経路整合済み）と並行実行します。
   - **なぜ効くか**: PCIe 転送の待ち時間ボトルネックを回避し、DDR5 メモリ帯域と GPU 計算を重ね合わせることで 1 ステップあたりの MoE 処理時間を短縮できます。なお本アプローチは Pyroclast の発想に触発されつつ、コードを一切流用せず Shelf 向けに再実装しています。
   - **効果の目安**: 明示 `gpu` 経路比で `dec3` **+13.94%**（114.41 → 130.36 tok/s）、`64K Decode` **+15.97%**（103.56 → 120.10 tok/s）。

3. **N1 融合 `gdp_linear` 既定 ON**
   - **仕組み**: MoE オフロード有効時に `gdp_linear` の融合カーネルが無効化され、1 ラウンドあたり 448 回もの個別カーネル起動が発生していた問題を修正し、`split_k=1` の融合カーネルで 64 回へ集約して既定 ON 化しました（`SHELF_MISTRAL5_GDP_LINEAR_FUSED=0` で無効化可）。
   - **なぜ効くか**: デコード時の細粒度なカーネル起動オーバーヘッドと同期待ちを大幅に削れるためです。
   - **効果の目安**: `dec3` で約 **+10%**（実測 **+9.95%**）の改善。

4. **条件付き既定 ON（`SHELF_MISTRAL5_DECODE_SPLIT=auto`）と競合ガード**
   - **仕組み**: 起動時に AVX-512 全 6 機能（`F/BW/DQ/VL/VNNI/VBMI`）を CPUID 検出し、かつ MoE ワーカー CPU の起動時負荷が `max_busy < 40%` の場合のみ CPU 分担を自動 ON にします。`SHELF_MISTRAL5_DECODE_SPLIT=gpu` で明示的に OFF（完全 GPU 経路）へ固定できます。
   - **なぜ効くか**: AVX2 環境で CPU 分担を強制するとかえって遅くなる（実測 `dec3 -18.2%` / `64K -20.1%`）ほか、ワーカーコアに他負荷が重なると大きく失速するため、安全に速くなる条件でのみ自動有効化する設計にしています。
   - **効果の目安**: 非 AVX-512 環境・`SHELF_CPU_MOE_ISA=avx2`・高負荷競合時は自動で `gpu` 経路へフォールバックし、退行を防ぎます。

5. **Online N-gram Draft**
   - **仕組み**: 別途ドラフトモデルを持たず、生成済みコンテキストそのものから直近パターンに一致する候補列を引いて投機的デコードに使います（C2 ゲート付き可変長 `k <= 8`、既定 ON：`SHELF_MISTRAL5_NGRAM=1`）。
   - **なぜ効くか**: VRAM が逼迫する 16 GB × 2 オフロード環境でも追加 VRAM ゼロで 1 ラウンドあたりの受理トークン長を稼げるためです。
   - **効果の目安**: 追加 VRAM なしで 1 ラウンド平均受理長 約 **2.24〜2.34 tok/round** を維持します。

6. **C5-light トグル（既定 OFF）**
   - **仕組み**: ホスト RAM 上の cold エキスパート領域に対し、`MADV_NOHUGEPAGE` と Transparent Hugepage（THP）を切り替える実験用トグル（`SHELF_MISTRAL5_COLD_HUGEPAGE`）です。
   - **なぜ効くか / 現状**: TLB ミス削減を狙った検証項目ですが、実測での効果が小さく安定利得が確認できなかったため、**既定 OFF（`0` = `MADV_NOHUGEPAGE`）のまま**オプトイン検証用として残しています。
## 動作環境と前提

- **GPU**: AMD Radeon RX 9070 / RX 9070 XT × 2（16 GB × 2, `gfx1201`, TP=2）
- **CPU**: **AVX-512（`F/BW/DQ/VL/VNNI/VBMI`）対応 CPU 推奨**（物理 12 コア以上・MoE ワーカーコア専有推奨。非対応 CPU では自動で GPU 経路へフォールバック）
- **ランタイム**: **ROCm 10.1.0** で検証
- **対象重み**: **NemoChonk Nano（`NemoChonk-Nano-95B-A7B-Preview`）EXL3-INT8**（Mistral 5 系統）
- **対象外モデル**: 本フォークの最適化は `mistral5` バックエンド専用です。**Qwen Flash Next（`Qwen3.8-Flash-Next`）や Qwen4 等の他モデルにはそのまま効きません。**

## ベンチマーク

- **測定条件**: RX 9070 XT (16 GB) + RX 9070 (16 GB) TP=2（PCIe Gen5 x8 × 2）、Ryzen 9 9950X3D（DDR5-5600）、ROCm 10.1.0、静穏／P2／PPT 140W／Swap 0、`SHELF_MISTRAL5_DECODE_SPLIT=auto`、`SHELF_MISTRAL5_MOE_PROFILE` 指定、3 回計測の中央値。

| 指標 | `auto`（CPU 分担 ON） | 明示 `gpu`（GPU のみ） | 差分 |
|---|---:|---:|---:|
| `pf4k` Prefill | **3715.31 tok/s** | 3714.60 tok/s | +0.02% |
| `dec3` Decode | **130.36 tok/s** | 114.41 tok/s | **+13.94%** |
| `64K` Prefill（60,384 tok） | **3417.76 tok/s** | 3417.34 tok/s | +0.01% |
| `64K` Decode | **120.10 tok/s** | 103.56 tok/s | **+15.97%** |

- 8K〜128K の Needle テストは全コンテキスト **3/3（100% PASS）**（`128K Decode 130.33 tok/s`）。

## 使い方の差分

### ビルド入口
一般的なビルド要件・手順は [上流 README](https://github.com/kusuriya-labs/shelf#readme) および [docs/user/build.md](docs/user/build.md) を参照してください。最小入口の例：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHELF_ROCM_ROOT=/opt/rocm/core-10.1 -DSHELF_HIP_GRAPH=ON
ninja -C build shelf-compute
```

### 起動例と主要な追加環境変数（全 20 個）
追加した環境変数 20 個の完全な一覧は [docs/user/env_vars.md](docs/user/env_vars.md) を参照してください。代表的なものは以下の通りです。

| 環境変数 | 既定値 | 役割 |
|---|---|---|
| `SHELF_MISTRAL5_DECODE_SPLIT` | `auto` | `auto`（AVX-512 + 競合ガードで自動 CPU 分担） / `cpu` / `gpu`（明示 OFF） |
| `SHELF_MISTRAL5_MOE_PROFILE` | 未設定 | エキスパート頻度プロファイルのパス。**未指定時は均一（uniform）配置となり hit 率が下がって遅くなります**（例：`dec3` 約 130 → 約 96 tok/s） |
| `SHELF_MISTRAL5_HOT_HEADROOM_MIB` | `448` | hot エキスパート自動配分時の VRAM 余白（MiB） |
| `SHELF_MISTRAL5_GDP_LINEAR_FUSED` | `1` | N1 融合 `gdp_linear` デコード（`0` で無効化） |
| `SHELF_MISTRAL5_NGRAM` | `1` | Online N-gram ドラフト（`0` で無効化、`SHELF_MISTRAL5_NGRAM_MAX_K=8`） |
| `SHELF_CPU_MOE_ISA` | `auto` | CPU MoE 命令セット選択（`auto` / `avx512` / `avx2`） |
| `SHELF_CPU_MOE_CCD_PIN` | `1` | TP=2 での Disjoint CCD ピン留め |
| `SHELF_MISTRAL5_COLD_HUGEPAGE` | `0` | C5-light トグル（`0`=`MADV_NOHUGEPAGE`、`1`=THP 許可） |

```bash
SHELF_MISTRAL5_MOE_PROFILE=/path/to/moe_profile.txt \
./build/shelf-compute mistral5 \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw \
  --device 0,1 --tensor-parallel 2 --max-seq-len 131072 --prefix-cache 0
```

## 既知の制限

- **Quality-preserving（厳密な lossless ではない）**: `DECODE_SPLIT=cpu` は品質非劣化（quality-preserving）設計であり、対 GPU で厳密な bit-exact lossless ではありません。PPL 差分は対 GPU 全体 **`+0.3791%`**（日本語 **`+0.9226%`** / 英語 `+0.1857%` / コード `+0.0311%`）で、BF16 1-ULP 差により一部プロンプトで生成軌道が分岐する場合があります。完全な GPU 一致が必要な場合は `SHELF_MISTRAL5_DECODE_SPLIT=gpu` を使用してください。
- **対象モデル・環境範囲**: NemoChonk Nano（Mistral 5 系統, EXL3-INT8）＋ Dual 16 GB RDNA4 ＋ ROCm 10.1.0 に特化して検証しています。他モデル（Qwen Flash Next 等）や他 GPU 構成ではそのまま効果が出ない場合があります。
- **AI 支援開発の開示**: 本フォークの拡張コードおよび検証手順は AI 支援を用いて開発し、マルチモデル敵対的レビュー、事前固定ゲート、単体テスト（`test_cpu_moe --gpu` 0 mismatch、`test_mistral5_cpu` 1394/1394 PASS）、および対称 ABBA ベンチマークにより実機検証しています。

## ライセンス

- **Shelf 本体**: **MIT License**（[LICENSE](LICENSE) — `Copyright (c) 2026 kusuriya-labs` の著作権表記を維持）
- **同梱サードパーティ（`vendor/BetterBench`）**: **Apache-2.0 License**
