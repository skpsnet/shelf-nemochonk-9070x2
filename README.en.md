# Shelf — NemoChonk Nano Dual RX 9070 / 9070 XT Fork

[日本語](README.md) | **English**

This repository is a fork of [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf) (MIT License, based on commit `4d17155`) focused on running **NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview`, Mistral 5 architecture, EXL3-INT8 3.25bpw)** on **dual 16 GB AMD RDNA4 GPUs (Radeon RX 9070 / RX 9070 XT × 2, TP=2)** via host-RAM expert offload and AVX-512 CPU split MoE.

All core Shelf inference infrastructure and EXL3-INT8 design are credited to the upstream authors ([kusuriya-labs](https://github.com/kusuriya-labs) — **CopenDeCamp**, **jyohukuchan**). For general Shelf features, supported models, and full documentation, refer to the [upstream README](https://github.com/kusuriya-labs/shelf#readme).

## Fork Changes

1. **Expert Offload (TP=2, EXL3-INT8)**
   - Host-RAM offload for cold Mistral 5 MoE experts with C4 automatic hot-expert VRAM budgeting (default `SHELF_MISTRAL5_HOT_HEADROOM_MIB=448`).
   - Opt-in expert frequency profile loading (active only when `SHELF_MISTRAL5_MOE_PROFILE` is explicitly set).
2. **AVX-512 CPU Split MoE (Cold Expert CPU Compute + Hot MK Parity)**
   - 3-translation-unit runtime ISA dispatch (`moe_avx2` / `moe_avx512` / dispatcher) with 3.5bpw (`rate_x2=7`) support.
   - Disjoint L3/CCD pinning (`4T + 4T`) for TP=2 and hot-expert MK offload kernel parity under `DECODE_SPLIT=cpu`.
3. **N1 Fused `gdp_linear` Default ON**
   - Keeps fused `gdp_linear` decode (`split_k=1`) enabled under MoE offload (`SHELF_MISTRAL5_GDP_LINEAR_FUSED=0` to disable).
4. **Conditional Default-ON (`SHELF_MISTRAL5_DECODE_SPLIT=auto`) & Contention Guard**
   - Auto-enables CPU split decode only when full AVX-512 CPUID (`F/BW/DQ/VL/VNNI/VBMI`) is detected and startup MoE worker CPU load is `< 40%`.
   - Safely falls back to GPU on non-AVX-512 CPUs, `SHELF_CPU_MOE_ISA=avx2`, or worker CPU contention. Set `SHELF_MISTRAL5_DECODE_SPLIT=gpu` to force GPU-only execution.
5. **Online N-gram Draft**
   - C2-gated Online N-gram variable draft (`k <= 8`, default ON via `SHELF_MISTRAL5_NGRAM=1`).
6. **C5-light Toggle**
   - Cold-expert Transparent Hugepage control (`SHELF_MISTRAL5_COLD_HUGEPAGE`, default `0` = `MADV_NOHUGEPAGE`, opt-in `=1`).

## Requirements & Scope

- **GPUs**: Dual AMD Radeon RX 9070 / RX 9070 XT (16 GB × 2, `gfx1201`, TP=2)
- **CPU**: **AVX-512 (`F/BW/DQ/VL/VNNI/VBMI`) CPU recommended** (`>= 12` physical cores with dedicated worker cores recommended; non-AVX-512 CPUs automatically fall back to GPU)
- **Runtime**: Validated on **ROCm 10.1.0**
- **Target Weights**: **NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview`) EXL3-INT8** (Mistral 5 architecture)
- **Out-of-Scope Models**: These optimizations target the `mistral5` backend only and **do not directly apply to other models such as Qwen Flash Next (`Qwen3.8-Flash-Next`) or Qwen4**.

## Benchmarks (Queue 148 Final)

- **Setup**: RX 9070 XT (16 GB) + RX 9070 (16 GB) TP=2 (PCIe Gen5 x8 × 2), Ryzen 9 9950X3D (DDR5-5600), ROCm 10.1.0, Quiet / P2 / PPT 140W / Swap 0, `SHELF_MISTRAL5_DECODE_SPLIT=auto` with `SHELF_MISTRAL5_MOE_PROFILE` set, 3-run median.
- **Metric Definitions**:
  - `pf4k`: Prefill throughput on an ~6K-token (6,009-token) Japanese prompt.
  - `dec3`: Mean decode throughput across 3 short prompts (English I/O, Japanese Raft, Python LRU).

| Metric | `auto` (CPU Split ON) | Explicit `gpu` (GPU-only) | Delta |
|---|---:|---:|---:|
| `pf4k` Prefill | **3715.31 tok/s** | 3714.60 tok/s | +0.02% |
| `dec3` Decode | **130.36 tok/s** | 114.41 tok/s | **+13.94%** |
| `64K` Prefill (60,384 tok) | **3417.76 tok/s** | 3417.34 tok/s | +0.01% |
| `64K` Decode | **120.10 tok/s** | 103.56 tok/s | **+15.97%** |

- Needle-in-a-Haystack across 8K–128K contexts: **3/3 (100% PASS)** at every length (`128K Decode 130.33 tok/s`).

## Usage Differences

### Build Entry Point
For full build prerequisites and instructions, see the [upstream README](https://github.com/kusuriya-labs/shelf#readme) and [docs/user/build.md](docs/user/build.md). Minimal build entry point:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHELF_ROCM_ROOT=/opt/rocm/core-10.1 -DSHELF_HIP_GRAPH=ON
ninja -C build shelf-compute
```

### Launch Example & Key Added Env Vars (20 Total)
See [docs/user/env_vars.md](docs/user/env_vars.md) for all 20 added environment variables. Key options:

| Env Var | Default | Description |
|---|---|---|
| `SHELF_MISTRAL5_DECODE_SPLIT` | `auto` | `auto` (AVX-512 + contention guard) / `cpu` / `gpu` (explicit OFF) |
| `SHELF_MISTRAL5_MOE_PROFILE` | unset | Path to an expert frequency profile. **When unset, Shelf falls back to uniform placement with lower hit rate and slower decode** (e.g. `dec3` ~130 → ~96 tok/s) |
| `SHELF_MISTRAL5_HOT_HEADROOM_MIB` | `448` | VRAM headroom (MiB) for automatic hot-expert budgeting |
| `SHELF_MISTRAL5_GDP_LINEAR_FUSED` | `1` | N1 fused `gdp_linear` decode (`0` to disable) |
| `SHELF_MISTRAL5_NGRAM` | `1` | Online N-gram draft (`0` to disable; `SHELF_MISTRAL5_NGRAM_MAX_K=8`) |
| `SHELF_CPU_MOE_ISA` | `auto` | CPU MoE ISA selection (`auto` / `avx512` / `avx2`) |
| `SHELF_CPU_MOE_CCD_PIN` | `1` | Disjoint CCD thread pinning for TP=2 |
| `SHELF_MISTRAL5_COLD_HUGEPAGE` | `0` | C5-light toggle (`0`=`MADV_NOHUGEPAGE`, `1`=allow THP) |

```bash
SHELF_MISTRAL5_MOE_PROFILE=/path/to/moe_profile.txt \
./build/shelf-compute mistral5 \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw \
  --device 0,1 --tensor-parallel 2 --max-seq-len 131072 --prefix-cache 0
```

## Known Limitations

- **Quality-preserving, not bit-exact lossless**: `DECODE_SPLIT=cpu` is designed to be quality-preserving rather than strictly bit-exact lossless vs GPU. Overall PPL delta vs GPU is **`+0.3791%`** (Japanese **`+0.9226%`**, English `+0.1857%`, Code `+0.0311%`); BF16 1-ULP differences can shift generation trajectories on some prompts. Use `SHELF_MISTRAL5_DECODE_SPLIT=gpu` when exact GPU parity is required.
- **Model & Hardware Scope**: Validated specifically for NemoChonk Nano (Mistral 5, EXL3-INT8) on dual 16 GB RDNA4 GPUs with ROCm 10.1.0. Other model families (such as Qwen Flash Next) and other hardware configurations are out of scope.
- **AI-Assisted Development Disclosure**: The fork extensions and verification harness were developed with AI assistance and validated through multi-model adversarial reviews, pre-registered quality/performance gates, unit tests (`test_cpu_moe --gpu` 0 mismatch, `test_mistral5_cpu` 1394/1394 PASS), and symmetric ABBA benchmarks.

## License

- **Shelf**: **MIT License** ([LICENSE](LICENSE) — preserving upstream `Copyright (c) 2026 kusuriya-labs`)
- **Bundled third-party (`vendor/BetterBench`)**: **Apache-2.0 License**
