# Shelf — NemoChonk Nano Dual RX 9070 / 9070 XT Fork

[日本語](README.md) | **English**

This repository is a fork of [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf) (MIT License, based on commit `4d17155`) focused on running **NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview`, Mistral 5 architecture, EXL3-INT8 3.25bpw)** on **dual 16 GB AMD RDNA4 GPUs (Radeon RX 9070 / RX 9070 XT × 2, TP=2)** via host-RAM expert offload and AVX-512 CPU split MoE.

All core Shelf inference infrastructure and EXL3-INT8 design are credited to the upstream authors ([kusuriya-labs](https://github.com/kusuriya-labs) — **CopenDeCamp**, **jyohukuchan**). For general Shelf features, supported models, and full documentation, refer to the [upstream README](https://github.com/kusuriya-labs/shelf#readme).

## Benchmark Metrics

- `pf4k`: Prefill throughput on a 4K-class prompt (6,009 tokens measured)
- `dec3`: Mean decode throughput across 3 short prompts (English / Japanese / Code)
- `64K Prefill / Decode`: Prefill and decode throughput at 64K context (60,384 tokens measured)

## Fork Changes

1. **Expert Offload (TP=2, EXL3-INT8)**
   - **How it works**: NemoChonk Nano (EXL3-INT8 3.25bpw) weights are ~40 GiB and do not fit in 32 GB total VRAM (RX 9070 / 9070 XT 16 GB × 2). Frequently routed ("hot") experts stay resident in VRAM via C4 automatic budgeting (`SHELF_MISTRAL5_HOT_HEADROOM_MIB=448`), while remaining ("cold") experts live in host RAM and are accessed on demand.
   - **Why it helps**: Combining an expert frequency profile (`SHELF_MISTRAL5_MOE_PROFILE`) with per-layer non-uniform allocation concentrates VRAM on skewed layers and cuts host-RAM traffic.
   - **Observed impact**: Raises decode VRAM hit rate from ~63.6% (uniform fallback) to ~**89.3%**, lifting `dec3` from ~96 to ~130 tok/s.

2. **AVX-512 CPU Split MoE (Cold Expert CPU Compute + Hot MK Parity)**
   - **How it works**: Instead of streaming cold experts over PCIe to the GPUs, the CPU computes cold experts directly in host RAM (AVX-512 dequant + GEMV, 3-TU runtime ISA dispatch, disjoint L3/CCD `4T + 4T` pinning for TP=2) in parallel with GPU hot-expert execution (with MK offload kernel parity) within the same layer.
   - **Why it helps**: Avoids the PCIe transfer bottleneck and overlaps DDR5 memory bandwidth with GPU compute. This design was inspired by Pyroclast's idea and reimplemented from scratch for Shelf without reusing any code.
   - **Observed impact**: **`+13.94%`** on `dec3` (114.41 → 130.36 tok/s) and **`+15.97%`** on `64K Decode` (103.56 → 120.10 tok/s) vs explicit `gpu`.

3. **N1 Fused `gdp_linear` Default ON**
   - **How it works**: Fixes a path where fused `gdp_linear` kernels were disabled under MoE offload (causing 448 separate kernel launches per round) and enables `split_k=1` fused decode by default, cutting launches to 64 per round (`SHELF_MISTRAL5_GDP_LINEAR_FUSED=0` to disable).
   - **Why it helps**: Eliminates fine-grained kernel launch and synchronization overhead on every decode step.
   - **Observed impact**: ~**+10%** (`+9.95%` measured) on `dec3`.

4. **Conditional Default-ON (`SHELF_MISTRAL5_DECODE_SPLIT=auto`) & Contention Guard**
   - **How it works**: Enables CPU split decode automatically only when full AVX-512 CPUID (`F/BW/DQ/VL/VNNI/VBMI`) is detected and startup MoE worker CPU load is `< 40%`. Set `SHELF_MISTRAL5_DECODE_SPLIT=gpu` to force GPU-only execution.
   - **Why it helps**: Forcing CPU split on AVX2-only CPUs actually regresses throughput (measured `dec3 -18.2%` / `64K -20.1%`), and competing CPU load on worker cores stalls decode; auto-gating prevents accidental slowdowns.
   - **Observed impact**: Safely falls back to `gpu` on non-AVX-512 hosts, `SHELF_CPU_MOE_ISA=avx2`, or heavy contention without regression.

5. **Online N-gram Draft**
   - **How it works**: Pulls candidate continuations directly from the already-generated context (C2-gated variable length `k <= 8`, default ON via `SHELF_MISTRAL5_NGRAM=1`) instead of loading a separate draft model.
   - **Why it helps**: Increases accepted tokens per round with zero extra VRAM on a tight 16 GB × 2 budget.
   - **Observed impact**: Sustains ~**2.24–2.34 accepted tokens/round** with zero additional VRAM.

6. **C5-light Toggle (Default OFF)**
   - **How it works**: Experimental toggle (`SHELF_MISTRAL5_COLD_HUGEPAGE`) to switch cold-expert host memory between `MADV_NOHUGEPAGE` and Transparent Hugepages (THP).
   - **Why / current status**: Intended to reduce TLB misses, but measured gains were too small and inconsistent to justify enabling; left **OFF by default (`0`)** as an opt-in diagnostic toggle.
## Requirements & Scope

- **GPUs**: Dual AMD Radeon RX 9070 / RX 9070 XT (16 GB × 2, `gfx1201`, TP=2)
- **CPU**: **AVX-512 (`F/BW/DQ/VL/VNNI/VBMI`) CPU recommended** (`>= 12` physical cores with dedicated worker cores recommended; non-AVX-512 CPUs automatically fall back to GPU)
- **Runtime**: Validated on **ROCm 10.1.0**
- **Target Weights**: **NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview`) EXL3-INT8** (Mistral 5 architecture)
- **Out-of-Scope Models**: These optimizations target the `mistral5` backend only and **do not directly apply to other models such as Qwen Flash Next (`Qwen3.8-Flash-Next`) or Qwen4**.

## Benchmarks

- **Setup**: RX 9070 XT (16 GB) + RX 9070 (16 GB) TP=2 (PCIe Gen5 x8 × 2), Ryzen 9 9950X3D (DDR5-5600), ROCm 10.1.0, Quiet / P2 / PPT 140W / Swap 0, `SHELF_MISTRAL5_DECODE_SPLIT=auto` with `SHELF_MISTRAL5_MOE_PROFILE` set, 3-run median.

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
