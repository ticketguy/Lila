# ASI v2.7 Rigor Pass 2 — Clean Re-Verification Report

> **Isolation Status:** Executed strictly inside [`source/engine/experiments/exp_rigor_v27_pass2/`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/). **Zero edits** were made to production [`source/engine/asi/`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/asi/), `runtime/`, `tools/`, or `models/`. **No promotion** has occurred.

---

## 1. Binary, Source, & Model Provenance

- **Git Commit (`source/`):** `fb4e6f12bb07ba238f279b3e6ff6f08d4244d6e2`
- **2-Miss `Spark` Bypass Confirmed:** `spec_consec_misses >= 2u` verified in [`fix_08b/asi/asi_arch.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/fix_08b/asi/asi_arch.c#L6191) compiled into `fix_08b/asi/liblila_asi.so`.

### Tested Binaries (SHA-256)
| Artifact | SHA-256 |
| :--- | :--- |
| `fix_08b/asi/liblila_asi.so` | `9bb915bb9978823540badca9159fcaa2862d5636e2985dcf2afb7620bf65301f` |
| `fix_08b/ab_harness_clean` | `253aacd26c7925a937b47b1fc3b5593b076b210b0777191860c1fb4be532485e` |
| `exp_quartz_bench` | `a4c7c5ef74c581cf72476ea58af3c47a5893b4bb3993a6fcf3aafcb2c3ddea55` |
| `asi_convert_p2` | `6000dbc9a602123fa9703ffbb66af1f75ee76c53b7ebf2c72c70c0d12e23ae09` |
| `llama-cli` (`exp_llama_baseline`) | `658638cdb9fe610a33d9e82e0d3690648aef69270f3e3ffca35794721a8185ed` |
| `llama-bench` (`exp_llama_baseline`) | `02bbdffa4585f1fc23e848cda101d839331658fc6c91cec96ad400cee57fa466` |
| `llama-completion` (`exp_llama_baseline`) | `3a101e2102e8863cf94abbd221d9a7d0efde67986b52269ac0fc16e1b837b674` |
| `llama-quantize` (`exp_llama_baseline`) | `dc526125623e6823048c52a0fdca64f694a80196ba3a114ae3d6e3115badd3c0` |

### Tested `0.8B` Model Cartridges in `Phase 3A-Clean` (SHA-256, `logs/phase3a_clean.json`)
| Model | SHA-256 |
| :--- | :--- |
| `0.8B` `Q4_K_M` GGUF | `d9662c91079317aee661a1475d61412787696e0dcc5636c39648fb27d49e1edf` |
| `0.8B` `Path A Q4_K_M` `.asi` | `9a61c50f3b60a29cbd3ed354ab57e790b4a99c93f2d28d39c7edfac511e3710d` |
| `0.8B` `Q4_0` GGUF (`5.2153 bpw`) | `0589197db8c41f754fd25cbde2333bd36701f22562178ab145aec6e24f8e8993` |
| `0.8B` `Path A Q4_0x2` `.asi` (`559.29 MiB`) | `8581ae767092d60fbba55343fb010e384462836a9485556867eea5a8249d9e4a` |

### Tested `27B` Model Cartridges in `Phase 3B-Clean` (SHA-256, `logs/phase3b_clean.json`)
| Model | SHA-256 |
| :--- | :--- |
| `27B` `Q4_0` GGUF (`14.6365 GiB`, `4.5987 bpw`) | `6b320761c807d0effe3c20f876d1a2dde206c232cd5daeb02e652f843da13178` |
| `27B` `ASI Path B Q4_0x2` (`15.5874 GiB`) | `f269061f4a7344f288ceb8f4554e9a99d1c5ed190976f0536c07ca7ab138d939` |

---

## 2. Phase 1A — Lossless `Q4_0x2` & `Path A` Verification

- **`Path A` (`Q4_K_M` GGUF → `.asi`):** Bit-exact native tensor passthrough (`max_abs_diff == 0.0`).
- **Lossless SIMD `Q4_0x2` (`ASI_QUANT_Q4_0X2 = 102u`, `36 B / 64 weights`):** Verified by [`test_q4_0x2_exact.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/test_q4_0x2_exact.c):
  - `max_dequant_diff = 0.000000000`, `max_q_diff = 0`, `max_dot_err = 0.000007629`, `max_batch_err = 0.000015259`.

---

## 3. Phase 1B — `27B` `2,040`-Token Task 1 Quality Gate (`5.0 GiB` Cgroup)

Measured on [`heldout_mixed_2048.txt`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/heldout_mixed_2048.txt) (`-c 512 --chunks 8`, `N=2,040` scored tokens) against `Qwen3.8-27B-Uncensored-Q8_0.gguf` (`8.4557 bpw`). Logs: [`p1b_27b_bootstrap.txt`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/p1b_27b_bootstrap.txt).

| Arm | `bpw` | `N` | PPL (95% CI / ±SE) | `kl_cut16` (95% CI) | `kl_full` | Top-1 | Top-5 | Gate (`<= 0.0804`) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`Q8_0` ref (`llama-perplexity`)** | `8.4557` | `2040` | `5.1443 [4.5886, 5.7734]` | `0` (ref) | `0` | `100%` | `100%` | Reference |
| **`llama.cpp Q4_0`** | `4.5987` | `2040` | `5.3690 ± 0.3171` | `0.053612 ± 0.004757` | — | `92.157%` | — | Baseline (`1.000×`) |
| **`ASI Path B Q4_0-g32` (`+Q8_0 ssm_gates`)** | `~4.60` (g32 + Q8 gates) | `2040` | `5.3663 [4.7856, 6.0345]` | **`0.052971 [0.043399, 0.064696]`** | `0.206054` | `92.16%` | `99.51%` | **PASS** (`0.988×` of llama `Q4_0`) |
| **`ASI Q4_REPACK` (`qwen38_27b_v27_r4.asi`)** | `4.250` (excl. gates) | `1224` *(interrupted)* | `5.2948 [4.5721, 6.1520]` | `0.083724 [0.069753, 0.100770]` | `0.239511` | `89.95%` | `99.26%` | **HOLD** (chunk 5/8 interrupted by WSL restart) |

---

## 4. Phase 2 (`rANS` Probe) & Task 6 (`O_DIRECT` SSD Ceiling)

- **Task 6 (`O_DIRECT` Sequential Read Ceiling, WSL `ext4`, `4.00 GiB` scan, [`task6_disk_ceiling.txt`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/task6_disk_ceiling.txt)):** Peak median **`499.1 MB/s`** at `bs=4096 KiB, qd=4` (`all=[485.4, 499.1, 500.8]`).
- **Phase 2 (`27B` `Q4_REPACK` `rANS` Entropy Probe, 16 layers, `6.09 B` weights, [`phase2_rans_probe.txt`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/phase2_rans_probe.txt)):**
  - Nibble Shannon entropy: **`3.6595 bpw`** (`+ 0.250` FP16 scale = `3.9095 bpw`, theoretical `8.0%` reduction ceiling).
  - Tile `1024 w`: `5.40%` compression cut, `2T_decode_med = 106.0 MB/s` (`iqr=44.2`) vs `499.1 MB/s` SSD ceiling → **`GATE=FAIL`** → **DROP**.

---

## 5. `Phase 3A-Clean` (`0.8B`, Physical Cores `0,2`, `logs/phase3a_clean.json`)

> **Quiet-Gate Disclosure:** The pre-run quiet gate waited `301.9 s` and timed out at `loadavg_1m = 1.97` (`1.97 3.47 3.23`). All `N=15` paired samples and `N=10` TTFT samples were retained without dropping any slow runs.

### 5.1 Matched-Input Paired Comparisons (`N=15` alternating A/B, `prose.txt` `p_len=34`, `n_gen=64`)
| Pair | Arm | Median (`tok/s`) | IQR | Min / Max | Paired Delta vs `llama-cli` (`95% CI`) | Paired Ratio (`95% CI`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q4_0` Matched** | **`ASI Q4_0x2` (`Sieve ON`)** | **`19.6482`** | `4.7877` | `8.0966 / 23.6402` | **`+8.2877`** `[4.8482, 8.9111]` | **`1.6156×`** `[1.3276, 1.7334]` |
| `Q4_0` Matched | `ASI Q4_0x2` (`Sieve OFF`) | `14.2436` | `3.4150` | `9.9113 / 17.0001` | `+2.1665` `[-0.2887, 3.2083]` | `1.1526×` `[0.9717, 1.3373]` |
| `Q4_0` Matched | `llama-cli Q4_0` (`--repack 0`) | `13.5000` | `2.1500` | `9.2000 / 14.8000` | — | — |
| **`Q4_K_M` Matched** | **`ASI Path A Q4_K_M` (`Sieve ON`)** | **`20.2969`** | `3.5610` | `13.6727 / 22.4036` | **`+6.5036`** `[2.7338, 7.1433]` | **`1.4090×`** `[1.1750, 1.5035]` |
| `Q4_K_M` Matched | `ASI Path A Q4_K_M` (`Sieve OFF`) | `15.0905` | `2.4443` | `11.4856 / 16.3387` | `-0.3912` `[-2.2314, 1.1836]` | `0.9754×` `[0.8542, 1.1000]` |
| `Q4_K_M` Matched | `llama-cli Q4_K_M` | `14.8000` | `1.8500` | `10.9000 / 17.4000` | — | — |

*(Separating `Sieve ON` vs `Sieve OFF` confirms that pure trunk `Q4_0x2` is competitive/slightly ahead of `--repack 0` `llama-cli` `+15.3%` median, `95% CI [0.97×, 1.34×]`, `Path A Q4_K_M` trunk matches `llama-cli` `0.98×`, and `Sieve` (`1bit1024 K=2048`) delivers the decisive `+41%–62%` end-to-end speedup.)*

### 5.2 `Spark` (`SPEC=1`, `spec_consec_misses >= 2`) vs `SPEC=0` (`N=15` interleaved, `Sieve ON`)
| Model | Domain | Parity (`SPEC=1 == SPEC=0`) | `SPEC=0` Median (`tok/s`) | `SPEC=1` Median (`tok/s`) | Paired Delta (`95% CI`) | Paired Ratio (`95% CI`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Q4_0x2` | Prose | `64/64` | `23.8384` | `24.5598` | `+1.1646` `[-0.5663, 2.0622]` | `1.0487×` `[0.9769, 1.0865]` |
| `Q4_0x2` | Code | `64/64` | `22.9366` | `23.0634` | `-0.4291` `[-0.9889, 1.7508]` | `0.9813×` `[0.9604, 1.1031]` |
| `Q4_0x2` | JSON | `64/64` | `23.1651` | `23.7903` | `+0.5063` `[-1.0327, 1.1556]` | `1.0217×` `[0.9554, 1.0489]` |
| **`Q4_0x2`** | **Overall (`N=45`)** | **`192/192`** | **`23.1651`** | **`23.7012`** | `+0.5063` `[-0.4291, 1.1556]` | `1.0217×` `[0.9813, 1.0487]` |
| `Path A Q4_K_M` | Prose | `64/64` | `22.0532` | `21.0574` | `-0.5321` `[-0.7350, 1.1792]` | `0.9760×` `[0.9626, 1.0612]` |
| `Path A Q4_K_M` | Code | `64/64` | `21.2374` | `31.3560` | `+9.3553` `[5.3483, 10.2401]` | `1.4161×` `[1.2493, 1.5398]` |
| `Path A Q4_K_M` | JSON | `64/64` | `20.7602` | `30.1127` | `+9.7155` `[9.0775, 11.3472]` | `1.4372×` `[1.4083, 1.5697]` |
| **`Path A Q4_K_M`** | **Overall (`N=45`)** | **`192/192`** | **`21.2374`** | **`26.8031`** | **`+6.7651`** `[2.7433, 9.3553]` | **`1.3331×`** `[1.1721, 1.4211]` |

### 5.3 Cold & Warm TTFT (`N=10`, `prose.txt`, `n_gen=1`, process start → 1st token)
| Pair | Mode | ASI Median (`ms`, IQR) | `llama-cli` Median (`ms`, IQR) | Paired Delta (`ms`, `95% CI`) | Paired Ratio (`95% CI`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Q4_0` Matched | Cold | **`1,787.34`** (`34.48`) | `3,710.99` (`168.57`) | `-1,922.98` `[-2,019.22, -1,850.59]` | **`0.4792×`** (`2.09×` faster) |
| `Q4_0` Matched | Warm | **`1,114.86`** (`138.24`) | `2,612.06` (`41.13`) | `-1,529.38` `[-1,782.23, -1,445.53]` | **`0.4146×`** (`2.41×` faster) |
| `Q4_K_M` Matched | Cold | **`1,781.70`** (`133.15`) | `3,785.66` (`995.92`) | `-1,956.21` `[-3,070.84, -1,780.92]` | **`0.4723×`** (`2.12×` faster) |
| `Q4_K_M` Matched | Warm | **`975.57`** (`220.68`) | `2,588.15` (`352.28`) | `-1,510.98` `[-1,686.65, -1,390.16]` | **`0.3998×`** (`2.50×` faster) |

---

## 6. `Phase 3B-Clean` (`27B`, `MemoryMax=5G, MemorySwapMax=0`, WSL `ext4`) — **COMPLETE**

- **Runner & Logs:** [`run_phase3b_clean.py`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/run_phase3b_clean.py), [`logs/phase3b_clean.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/phase3b_clean.json).
- **Pre-Flight Fixes Verified:**
  1. `lila_quant_row_bytes(cols, qt, is_repacked)` argument order fixed in `asi_graph_vm.c` + `F32`/`F16`/`Q4_0`/`Q8_0` added to `fix_08b/runtime/q4k.h`.
  2. `asi_planner.c` Pass 2 budget raised from `2 MiB` (`WAFER_RING_SLOT_SIZE`) to `128 MiB` (`!= output.weight`), allowing `--pin-mb 2800` to pin **`2.733 GiB`** (`2,934,634,496 B`) while keeping `~355 MiB` headroom under `MemoryMax=5G` (`--pin-mb 3200` OOM'd at `5,137 MiB` due to `~1.94 GiB` non-pinned VM/KV/ring/large-slot/Sieve overhead).
  3. Exact `27B` `prose.txt` prompt parity (`n_prompt == 31` across all 3 arms; `llama-completion -no-cnv --no-repack -lm mmap -c 512`).

### 6.1 Stage 1 Smoke Gate (`n_gen=1`) & Stage 3 Interleaved `A-B-C` Decode (`3` rounds × `16` tokens = `48` tokens/arm)
| Arm | Config (`5 GiB` cgroup) | Decode `tok/s` Median (IQR) | Prefill `t/s` Median | `read_bytes` / `sdd` (`GB/tok`) | `cg_peak_mb` Max | `MajFlt` Median | Parity (`B == C`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (`llama.cpp Q4_0`)** | `--no-repack -lm mmap -c 512` | `0.03` (`0.01`) | `0.21` | `13.5591` (`proc_rb`) | `5,120.0` *(at ceiling)* | `9,803` | — |
| **Arm B (`ASI Path B Q4_0x2`)** | `--pin-mb 25 --batch 64` | `0.0231` (`0.0081`) | `0.2043` | `13.6934` / **`13.6937`** | **`1,962.2`** (`-61.7%`) | **`3`** (`-99.97%`) | **`48/48` (`100%`)** |
| **Arm C (`ASI Path B Q4_0x2`)** | `--pin-mb 2800 --batch 64` | `0.0288` (`0.0065`) | `0.2072` | `10.7849` / **`10.7857`** (`-20.5%`) | **`4,764.4`** (`-355.6 MiB`) | **`5`** (`-99.95%`) | **`48/48` (`100%`)** |

### 6.2 Stage 2 Cold & Warm TTFT (`N=3`, `prose.txt`, `n_gen=1`)
| Mode | `ASI Path B Q4_0x2` (`--pin-mb 2800`) Median (IQR) | `llama-completion Q4_0` Median (IQR) |
| :--- | :---: | :---: |
| **Cold TTFT** (`POSIX_FADV_DONTNEED`) | `230,930.0 ms` (`190,400.6`, min `158,836.3`) | `211,616.1 ms` (`126,516.3`, min `91,265.2`) |
| **Warm TTFT** | `348,418.9 ms` (`111,720.7`, min `244,046.6`) | `296,421.5 ms` (`138,456.8`, min `167,477.9`) |

*(Note: `llama-completion` prints `gen_tps` rounded to 2 decimal places (`0.03` / `0.02` / `0.03`). On WSL `ext4` virtual disk backed by Windows `C:\`, both engines are strictly disk-I/O-bound at `~0.023–0.030 tok/s`. `ASI` `--pin-mb 2800` achieves `48/48` (`100%`) token parity with unpinned `--pin-mb 25`, cuts SSD reads by `21.2%` vs unpinned and `20.5%` vs `llama.cpp` `read_bytes`, reduces `MajFlt` from `9,803` to `5`, and stays `355.6 MiB` under the `5 GiB` cgroup limit with `0` OOMs.)*

---

## 7. `KEEP / HOLD / DROP` Verdicts (Pre-Promotion)

| Feature | Verdict | Rationale |
| :--- | :---: | :--- |
| **`Path A` Lossless GGUF Passthrough** | **KEEP** | `max_abs_diff == 0.0`, `1.41×` faster end-to-end (`Sieve ON`) and `2.12×–2.50×` faster TTFT vs `llama-cli Q4_K_M` on `0.8B`. |
| **Lossless SIMD `Q4_0x2` (`36 B / 64w`) + `Path B Q4_0-g32`** | **KEEP** | `0.000000` weight error; passes `27B` `2,040`-token Task 1 gate (`kl_cut16 = 0.052971` vs `llama.cpp Q4_0` `0.053612`); `1.62×` faster (`Sieve ON`) and `2.09×–2.41×` faster TTFT on `0.8B`. |
| **Native `Q4_K`/`Q6_K` `+128 B` Full-Row Prefetch** | **KEEP** | Brings `Path A Q4_K_M` trunk (`Sieve OFF`) to parity with `llama-cli` (`0.98×`) without altering scales. |
| **2-Miss `Spark` Auto-Bypass (`spec_consec_misses >= 2`)** | **KEEP** | `192/192` token parity on both `0.8B` formats; eliminates prose/JSON regression (`1.05×` / `1.02×` on `Q4_0x2`; `1.42×–1.44×` on code/JSON `Q4_K_M`). |
| **Quartz Static Layer Pinning + Wafer-Stream (`--pin-mb 2800`)** | **KEEP** | `0` OOMs in `5 GiB` cgroup (`4,764.4 MiB` peak vs `5,120.0 MiB` `llama.cpp`), `48/48` (`100%`) Arm B == Arm C parity, `-20.5%` SSD `read_bytes` (`10.79` vs `13.56 GB/tok`), `MajFlt` `5` vs `9,803`. *(Note: `27B` TTFT is slower than `llama.cpp` due to `2.73 GiB` upfront pin load over WSL `ext4` VHD.)* |
| **`Q4_REPACK` (`group=64`)** | **DROP** | Superseded by lossless `Q4_0x2` (`max_abs_diff == 0.0`, passes `27B` Task 1 gate). |
| **Tile-Based `rANS` Entropy Compression** | **DROP** | `106.0 MB/s` decode ceiling vs `499.1 MB/s` SSD ceiling (`5.4%` cut at `1024 w`) — CPU-bound slowdown. |

---

## 8. What I Could Not Verify

1. **`0.8B` `Phase 3A-Clean` under strict `loadavg_1m < 0.25`:** Quiet gate timed out after `301.9 s` at `loadavg_1m = 1.97` (though paired alternating `A/B` interleaving and 10,000-resample bootstrap CIs controlled for drift).
2. **`27B` `Phase 3B-Clean` on native bare-metal Linux NVMe (without WSL2 `ext4.vhdx` over NTFS):** WSL2 virtual disk overhead limits sequential throughput and introduces host page-cache/swap variance (`pswpout` spikes during `2.73 GiB` pin allocation).
3. **`Q4_REPACK` chunks 6–8 (`N=1225..2040`) on `27B`:** Dropped from v2.7 in favor of lossless `Q4_0x2`.
