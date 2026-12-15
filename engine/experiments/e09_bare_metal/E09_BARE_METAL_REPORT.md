# Exp E09: Zero-OS Bare-Metal x86-64 UEFI + Multiboot2 + Physical Arena Benchmark

**Status:** `[ISOLATED PROTOTYPE]`  
**Directory:** `source/engine/experiments/e09_bare_metal/`  
**Target CPU:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (Broadwell, 4 CPUs, AVX2/FMA/F16C/RDTSCP)  
**Compilers:** Zig `0.17.1` (`python -m ziglang cc`) and `gcc`

---

## 1. Embedded `.asi` v2 Cartridge (`asi_embed_cart.h`)

Generated from scratch by `gen_cart.py` (`2,493` bytes) into `asi_embed_cart.h` (`8,253` bytes):
- **Format:** `.asi` v2 (`ASI_MCU_V2_MAGIC = 0x41534921`, version `2`, 1 section: `ASI_MCU_SEC_WEIGHTS = 0x02`)
- **Total Cartridge Size:** `1,280` bytes (`.rodata` embedded)
- **Model:** 2-layer F32 MLP (`8 -> 16 (ReLU) -> 4 (Softmax)`), 4 tensors (`fc0.weight`, `fc0.bias`, `fc1.weight`, `fc1.bias`)
- **Weights Section CRC-64 (ECMA-182):** `0x58daa8ac123895deULL`

---

## 2. Bare-Metal UEFI Application (`BOOTX64.EFI`)

- **Source:** `asi_uefi_boot.c` (`6,733` bytes) linked directly with `../../asi/asi_mcu.c`
- **Build Command:**
  ```bash
  /home/ticket/workspaces/lila/environment/.venv/bin/python -m ziglang cc \
    -target x86_64-uefi -std=c11 -ffreestanding -nostdlib -fno-builtin \
    -O2 -Wall -Wextra asi_uefi_boot.c ../../asi/asi_mcu.c -o BOOTX64.EFI
  ```
- **Verified File Size:** `18,944` bytes (`BOOTX64.EFI`)
- **`file BOOTX64.EFI`:**
  `PE32+ executable (EFI application) x86-64, for MS Windows, 3 sections`
- **`objdump -p BOOTX64.EFI`:**
  - `Subsystem`: `0000000a (EFI application)`
  - `AddressOfEntryPoint`: `0x0000000000002080`
  - `SizeOfImage`: `0x00008000`
  - `Import Directory`: `00000000 00000000` (zero DLL imports)
- **`nm` Forbidden Symbol Check:** `0` forbidden OS/glibc/heap symbols (`malloc`, `calloc`, `realloc`, `free`, `mmap`, `fopen`, `printf`, `pthread_create`).

---

## 3. Bare-Metal Multiboot2 ELF64 Kernel (`asi_bare_metal.elf`)

- **Sources:** `asi_multiboot2.c` (`5,635` bytes) + `linker.ld` (`436` bytes) linked directly with `../../asi/asi_mcu.c`
- **Build Command:**
  ```bash
  /home/ticket/workspaces/lila/environment/.venv/bin/python -m ziglang cc \
    -target x86_64-freestanding-none -std=c11 -ffreestanding -nostdlib -fno-builtin \
    -O2 -Wall -Wextra -Wl,-T,linker.ld asi_multiboot2.c ../../asi/asi_mcu.c -o asi_bare_metal.elf
  ```
- **Verified File Size:** `78,944` bytes (`asi_bare_metal.elf`)
- **`file asi_bare_metal.elf`:**
  `ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, with debug_info, not stripped`
- **`readelf -h asi_bare_metal.elf`:**
  - `Class`: `ELF64`
  - `Type`: `EXEC (Executable file)`
  - `Machine`: `Advanced Micro Devices X86-64`
  - `Entry point address`: `0x100a70`
- **`nm -n asi_bare_metal.elf` Forbidden Symbol Check:** `0` forbidden OS/glibc/heap symbols.
- **Output Path:** COM1 serial (`0x3F8`, 115200 8N1), validating CRC-64, running `asi_mcu_eval_mlp_cart` on a `4,096`-byte static arena, and timing with `RDTSC`.

---

## 4. Physical Static Arena vs. Linux `mmap` + `MADV_HUGEPAGE` (`exp9_phys_vs_mmap.c`)

- **Source:** `exp9_phys_vs_mmap.c` (`11,296` bytes)
- **Workload:** 2-layer F32 MLP (`1024 -> 1024 -> 64`) in a `4 KiB`-aligned `.asi` v2 cartridge (`4,468,736` bytes / `4.26 MiB`), `BENCH_ITERS = 200` (and `n = 16` for cold file-backed `mmap`), plus `1,000` iterations of flat `64 KiB` `Anchor` state snapshot/restore (`Exp9AnchorSlot`, zero `malloc`).
- **Consistency Check:** All 3 compiler profiles produced identical output logits (`out[0]=0.018370`, `out[1]=0.011943`) and exited with code `0` (zero ASan/UBSan findings).

### Profile 1: `-O3 -march=native` (`exp9_native`, `34,992` bytes, TSC `2.3865 GHz`)
| Benchmark | p50 (cycles / ns) | p95 (cycles / ns) | p99 (cycles / ns) |
|---|---:|---:|---:|
| 1. Cold file `mmap` (`n=16`) | `3,422,160` / `1,433,988.1` | `4,211,766` / `1,764,856.8` | `4,211,766` / `1,764,856.8` |
| 2. Warm `mmap` + `MADV_HUGEPAGE` | `3,084,701` / `1,292,582.6` | `6,341,765` / `2,657,390.5` | `8,502,659` / `3,562,870.1` |
| 3. Phys Arena (`MAP_POPULATE+mlock`) | `3,010,662` / `1,261,558.0` | `5,444,254` / `2,281,306.3` | `8,069,148` / `3,381,216.0` |
| 4a. Anchor `64 KiB` Snapshot (`0-malloc`) | `7,805` / `3,270.5` | `10,381` / `4,350.0` | `18,613` / `7,799.4` |
| 4b. Anchor `64 KiB` Restore (`0-malloc`) | `7,880` / `3,302.0` | `10,239` / `4,290.4` | `15,901` / `6,663.0` |

### Profile 2: Portable Scalar `-O3 -march=x86-64` (`exp9_scalar`, `34,992` bytes, TSC `2.3864 GHz`)
| Benchmark | p50 (cycles / ns) | p95 (cycles / ns) | p99 (cycles / ns) |
|---|---:|---:|---:|
| 1. Cold file `mmap` (`n=16`) | `3,705,650` / `1,552,845.6` | `10,352,397` / `4,338,152.4` | `10,352,397` / `4,338,152.4` |
| 2. Warm `mmap` + `MADV_HUGEPAGE` | `3,138,040` / `1,314,989.7` | `7,918,477` / `3,318,222.8` | `10,169,295` / `4,261,423.8` |
| 3. Phys Arena (`MAP_POPULATE+mlock`) | `3,123,510` / `1,308,901.0` | `6,480,466` / `2,715,627.0` | `10,694,846` / `4,481,655.0` |
| 4a. Anchor `64 KiB` Snapshot (`0-malloc`) | `7,660` / `3,209.9` | `12,349` / `5,174.8` | `13,827` / `5,794.2` |
| 4b. Anchor `64 KiB` Restore (`0-malloc`) | `7,731` / `3,239.7` | `12,319` / `5,162.3` | `15,812` / `6,626.0` |

### Profile 3: `-O1 -g -fsanitize=address,undefined` (`exp9_asan`, `382,768` bytes, TSC `2.4302 GHz`)
| Benchmark | p50 (cycles / ns) | p95 (cycles / ns) | p99 (cycles / ns) |
|---|---:|---:|---:|
| 1. Cold file `mmap` (`n=16`) | `11,794,127` / `4,853,080.8` | `18,353,826` / `7,552,284.4` | `18,353,826` / `7,552,284.4` |
| 2. Warm `mmap` + `MADV_HUGEPAGE` | `15,448,284` / `6,356,703.7` | `23,583,769` / `9,704,316.2` | `28,125,227` / `11,573,048.2` |
| 3. Phys Arena (`MAP_POPULATE+mlock`) | `16,621,082` / `6,839,290.0` | `41,333,924` / `17,008,200.3` | `66,808,453` / `27,490,531.8` |
| 4a. Anchor `64 KiB` Snapshot (`0-malloc`) | `632,889` / `260,423.0` | `967,246` / `398,005.1` | `2,440,481` / `1,004,216.0` |
| 4b. Anchor `64 KiB` Restore (`0-malloc`) | `628,843` / `258,758.1` | `983,730` / `404,788.0` | `2,169,323` / `892,639.2` |

---

## 5. QEMU Boot Verification Status

- **Status:** `qemu-system-x86_64` (WSL), `C:\Program Files\qemu\qemu-system-x86_64.exe` (Windows), and `OVMF` firmware were **not installed** in this environment.
- **Reproducible QEMU Commands (once `qemu-system-x86_64` and `OVMF` are installed):**
  1. **UEFI (`BOOTX64.EFI`):**
     ```bash
     mkdir -p /tmp/asi_esp/EFI/BOOT
     cp source/engine/experiments/e09_bare_metal/BOOTX64.EFI /tmp/asi_esp/EFI/BOOT/BOOTX64.EFI
     qemu-system-x86_64 -machine q35 -cpu Broadwell -m 256M -nographic \
       -bios /usr/share/OVMF/OVMF_CODE.fd \
       -drive format=raw,file=fat:rw:/tmp/asi_esp
     ```
  2. **Multiboot2 ELF64 (`asi_bare_metal.elf` via GRUB2 ISO):**
     ```bash
     mkdir -p /tmp/asi_iso/boot/grub
     cp source/engine/experiments/e09_bare_metal/asi_bare_metal.elf /tmp/asi_iso/boot/asi_bare_metal.elf
     printf 'set timeout=0\nmenuentry "ASI Bare Metal" {\n  multiboot2 /boot/asi_bare_metal.elf\n  boot\n}\n' > /tmp/asi_iso/boot/grub/grub.cfg
     grub-mkrescue -o /tmp/asi_bare_metal.iso /tmp/asi_iso
     qemu-system-x86_64 -machine q35 -cpu Broadwell -m 256M -nographic \
       -serial stdio -cdrom /tmp/asi_bare_metal.iso
     ```
