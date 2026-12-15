# ASI v2.7 Streaming & 3-Layer Execution Pipeline — Visual Guide

> **[EXPERIMENTAL — `v2.7` Stack in `source/engine/experiments/exp_v27_stack/`]**  
> This document visualizes the experimental 3-layer `ASIG0002` + `Quartz Runner` + `Wafer-Stream` + `Die-Bing` pipeline. It is kept separate from the promoted `v2.6.0` runtime until all 27B validation gates pass.

---

## 1. Offline Strip-Streaming Conversion (`GGUF` → `256 KiB` Wafer `.asi`)

Opens the source `.gguf` strictly read-only, streams tensors in bounded `<= 16 MiB` row strips (`<= 512` rows), requantizes in parallel (`>= Q4` floor), pads matrices onto `256 KiB` boundaries, and auto-emits the architecture-agnostic `ASIG0002` execution graph + `1-bit` `SIEVE_SKETCH`.

```mermaid
flowchart LR
    G["Original GGUF (Read-Only)<br/>26.90 GiB · Q8_0"] --> S["Strip Reader<br/>(<= 16 MiB RAM, <= 512 rows/chunk)"]
    S --> Q["OpenMP Requant<br/>Q8_0 (8.5 bpw) -> Q4_REPACK (4.25 bpw)<br/>Floor: >= Q4"]
    Q --> P["256 KiB Wafer Pad<br/>+ Streaming CRC-64"]
    S -. "Inspect blk.i.* tensors<br/>(zero brand hardcoding)" .-> B["ASIG0002 Graph Emitter<br/>(~18 Universal LLM Opcodes)"]
    S -. "Stream output.weight" .-> SV["1-Bit FWHT Sieve Builder<br/>(~152 MiB Sketch)"]

    P --> ASI["Self-Describing .asi Cartridge (~13.9 GiB)<br/>Header + Config + Tokenizer + ASIG0002 + Sieve + 256K Wafers"]
    B --> ASI
    SV --> ASI
```

---

## 2. The 3-Layer Universal Execution Stack

```mermaid
flowchart TD
    subgraph L1["Layer 1: Self-Describing .asi Cartridge (On SSD)"]
        M["Header · Config · Tokenizer"]
        GR["ASI_SEC_GRAPH (ASIG0002 Bytecode)"]
        SK["ASI_SEC_SIEVE_SKETCH (1-bit Head)"]
        WF["ASI_SEC_WEIGHTS (256 KiB Aligned Wafers)"]
    end

    subgraph L2["Layer 2: ASI Universal LLM VM (Pure C11)"]
        VM["Opcode Dispatcher (Zero Brand Code)<br/>EMBED · RMSNORM · MATVEC_FUSED · GQA · DELTANET<br/>TOPK_ROUTER · MOE_DISPATCH · LOOP · SIEVE_LM_HEAD"]
    end

    subgraph L3["Layer 3: Hardware-Aware Auto-Planner"]
        QR["Quartz Runner (Fixed RAM Shelf)<br/>Pins Sieve + Norms + Hot/Looped Layers + Embd LRU"]
        WS["Wafer-Stream (O_DIRECT Conveyor)<br/>Async I/O Thread · 16-Slot Recycled Ring (32 MiB)<br/>0.0% Linux Page-Cache Bloat"]
        DB["Die-Bing (Multi-Ray Compute)<br/>Reuses 1 Loaded Wafer Across B=2..4 Candidates / Anchor Branches"]
    end

    GR --> VM
    GR --> L3
    SK --> QR
    WF -- "Hot Layers (Startup Pin)" --> QR
    WF -- "Cold Layers (256 KiB O_DIRECT)" --> WS
    QR -- "~12 GB/s RAM Hit" --> DB
    WS -- "Ready Ring Slot" --> DB
    VM --> DB
    DB --> OUT["Next Token / Verified Branches"]
```

---

## 3. Live Overlapped Execution Timeline (`O_DIRECT` Prefetch + `Die-Bing` Compute)

```mermaid
sequenceDiagram
    participant VM as ASIG0002 Universal VM
    participant QR as Quartz Runner (Pinned RAM)
    participant WS as Wafer-Stream (O_DIRECT I/O Thread)
    participant CPU as CPU Cores (AVX2 + Die-Bing B=2..4)

    Note over QR,WS: Before Token 1: Quartz pins Sieve + Hot Layers (<= 2 GiB); OS Page Cache = 0%
    VM->>QR: Request Layer 0 (Hot)
    QR-->>CPU: Instant RAM pointer (~12 GB/s)
    par Overlap Compute & SSD Prefetch
        CPU->>CPU: Compute Layer 0 x B candidates
        VM->>WS: Prefetch Layer 10 (Cold 256 KiB Wafers)
        WS->>WS: O_DIRECT pread() -> Ring Slot #0
    end
    VM->>WS: Request Layer 10 (Cold)
    WS-->>CPU: Hand off Ring Slot #0 (Ready)
    par Overlap Compute & Next Prefetch
        CPU->>CPU: Compute Layer 10 x B candidates (Die-Bing)
        VM->>WS: Prefetch Layer 11 -> Ring Slot #1
    end
    CPU-->>WS: Release Slot #0 (Instantly recycled for Layer 12)
    VM->>QR: SIEVE_LM_HEAD (Pinned 152 MiB Sketch)
    QR-->>CPU: Screen 248K vocab -> Top-K exact -> Next Token
```

---

## 4. Component-to-Source Map

| Component | Role in Pipeline | Experimental Source |
|---|---|---|
| **Strip Converter & `ASIG0002` Emitter** | Read-only GGUF strip streaming, `Q4_REPACK`, `256 KiB` alignment, generic tensor-driven graph + Sieve emission | [asi_convert_v27.cpp](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer1_convert/asi_convert_v27.cpp) |
| **`ASIG0002` ABI Contract** | `64 B` header, `96 B` nodes, ~18 coarse universal LLM opcodes | [asi_graph_v2.h](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/include/asi_graph_v2.h) |
| **Universal LLM VM** | Executes `ASIG0002` opcodes directly on AVX2 `v2.7` kernels (zero model-brand code) | [asi_graph_vm.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi_graph_vm.c) |
| **`Quartz Runner` + `Wafer-Stream` + `Die-Bing` Planner** | Startup hot-layer pinning, `O_DIRECT` `QD=16` `32 MiB` ring prefetching, shared-wafer `B=2..4` batching | [asi_planner.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi_planner.c) |

---

## 5. Full End-to-End Prompt-to-Reply Routing, Skipping & Timing Budget

```mermaid
flowchart TD
    IN["1. User Prompt"] --> TOK["2. C11 Hash-BPE Tokenizer<br/>+ Prefill (TTFT)"]
    TOK --> EMB["3. EMBED_LOOKUP<br/>(Quartz 1024-row LRU Cache)"]
    EMB --> PLAN{"4. Auto-Planner<br/>Per-Layer Route"}

    PLAN -- "Hot / Looped Layer" --> QR["Quartz Runner Hit<br/>(~12 GB/s Pinned RAM · 0 ms SSD)"]
    PLAN -- "Cold Layer" --> WS["Wafer-Stream O_DIRECT<br/>(256 KiB Ring · Overlapped Prefetch)"]
    PLAN -- "MoE Layer (if present)" --> MOE["TOPK_ROUTER (Top-2 of 8)<br/>SKIP 75% Cold Experts!"]

    QR --> DB["5. Die-Bing Parallel Compute<br/>(B=2..4 Rays Over 1 Shared Wafer)"]
    WS --> DB
    MOE --> DB

    DB --> SIEVE["6. SIEVE_LM_HEAD (Pinned 1-Bit Sketch)<br/>SKIP 99.18% Vocab -> Score Top 2,048"]
    SIEVE --> OUT["7. Output Token + Timing Budget<br/>Total Reply = TTFT + N * (Exposed_SSD + CPU_ms + Sieve_ms)"]
```
