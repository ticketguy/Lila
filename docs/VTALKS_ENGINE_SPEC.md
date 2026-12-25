# vTalks Conversational Engine — Specification, Contract & Math Validation Record

> **Status:** Architectural Specification & Active Math Validation (`v1.0-draft`, December 2026)  
> **Scope:** Evolves standalone `lila-vtalks` (`source/src/vtalks/`) from a one-way push-to-talk ASR wrapper into a **bidirectional, CPU-first, zero-bloat conversational nervous system** sitting between raw audio hardware and **any text LLM**.  
> **Persistent Experiment Data Root:** `/home/ticket/workspaces/lila/experiments/vtalks_math/` (all extracted datasets, fitted math parameters, benchmarks, and synthesized audio samples are stored permanently here — never in `/tmp/`).

---

## 1. Core Architectural Philosophy: "Vocal Cords & Ears" vs. "Nervous System"

Training or running a giant 3B+ end-to-end speech-to-speech LLM is incompatible with CPU-first, low-RAM laptops (`i5-5300U`), mobile devices, and microcontrollers. At the same time, pure classical DSP cannot synthesize natural human voices, and plain single-tone TTS sounds robotic even with a brilliant LLM behind it.

**vTalks resolves this with a clean symmetric split:**

1. **Pluggable Neural "Ears & Vocal Cords" (Swappable Models):**
   - **Listening slot (ASR):** Pluggable speech-to-text model (currently warm `libparakeet.so` with `ggml-parakeet-tdt-0.6b-v3-q4_k.bin`; swappable without changing Lila Core or the vTalks protocol).
   - **Speaking slot (TTS):** Pluggable style-conditioned neural TTS (e.g., Kokoro-82M / StyleTTS2-class CPU models that accept a compact style embedding vector $\mathbf{s} \in \mathbb{R}^{D}$ alongside text).
2. **The vTalks "Nervous System" (Learned Lightweight Math + Bare-Metal C11 DSP):**
   - **Listening Math:** C11 DSP front-end (AEC, causal spectral denoise, neural/hybrid VAD) + acoustic prosody extraction ($F_0$ pitch contour, RMS energy, speaking rate, pause distributions) + data-fitted turn-taking / end-of-utterance (EOU) and barge-in vs. backchannel math.
   - **Speaking Math:** Style-vector emotion algebra ($\mathbf{s}_{\text{out}} = \mathbf{s}_{\text{base}} + \sum_k \alpha_k \mathbf{d}_k$), LLM performance-tag parsing + automatic acoustic mirroring, emotion-conditioned cadence & pause timing math, speaker-matched micro-acoustic crossfading (`inhale`, `sigh`, `chuckle`, `mhm`), and clause-level streaming with word-timestamped `60–80 ms` smooth barge-in ducking.

### Independence & Ecosystem Boundaries
- **Standalone-first (`lila-vtalks`):** Zero required dependency on `LilaCore`, `Harness`, `OIA`, or `Sensa`. Any text LLM can speak and listen through the same contract.
- **Speech boundary:** `vTalks` owns native voice & speech across the Lila ecosystem; `Sensa` delegates transcription to `vTalks` rather than duplicating speech stacks.
- **Asset packing (`.asi` compatibility):** Emotion direction matrices (a few KiB of `float32`), learned cadence tables (`< 1 KiB`), and optional speaker-matched micro-acoustic clips pack cleanly into the already-reserved `ASI_SEC_AUDIO = 0x0B` section of `.asi` (`asi_v2.h`).
- **Privacy boundary preserved:** Sessions marked `PRIVATE_OIA` bypass live partial streaming, prosody logging, and disk persistence, and wipe PCM buffers in memory immediately after transcription.

---

## 2. Bidirectional Engine Topology

```mermaid
flowchart LR
    subgraph HW["Audio Hardware (PC / Mobile / MCU via VTAP1)"]
        Mic["Microphone Input (16 kHz)"]
        Spk["Speaker Output + AEC Ref"]
    end

    subgraph VT["vTalks Bidirectional Engine (C11 DSP + Learned Math)"]
        subgraph Listen["Listening Engine"]
            DSP["C11 DSP: RingBuf + AEC + Causal Denoise + VAD"]
            Prosody["Prosody Math: F0, RMS dB, Rate, Pauses"]
            Turn["Turn-Taking & Barge-In Classifier"]
            ASR["Pluggable ASR (Parakeet + C11 EdgeGuard)"]
        end
        subgraph Speak["Speaking Engine"]
            Proto["Performance Protocol Parser (Explicit + Auto)"]
            Style["Style-Vector Emotion Math + Cadence/Pause Math"]
            TTS["Pluggable Style TTS (Kokoro-82M / StyleTTS2)"]
            Mixer["C11 Clause Streamer + Micro-Acoustics + 60-80ms Duck"]
        end
    end

    LLM["ANY TEXT LLM (Lila / Qwen / Llama / External)"]

    Mic --> DSP
    DSP --> Prosody
    DSP --> ASR
    Prosody --> Turn
    ASR --> Turn
    Turn -->|"VTalksInputEvent (text + acoustic_state + turn_state + cut_word)"| LLM

    LLM -->|"VTalksOutputCommand (text + emotion/delivery cues)"| Proto
    Prosody -.->|"User acoustic mirror (e.g. whisper -> soft)"| Proto
    Proto --> Style
    Style --> TTS
    TTS --> Mixer
    Mixer --> Spk
    Mixer -.->|"Playback PCM Reference"| DSP
    Mixer -.->|"Word timestamps on barge-in"| Turn
```

---

## 3. Frozen vTalks Engine Contract (`v1.0-draft`)

### 3.1 Listening Event (`VTalksInputEvent`: vTalks → Any Text LLM)

Emitted incrementally during live speech (`is_final=false`) and once at turn completion or barge-in (`is_final=true`):

```json
{
  "schema_version": "vtalks.input.v1",
  "session_id": "sess-001",
  "utterance_id": "utt-042",
  "timestamp_ms": 1734065200120,
  "is_final": true,
  "is_private_oia": false,
  "transcript": {
    "committed_text": "Wait hold on, actually check the second file instead",
    "tentative_text": "",
    "words": [
      {"text": "Wait", "t0_ms": 120, "t1_ms": 340, "confidence": 0.96},
      {"text": "hold", "t0_ms": 360, "t1_ms": 590, "confidence": 0.94}
    ]
  },
  "acoustic_state": {
    "f0_hz_mean": 148.2,
    "f0_hz_std": 21.6,
    "f0_slope_st_per_s": 2.4,
    "rms_db_mean": -18.4,
    "rms_db_peak": -9.1,
    "speaking_rate_syllables_per_s": 4.6,
    "pause_ratio": 0.14,
    "trailing_silence_ms": 480,
    "voice_quality": "normal",
    "inferred_tone": "urgent"
  },
  "turn_state": {
    "state": "barge_in",
    "eou_probability": 0.91,
    "is_backchannel": false
  },
  "barge_in_context": {
    "interrupted_utterance_id": "asst-041",
    "interrupted_at_word": "actually",
    "interrupted_word_index": 7,
    "assistant_spoken_prefix": "I already checked the first file and I was actually",
    "duck_fade_ms": 70
  }
}
```

- **`voice_quality` enum:** `whispered | soft | normal | energetic | strained`
- **`inferred_tone` enum:** `calm | warm | excited | hesitant | urgent | frustrated`
- **`turn_state.state` enum:** `speaking | brief_pause | yielding | completed | barge_in | backchannel`

### 3.2 Speaking Command (`VTalksOutputCommand`: Any Text LLM → vTalks)

An LLM may send either a structured command or plain text with optional inline delivery tags:

**Inline Performance Tag Grammar (Explicit Mode):**
- Emotion / delivery tag: `[warm]`, `[warm, soft]`, `[amused, bright]`, `[empathetic]`, `[whispered]`, `[serious]`
- Pause tag: `[pause:250ms]` (clamped to `[50ms, 2000ms]`)
- Micro-acoustic cue: `[inhale]`, `[sigh]`, `[chuckle]`, `[mhm]`
- Rate override: `[rate:0.90]` (clamped to `[0.70, 1.35]`)

Example LLM output:
```text
[warm, soft] Oh no... [pause:250ms] [sigh] I didn't realize it was that bad.
[amused, bright] Wait— [chuckle] are you actually serious right now?!
```

Parsed internal representation consumed by the Speaking Engine:

```json
{
  "schema_version": "vtalks.output.v1",
  "utterance_id": "asst-042",
  "mode": "hybrid",
  "mirror_user_acoustics": true,
  "segments": [
    {
      "clause_index": 0,
      "clean_text": "Oh no...",
      "emotion_weights": {"warm": 0.65, "soft": 0.55},
      "pace_multiplier": 0.89,
      "energy_db_offset": -3.0,
      "pause_before_ms": 0,
      "pause_after_ms": 250,
      "micro_events_after": ["sigh"]
    },
    {
      "clause_index": 1,
      "clean_text": "I didn't realize it was that bad.",
      "emotion_weights": {"warm": 0.65, "soft": 0.55},
      "pace_multiplier": 0.90,
      "energy_db_offset": -3.0,
      "pause_before_ms": 0,
      "pause_after_ms": 380,
      "micro_events_after": []
    }
  ]
}
```

- **Automatic Mode (zero tags):** When an LLM emits plain text with no `[...]` tags, `vTalks` parses punctuation (`...`, `?!`, `—`, `!`, `?`, `,`), clause length, and the latest `VTalksInputEvent.acoustic_state` (e.g., if user `voice_quality == "whispered"`, apply `soft` style bias and `-6 dB` gain ceiling).

### 3.3 Style-Vector Emotion Math

Given a base speaker style vector $\mathbf{s}_{\text{base}} \in \mathbb{R}^{D}$ (e.g., $D = 256$) and unit-normalized emotion direction vectors $\mathbf{d}_k \in \mathbb{R}^{D}$ fitted from real emotional speech embeddings via PCA / ridge regression / class-centroid differences:

$$\mathbf{s}_{\text{out}} = \text{clamp}_{\mathcal{B}}\!\left(\mathbf{s}_{\text{base}} + \sum_{k=1}^{K} \alpha_k \, \mathbf{d}_k\right)$$

where $\alpha_k \in [0, 1]$ is the requested emotion intensity and $\text{clamp}_{\mathcal{B}}$ bounds the norm deviation $\|\mathbf{s}_{\text{out}} - \mathbf{s}_{\text{base}}\|_2 \le r_{\max}$ so blended vectors never drift off the TTS speaker manifold (preventing voice breakdown or timbre drift).

For length-indexed style packs (such as Kokoro-82M's `[510, 1, 256]` pack), $\mathbf{s}_{\text{base}}(L)$ is indexed by phoneme sequence length $L$, and the displacement $\Delta \mathbf{s} = \sum_k \alpha_k \mathbf{d}_k$ is applied directly at that slice (with optional length-invariant projection verified in Experiment M2).

### 3.4 Cross-Device Wire Header (`VTAP1`, Future Phase 3)

Fixed 16-byte packed header (`_Static_assert(sizeof(VTalksPktHdr) == 16)`):
- `magic[4] = "VTAP"`, `version = 1`, `codec` (`0=PCM_S16LE_16K`, `1=PCM_S16LE_8K`, `2=OPUS`, `3=ADPCM_IMA`), `flags` (`EOS | PRIVATE_OIA | HAS_REF_ECHO | VAD_HINT`), `seq_u32`, `payload_len_u16`, `crc16_u16`.
- `20 ms` frames (`640 B` raw `s16le` or `160 B` IMA-ADPCM) fit single MTU UDP/BLE/WebSocket/USB-CDC packets with `< 4 KiB` static SRAM on MCUs.

---

## 4. Two-Phase Math Validation Strategy (Prove Math First → Freeze C11 Second)

Before porting into bare-metal C11 (`libvtalks_dsp.so` / `libvtalks_speak.so`), both halves of the math are validated in Python with full saved datasets under `/home/ticket/workspaces/lila/experiments/vtalks_math/`:

| Experiment | Input Data | What It Validates & Saves |
|---|---|---|
| **M1 — Listening Prosody, VAD & Turn-Taking Math** | Real human recordings in `/home/ticket/workspaces/lila/experiments/voice/recordings/` and `~/.local/share/lila/recordings/` | Frame-level (`10 ms`) RMS dB, spectral flux, zero-crossing rate, autocorrelation/YIN $F_0$ pitch, syllable-nucleus speech rate, pause-gap histograms, fitted `brief_pause` vs. `yield/EOU` thresholds, backchannel (`<= 500 ms` burst) vs. barge-in (`>= 600 ms` sustained) decision rules, and RMS-vs-Hybrid VAD comparison. |
| **M2 — Speaking Emotion Math, Cadence, Micro-Acoustics & Barge-In** | Real TTS / voice-manifold style vectors + real/synthesized speech clauses + simulated barge-in timings | Performance-tag parser + auto-mirroring rules; style-vector algebra (PCA/ridge emotion basis, norm-clamping stability, cross-emotion cosine orthogonality); emotion-conditioned rate/pause curves; clause-level chunking TTFA latency; speaker-matched RMS/zero-crossing micro-clip crossfade quality; `60–80 ms` raised-cosine barge-in ducking & exact interrupted-word recovery. |

---

## 5. Five Frontier-Breaking Engineering Levels ("Unreal Engine of Voice AI")

Rather than competing with cloud labs on 70B monolithic audio models, **vTalks** beats them on **deterministic 10 ms C11 latency physics, surgical acoustic control, and zero-bloat modularity** where ASR, LLM, and TTS are swappable plugins:

1. **Level 1 — `VTalks-StressBridge` (Sub-Word Acoustic-to-Token Fusion):**
   - Keeps a C11 per-10ms prosody ring buffer (`F0`, pre-AGC `in_rms_db`, spectral tilt, speaking rate) aligned with `VTalksToken` 10 ms timestamps.
   - As each word commits in `EdgeGuard`, looks up `[t_start, t_end]` in `< 0.1 ms` of C11 math and tags statistical outliers relative to the speaker's online baseline:
     `I didn't say *SHE*[+4.1dB, +38Hz, 1.38x_dur] stole my CUDA code [falling_F0, tense]`
   - Pairs with zero-copy `libvtalks_dsp` → `libparakeet.so` incremental log-mel & adaptive `1.0s -> 2.0s -> 3.0s` compute graphs (`TTFT < 250 ms`).
2. **Level 2 — Speculative Pre-Fill + Dual-Speed Full-Duplex Loop (`< 250 ms` Turn Latency):**
   - Streams `EdgeGuard`-committed words incrementally into ASI's KV-cache while the user is still speaking; when `P(EOU) > 0.85`, the first reply token fires in `50–150 ms`.
   - Runs a sub-80 ms deterministic C11 Reflex Track beside the LLM: hesitation pause (`hold`), `< 350 ms` nod (`backchannel` → keep speaking), `>= 420–650 ms` speech-density barge-in (`70 ms` raised-cosine duck + exact sample-accurate cut word fed back to LLM).
3. **Level 3 — True Full-Duplex Speaking (`C11 MDF AEC` + Live Emotional Style-Vector TTS):**
   - **C11 128 ms MDF AEC + DTD (`DONE` — verified `35.57 dB` ERLE, `80/80` DTD, `0.31 ms/frame`):** Strictly first in `libvtalks_dsp.so` (`AEC -> Causal Denoise -> Hybrid VAD -> Speech-Gated AGC`).
   - **Live Emotional Voice Output (`M2b`):** Compact style-conditioned CPU TTS (Kokoro-82M / StyleTTS2-class) driven by `VTAD1` (`ASI_SEC_AUDIO = 0x0B`) 256-D Length-Deconfounded Ridge emotion vectors, `>= 4`-word minimum breath-group clause streaming (zero underrun on 2-core CPU), and speaker-matched crossfaded micro-acoustics (`inhale`, `sigh`, `chuckle`, `mhm`).
4. **Level 4 — Zero-Config Online Speaker Self-Calibration + Owner Voice-Lock:**
   - First `3–5 s` rolling online speaker baseline (`median_F0`, `normal_speech_db`, `avg_syllable_rate`) so whispering/stress/excitement is always measured *relative to whoever is talking* (85 Hz bass or 240 Hz soprano) with zero manual setup.
   - Optional lightweight Owner Voice-Lock gate (aligned with Private OIA) rejecting background TV or other speakers before barge-in or LLM trigger.
5. **Level 5 — Hard Real-Time Discipline & Automated Regression Gate (`vtalks_bench`):**
   - Zero `malloc` / zero locks inside the 10 ms callback (verified ASan/UBSan/LSan clean; `65.5 KiB` static MCU state).
   - Hard budgets enforced automatically on real recordings + synthetic echo/overlap: `DSP < 0.5 ms/frame`, `barge-in duck <= 70 ms` with `100%` cut-word recovery, `AEC ERLE >= 15–20 dB`, single-file `.asi` (`VTAD1` `0x0B`) asset packing.

---

## 6. Persistent Artifact & Data Layout

All experiment code and data are permanently saved in the workspace under:

```text
/home/ticket/workspaces/lila/experiments/vtalks_math/
├── README.md                              # Index of experiments & saved artifacts
├── vtalks_contract.py                     # Canonical Python dataclasses + JSON schema + tag parser
├── exp_m1_listening_math.py               # Listening prosody, hybrid VAD & turn-taking math script
├── exp_m2_speaking_math.py                # Speaking style-vector, cadence, clause-stream & barge-in script
└── results/
    ├── m1_corpus_manifest.json            # Exact recording inventory + SHA-256 hashes
    ├── m1_utterance_features.json         # Per-recording prosody & pause features
    ├── m1_pause_segments.csv              # Every detected speech/pause interval for fitting
    ├── m1_fitted_turn_params.json         # Fitted thresholds & logistic/rule EOU + barge-in math
    ├── m2_emotion_basis.json              # Fitted emotion direction vectors & orthogonality matrix
    ├── m2_cadence_timing_params.json      # Emotion-conditioned rate, gain & pause math table
    ├── m2_barge_in_and_clause_bench.json  # Clause-stream TTFA, ducking & cut-word accuracy results
    ├── m2_audio_samples/                  # Saved WAV demos (crossfades, cadence, 70ms barge-in duck)
    └── manifest_sha256.json               # Integrity hashes for all saved data files
```
