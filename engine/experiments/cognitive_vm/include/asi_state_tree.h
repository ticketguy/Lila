#ifndef LILA_ASI_STATE_TREE_H
#define LILA_ASI_STATE_TREE_H

/*
 * ASI Cognitive VM — Multi-Slot State Tree, Session WAL, Grammar Guardrail,
 * and Adaptive Gear-Shifter C ABI Specification (Experimental).
 *
 * Generalizes ASI's 1-slot ASIPFX02 prefix snapshot (asi_arch.c) into a
 * multi-slot Copy-on-Write State Tree + crash-recoverable Session WAL,
 * engine-level grammar masking with forced-token fast-forward, and per-step
 * adaptive precision gear-shifting (E03 Cruise <-> Q6_K Careful).
 *
 * Isolation note: Header-only C11 ABI specification inside
 * source/engine/experiments/cognitive_vm/include/. Zero external dependencies.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Multi-Slot Copy-on-Write State Tree (Generalizes ASIPFX02 -> ASITREE1)
 * ========================================================================= */

#define ASI_STATE_TREE_MAGIC          "ASITREE1"
#define ASI_STATE_TREE_KV_PAGE_TOKENS 16U
#define ASI_STATE_SLOT_INVALID        0U

typedef uint32_t AsiStateSlotId;
typedef uint32_t AsiKvPageId;

typedef enum {
    ASI_PHASE_PROMPT    = 0,
    ASI_PHASE_THINK     = 1,
    ASI_PHASE_TOOL_CALL = 2,
    ASI_PHASE_TOOL_OBS  = 3,
    ASI_PHASE_ANSWER    = 4,
} AsiGenPhase;

/*
 * Copy-on-Write KV attention page descriptor.
 * Full-attention layers (e.g., 6 layers in Qwen3.5) store K/V in fixed
 * 16-token FP16 pages. Forking a slot increments refcount instead of
 * copying megabytes of KV cache; a write to a page with refcount > 1
 * triggers CoW allocation of a private page.
 */
typedef struct {
    AsiKvPageId page_id;
    uint32_t    refcount;
    uint32_t    n_tokens_used;  /* 1..ASI_STATE_TREE_KV_PAGE_TOKENS */
    uint32_t    layer_index;    /* Full-attention layer ordinal (0..n_fa-1) */
    uint16_t   *k_fp16;         /* [page_tokens * kv_dim] */
    uint16_t   *v_fp16;         /* [page_tokens * kv_dim] */
} AsiKvPage;

/*
 * Compact DeltaNet recurrent state slot.
 * DeltaNet layers (e.g., 18 layers in Qwen3.5) have O(1) state size
 * independent of sequence length, so each slot owns a compact copy of
 * conv_state + ssm_state (~few MB total) while sharing KV pages via CoW.
 */
typedef struct {
    uint32_t n_dn_layers;
    uint32_t reserved;
    uint64_t conv_bytes;
    uint64_t ssm_bytes;
    float   *conv_state;
    float   *ssm_state;
} AsiDeltaNetSlot;

/*
 * Metadata for one node (bookmark / branch) in the State Tree.
 */
typedef struct {
    AsiStateSlotId slot_id;
    AsiStateSlotId parent_slot_id;
    uint32_t       pos;             /* Sequence position (number of tokens) */
    uint32_t       phase;           /* AsiGenPhase */
    uint64_t       rng_state;       /* Exact xorshift64* PRNG state */
    uint64_t       created_seq;     /* Monotonic creation counter */
    char           label[64];       /* Human-readable bookmark/branch name */
} AsiStateNodeMeta;

/*
 * On-disk binary header for a serialized State Tree slot ("ASITREE1").
 * Backward-aligned with ASIPFX02 validation checks (numerics_version,
 * cart_identity_hash, key_hash, CRC-64 header + payload).
 */
typedef struct {
    char     magic[8];              /* "ASITREE1" */
    uint32_t numerics_version;      /* Must match LILA_ASI_NUMERICS_VERSION */
    uint32_t arch_id;               /* AsiV2ArchId */
    uint8_t  cart_identity_hash[24];
    uint8_t  key_hash[32];          /* SHA-256 of prompt/session identity */
    uint32_t slot_id;
    uint32_t parent_slot_id;
    uint32_t pos;
    uint32_t phase;
    uint64_t rng_state;
    uint32_t n_dn;
    uint32_t n_fa;
    uint32_t kv_page_tokens;
    uint32_t fp32_ref;
    uint64_t conv_bytes;
    uint64_t ssm_bytes;
    uint64_t k_bytes;
    uint64_t v_bytes;
    uint64_t payload_crc64;
    uint64_t header_crc64;          /* CRC-64 of all preceding bytes */
} AsiStateTreeFileHeader;

_Static_assert(sizeof(AsiStateTreeFileHeader) == 160,
               "AsiStateTreeFileHeader must be 160 bytes");

typedef struct LilaAsiSession LilaAsiSession;
typedef struct AsiStateTree   AsiStateTree;

/* State Tree lifecycle & operations */
AsiStateTree *lila_asi_state_tree_create(LilaAsiSession *session,
                                         uint32_t max_slots);
void          lila_asi_state_tree_free(AsiStateTree *tree);

/* Fork current active session state into a new CoW slot (bookmark). */
int lila_asi_state_fork(AsiStateTree *tree,
                        const char *label,
                        AsiStateSlotId *out_slot_id);

/* Restore active session state from an existing slot (O(1) KV refcount). */
int lila_asi_state_restore(AsiStateTree *tree, AsiStateSlotId slot_id);

/* Fork a new child branch from parent_slot_id and immediately activate it. */
int lila_asi_state_branch(AsiStateTree *tree,
                          AsiStateSlotId parent_slot_id,
                          const char *label,
                          AsiStateSlotId *out_slot_id);

/* Delete a slot and release unreferenced CoW KV pages. */
int lila_asi_state_delete(AsiStateTree *tree, AsiStateSlotId slot_id);

/* Atomic save/load of a slot to disk (tmp + fsync + rename, ASITREE1). */
int lila_asi_state_save_file(const AsiStateTree *tree,
                             AsiStateSlotId slot_id,
                             const uint8_t key_hash[32],
                             const char *filepath);

int lila_asi_state_load_file(AsiStateTree *tree,
                             const uint8_t expected_key_hash[32],
                             const char *filepath,
                             const char *label,
                             AsiStateSlotId *out_slot_id);

/* =========================================================================
 * 2. Crash-Recoverable Session WAL (Write-Ahead Log)
 * ========================================================================= */

typedef enum {
    ASI_WAL_REC_CHECKPOINT = 1,
    ASI_WAL_REC_TOKENS     = 2,
    ASI_WAL_REC_TOOL_OBS   = 3,
} AsiWalRecordKind;

typedef struct AsiWalHandle AsiWalHandle;

typedef struct {
    uint64_t seq;
    uint32_t kind;              /* AsiWalRecordKind */
    uint32_t phase;             /* AsiGenPhase */
    uint32_t checkpoint_id;     /* Associated StateTree slot/checkpoint ID */
    uint32_t n_tokens;
    uint64_t rng_state;         /* Exact PRNG state AFTER this record */
    const int32_t *token_ids;
    const char    *tool_journal_json; /* Optional tool call/observation JSON */
} AsiWalRecord;

AsiWalHandle *lila_asi_wal_open(const char *wal_dir, const char *session_id);
void          lila_asi_wal_close(AsiWalHandle *wal);

/* Durably append record (write + flush + fsync). */
int lila_asi_wal_append(AsiWalHandle *wal, const AsiWalRecord *rec);

/*
 * Resume session from latest valid checkpoint + replay only un-checkpointed
 * tail tokens, restoring exact uint64_t rng_state and phase.
 */
int lila_asi_wal_resume(AsiWalHandle *wal,
                        AsiStateTree *tree,
                        uint64_t *out_rng_state,
                        uint32_t *out_phase,
                        uint32_t *out_replayed_tokens);

/* =========================================================================
 * 3. Engine-Level Grammar Mask & Forced-Token Fast-Forward
 * ========================================================================= */

typedef struct AsiGrammarEngine AsiGrammarEngine;

typedef struct {
    uint32_t legal_count;           /* Number of legal tokens at this step */
    uint32_t forced_count;          /* >0 when lm_head can be skipped */
    int32_t  forced_tokens[32];     /* Deterministic forced token sequence */
    uint8_t  is_complete;           /* 1 when grammar reached accepting end */
    uint8_t  reserved[3];
} AsiGrammarStepResult;

/* Compile JSON Schema (for 1..N loaded tools) over cartridge BPE vocab. */
AsiGrammarEngine *lila_asi_grammar_compile(const char *tool_schemas_json,
                                           size_t json_len,
                                           uint32_t vocab_size);
void lila_asi_grammar_free(AsiGrammarEngine *eng);
void lila_asi_grammar_reset(AsiGrammarEngine *eng);

/*
 * Inspect current grammar state BEFORE running lm_head:
 * if out->forced_count > 0, engine skips lm_head and advances KV/DeltaNet
 * directly over out->forced_tokens[0..forced_count-1].
 */
int lila_asi_grammar_probe(const AsiGrammarEngine *eng,
                           AsiGrammarStepResult *out);

/* Mask illegal tokens in logits[0..vocab_size-1] to -INFINITY in-place. */
int lila_asi_grammar_apply_mask(const AsiGrammarEngine *eng,
                                float *logits,
                                uint32_t vocab_size);

/* Advance grammar DFA by one accepted token_id. */
int lila_asi_grammar_accept_token(AsiGrammarEngine *eng, int32_t token_id);

/* =========================================================================
 * 4. Adaptive Gear-Shifter (AsiStepPolicy) & Per-Step Telemetry
 * ========================================================================= */

typedef enum {
    ASI_GEAR_CRUISE_E03    = 0, /* Fast E03 1bit1024 path */
    ASI_GEAR_CAREFUL_Q6K   = 1, /* Exact Q6_K full-precision path */
    ASI_GEAR_BRANCH_VERIFY = 2, /* StateTree fork + exact Q6_K branch verify */
} AsiPrecisionGear;

typedef struct {
    float    margin_threshold;      /* Escalate to Careful if margin < this */
    float    entropy_threshold;     /* Escalate to Careful if entropy > this */
    float    branch_verify_margin;  /* Escalate to BranchVerify if margin < this */
    uint32_t careful_phase_mask;    /* Bitmask of AsiGenPhase forcing Careful */
} AsiStepPolicy;

typedef struct {
    uint32_t step_index;
    uint32_t pos;
    uint32_t phase;                 /* AsiGenPhase */
    uint32_t selected_gear;         /* AsiPrecisionGear */
    float    top1_logit;
    float    top2_logit;
    float    margin;                /* top1_logit - top2_logit */
    float    entropy;               /* Shannon entropy (nats) */
    uint8_t  escalated;             /* 1 if shifted out of Cruise */
    uint8_t  branch_verified;       /* 1 if StateTree branch-verify ran */
    uint8_t  reserved[2];
} AsiStepTelemetry;

int lila_asi_step_policy_decide(const AsiStepPolicy *policy,
                                const float *logits,
                                uint32_t vocab_size,
                                uint32_t step_index,
                                uint32_t pos,
                                uint32_t phase,
                                AsiStepTelemetry *out_telemetry);

#ifdef __cplusplus
}
#endif

#endif /* LILA_ASI_STATE_TREE_H */
