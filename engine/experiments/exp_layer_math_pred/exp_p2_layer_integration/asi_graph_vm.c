#include "asi_graph_vm.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "engine_v27/asi/asi_cpu.h"
#include "engine_v27/asi/asi_v2.h"
#include "engine_v27/runtime/q4k.h"
#include "asi_telemetry.h"

#define VM_MAX_LOOP_DEPTH 16
#define VM_MAX_MATVEC_MATS 4

typedef struct {
    float *conv_state; /* [conv_hist, qkv_dim] */
    float *ssm_state;  /* [n_heads, v_dim, k_dim] */
    uint32_t conv_hist;
    uint32_t qkv_dim;
    uint32_t ssm_elems;
} VmDeltaNetState;

typedef struct {
    uint16_t *k_cache; /* [max_ctx, kv_dim] FP16 */
    uint16_t *v_cache; /* [max_ctx, kv_dim] FP16 */
    uint32_t kv_dim;
} VmKvState;

struct AsiGraphVM {
    const AsiV2Cartridge *cart;
    AsiVmWeightProvider   provider;
    int                   has_provider;

    AsiGraphV2Header      header;
    AsiGraphV2Node       *nodes;
    uint32_t              graph_from_section;

    uint32_t              max_ctx;
    uint32_t              max_batch;
    uint32_t              n_threads;
    AsiThreadPool        *pool;

    /* Activation slots: slots[s] has capacity slot_caps[s] * max_batch floats */
    float               **slots;
    size_t               *slot_caps;

    /* Recurrent / KV states indexed by state_idx (0 .. n_state_slots - 1) */
    VmDeltaNetState      *dn_states;
    VmKvState            *kv_states;

    /* Precomputed RoPE inv_freq */
    float                *rope_inv_freq;
    uint32_t              rope_inv_dim;

    /* Quantized activation scratch for B * cols */
    LilaQ8KBlock         *qx_k;
    size_t                qx_k_cap;
    LilaQ8_64Block       *qx_64;
    size_t                qx_64_cap;
    float                *x_norm_buf;
    size_t                x_norm_cap;

    /* MoE scratch */
    float                *moe_gate;
    float                *moe_up;
    float                *moe_out;
    size_t                moe_inter_cap;
    size_t                moe_hidden_cap;

    /* Attention scratch */
    float                *attn_scores_buf;
    size_t                attn_scores_cap;

    /* Optional Sieve LM Head */
    LilaLhcIndex         *sieve_idx;
    LilaLhcWorkspace     *sieve_ws;
    LilaLhcMode           sieve_mode;
    uint32_t              sieve_k;

    /* Stats */
    uint64_t              eval_tokens;
    double                last_token_ms;

    /* Optional Telemetry */
    AsiTelBus            *tel_bus;
    uint32_t              tel_session_id;

    /* Optional Layer Tap */
    AsiVmLayerTapFn       layer_tap;
    void                 *layer_tap_ctx;
};

void asi_graph_vm_set_telemetry(AsiGraphVM *vm, AsiTelBus *bus, uint32_t session_id)
{
    if (!vm) return;
    vm->tel_bus = bus;
    vm->tel_session_id = session_id;
}

void asi_graph_vm_set_layer_tap(AsiGraphVM *vm, AsiVmLayerTapFn fn, void *ctx)
{
    if (!vm) return;
    vm->layer_tap = fn;
    vm->layer_tap_ctx = ctx;
}

static double vm_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void *vm_aligned_alloc(size_t align, size_t size)
{
    if (size == 0) size = align;
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    memset(p, 0, size);
    return p;
}

static const uint8_t *vm_get_weight(const AsiGraphVM *vm, int32_t weight_idx)
{
    if (weight_idx < 0 || (uint32_t)weight_idx >= vm->cart->n_tensors) return NULL;
    if (vm->has_provider && vm->provider.resolve_weight) {
        return vm->provider.resolve_weight(vm->provider.provider_ctx, weight_idx);
    }
    const AsiV2TensorEntry *t = &vm->cart->tensors[weight_idx];
    return vm->cart->weights_data + t->data_offset;
}

static void vm_lhc_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx)
{
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool && pool->n_threads > 1) {
        asi_pool_run(pool, (AsiTaskFn)fn, ctx);
    } else {
        fn(0, 1, ctx);
    }
}

/* --- Fast math helpers --- */

static inline float vm_fast_silu(float x)
{
    return x / (1.0f + expf(-x));
}

static inline float vm_fast_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static inline float vm_fast_softplus(float x)
{
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline uint16_t vm_fp32_to_fp16(float f)
{
#if defined(__F16C__)
    __m128 vf = _mm_set_ss(f);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t)_mm_extract_epi16(vh, 0);
#else
    return lila_fp32_to_fp16_bits(f);
#endif
}





























































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































                               const int32_t *token_ids,
                               uint32_t B,
                               uint32_t pos_start,
                               int branch_mode,
                               float *out_logits)
{
    if (!vm || !token_ids || B == 0 || B > vm->max_batch) return -1;
    if (!branch_mode && (pos_start + B > vm->max_ctx)) return -1;
    if (branch_mode && (pos_start >= vm->max_ctx)) return -1;

    double t0 = vm_now_ms();
    if (vm->pool) asi_pool_begin(vm->pool);

    uint32_t loop_sp = 0;
    uint32_t loop_iter[VM_MAX_LOOP_DEPTH];
    uint32_t loop_trip[VM_MAX_LOOP_DEPTH];

    uint32_t pc = 0;
    const int want_vm_node = asi_tel_wants(vm->tel_bus, ASI_TEL_CAT_LAYER);
    while (pc < vm->header.n_nodes) {
        const AsiGraphV2Node *n = &vm->nodes[pc];
        uint64_t tn0 = want_vm_node ? asi_monotonic_ns() : 0ULL;

        if (vm->has_provider && vm->provider.prefetch_node) {
            vm->provider.prefetch_node(vm->provider.provider_ctx, pc, vm->nodes, vm->header.n_nodes);
        }

        if (vm->layer_tap) {
            int32_t w0 = -1;
            if (n->op_code == ASI_V2_OP_RMSNORM && n->weight_idx[0] >= 0) {
                w0 = n->weight_idx[0];
            } else if (n->op_code == ASI_V2_OP_MATVEC_FUSED && (n->flags & ASI_NODE_F_FUSED_RMSNORM) && n->weight_idx[3] >= 0) {
                w0 = n->weight_idx[3];
            }
            if (w0 >= 0 && (uint32_t)w0 < vm->cart->n_tensors) {
                const char *tname = vm->cart->tensors[w0].name;
                uint32_t lidx = 0;
                if (sscanf(tname, "blk.%u.attn_norm.weight", &lidx) == 1) {
                    vm->layer_tap(vm->layer_tap_ctx, lidx, vm->slots[n->in_slots[0]],
                                  vm->cart->config.hidden_size, B);
                } else if (strcmp(tname, "output_norm.weight") == 0) {
                    vm->layer_tap(vm->layer_tap_ctx, vm->cart->config.n_layers, vm->slots[n->in_slots[0]],
                                  vm->cart->config.hidden_size, B);
                }
            }
        }

        switch ((AsiV2GraphOpCode)n->op_code) {
            case ASI_V2_OP_NOP:
                break;

            case ASI_V2_OP_EMBED_LOOKUP: {
                const AsiV2TensorEntry *te = &vm->cart->tensors[n->weight_idx[0]];
                uint32_t H = (uint32_t)te->shape[0];
                int is_rep = (te->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
                size_t rb = lila_quant_row_bytes(te->quant_type, (int)H, is_rep);