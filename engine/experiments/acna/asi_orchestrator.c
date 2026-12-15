/* Machine-direct C Orchestrator & Memory Fabric Kernels for ASI v2 (EXP-09).
 *
 * Implements:
 *   1) Strict declarative .asi v2 cartridge validation (rejecting BYTECODE and tampered hashes)
 *   2) Lightweight Context-Tip Probing across multiple frozen brains
 *   3) Secondary-Brain Verification Gate + Cross-Brain ACNA Bilinear Synergy Fusion
 *   4) Hard Room-Masked Recall, continuous-time LADC Heat (H) ODE, and Pairing Matrix selection
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define ASI_OK                      0
#define ASI_ERR_INVALID_ARG        -1
#define ASI_ERR_BAD_MAGIC          -2
#define ASI_ERR_BAD_VERSION        -3
#define ASI_ERR_BOUNDS             -4
#define ASI_ERR_CHECKSUM           -5
#define ASI_ERR_FORBIDDEN_BYTECODE -6
#define ASI_ERR_MISSING_SECTION    -7

#define ASI_SEC_HEADER        1u
#define ASI_SEC_ORCH_TABLE    2u
#define ASI_SEC_BRAIN_WEIGHTS 3u
#define ASI_SEC_ACNA_BRIDGES  4u
#define ASI_SEC_MEMORY_FABRIC 5u
#define ASI_SEC_SIGNATURE     6u
#define ASI_SEC_BYTECODE      99u

typedef struct {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t num_sections;
    uint32_t flags;
    uint64_t total_size;
    uint64_t payload_fnv64;
} ASI2Header;

typedef struct {
    uint32_t section_type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t sec_fnv64;
} ASISectionEntry;

static uint64_t fnv1a64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Validate binary .asi v2 cartridge layout, checksums, and zero-BYTECODE security policy. */
int asi_validate_cartridge(const uint8_t *buf, size_t len) {
    if (!buf || len < sizeof(ASI2Header)) {
        return ASI_ERR_INVALID_ARG;
    }

    ASI2Header hdr;
    memcpy(&hdr, buf, sizeof(ASI2Header));

    if (memcmp(hdr.magic, "ASI2", 4) != 0) {
        return ASI_ERR_BAD_MAGIC;
    }
    if (hdr.version != 2u) {
        return ASI_ERR_BAD_VERSION;
    }
    if (hdr.total_size != (uint64_t)len || hdr.num_sections == 0u || hdr.num_sections > 64u) {
        return ASI_ERR_BOUNDS;
    }

    size_t dir_bytes = (size_t)hdr.num_sections * sizeof(ASISectionEntry);
    if (sizeof(ASI2Header) + dir_bytes > len) {
        return ASI_ERR_BOUNDS;
    }

    /* Check global payload FNV-1a integrity first (covers directory + section payloads) */
    uint64_t got_global = fnv1a64(buf + sizeof(ASI2Header), len - sizeof(ASI2Header));
    if (got_global != hdr.payload_fnv64) {
        return ASI_ERR_CHECKSUM;
    }

    int has_orch = 0, has_weights = 0, has_bridges = 0, has_mf = 0, has_sig = 0;
    size_t data_start = sizeof(ASI2Header) + dir_bytes;

    for (uint32_t i = 0; i < hdr.num_sections; ++i) {
        ASISectionEntry sec;
        memcpy(&sec, buf + sizeof(ASI2Header) + (size_t)i * sizeof(ASISectionEntry), sizeof(ASISectionEntry));

        if (sec.section_type == ASI_SEC_BYTECODE) {
            return ASI_ERR_FORBIDDEN_BYTECODE;
        }
        if (sec.offset < (uint64_t)data_start || sec.offset > (uint64_t)len || sec.size > (uint64_t)len - sec.offset) {
            return ASI_ERR_BOUNDS;
        }
        uint64_t got_sec = fnv1a64(buf + sec.offset, (size_t)sec.size);
        if (got_sec != sec.sec_fnv64) {
            return ASI_ERR_CHECKSUM;
        }

        if (sec.section_type == ASI_SEC_ORCH_TABLE) has_orch = 1;
        else if (sec.section_type == ASI_SEC_BRAIN_WEIGHTS) has_weights = 1;
        else if (sec.section_type == ASI_SEC_ACNA_BRIDGES) has_bridges = 1;
        else if (sec.section_type == ASI_SEC_MEMORY_FABRIC) has_mf = 1;
        else if (sec.section_type == ASI_SEC_SIGNATURE) has_sig = 1;
    }

    if (!has_orch || !has_weights || !has_bridges || !has_mf || !has_sig) {
        return ASI_ERR_MISSING_SECTION;
    }
    return ASI_OK;
}

/* Lightweight Context-Tip Probing across multiple frozen brains. */
int asi_probe_and_route(
    const double *q,
    int d_q,
    const double *prototypes,
    int num_brains,
    const double *brain_margins,
    double tip_threshold,
    int *lead_id_out,
    int *active_mask_out,
    double *probe_scores_out
) {
    if (!q || !prototypes || !brain_margins || !lead_id_out || !active_mask_out || !probe_scores_out) {
        return ASI_ERR_INVALID_ARG;
    }
    if (d_q <= 0 || num_brains <= 0) {
        return ASI_ERR_INVALID_ARG;
    }

    double q_norm2 = 0.0;
    for (int j = 0; j < d_q; ++j) q_norm2 += q[j] * q[j];
    double q_norm = sqrt(q_norm2);
    if (q_norm < 1e-12) q_norm = 1e-12;

    int best_b = 0;
    double best_score = -1e30;

    for (int b = 0; b < num_brains; ++b) {
        const double *p = prototypes + (size_t)b * (size_t)d_q;
        double dot = 0.0, p_norm2 = 0.0;
        for (int j = 0; j < d_q; ++j) {
            dot += q[j] * p[j];
            p_norm2 += p[j] * p[j];
        }
        double p_norm = sqrt(p_norm2);
        if (p_norm < 1e-12) p_norm = 1e-12;
        double cos_sim = dot / (q_norm * p_norm);
        double margin_sig = tanh(0.35 * brain_margins[b]);
        double score = 0.85 * cos_sim + 0.15 * margin_sig;
        probe_scores_out[b] = score;
        if (score > best_score) {
            best_score = score;
            best_b = b;
        }
    }

    *lead_id_out = best_b;
    for (int b = 0; b < num_brains; ++b) {
        active_mask_out[b] = (b == best_b || probe_scores_out[b] >= tip_threshold) ? 1 : 0;
    }
    return ASI_OK;
}

/* Verification Gate: reject poisoned, divergent, NaN/Inf, or low-margin secondary brain contributions. */
int asi_verify_brain_output(
    const double *logits,
    int num_classes,
    const double *z_hub,
    int d_hub,
    double verify_margin,
    double max_norm
) {
    if (!logits || !z_hub || num_classes < 2 || d_hub <= 0) return 0;

    double z_norm2 = 0.0;
    for (int i = 0; i < d_hub; ++i) {
        if (!isfinite(z_hub[i])) return 0;
        z_norm2 += z_hub[i] * z_hub[i];
    }
    double z_norm = sqrt(z_norm2);
    if (!isfinite(z_norm) || z_norm > max_norm || z_norm < 1e-9) return 0;

    double top1 = -1e30, top2 = -1e30;
    for (int c = 0; c < num_classes; ++c) {
        double v = logits[c];
        if (!isfinite(v)) return 0;
        if (v > top1) {
            top2 = top1;
            top1 = v;
        } else if (v > top2) {
            top2 = v;
        }
    }
    return ((top1 - top2) >= verify_margin) ? 1 : 0;
}

/* Linear transport: z_hub (d_hub) = (h_src - mu_src) @ T + mu_hub */
int asi_transport_latent(
    const double *h_src,
    const double *mu_src,
    const double *T,
    const double *mu_hub,
    int d_src,
    int d_hub,
    double *z_hub_out
) {
    if (!h_src || !mu_src || !T || !mu_hub || !z_hub_out || d_src <= 0 || d_hub <= 0) {
        return ASI_ERR_INVALID_ARG;
    }
    for (int j = 0; j < d_hub; ++j) {
        double acc = mu_hub[j];
        for (int i = 0; i < d_src; ++i) {
            acc += (h_src[i] - mu_src[i]) * T[(size_t)i * (size_t)d_hub + (size_t)j];
        }
        z_hub_out[j] = acc;
    }
    return ASI_OK;
}

/* ACNA Closed-Form Bilinear Synergy Readout over [z_a (x) z_b || 1] @ W_syn. */
int asi_bilinear_synergy_logits(
    const double *z_a,
    const double *z_b,
    int d_hub,
    const double *W_syn,
    int num_classes,
    double *out_logits
) {
    if (!z_a || !z_b || !W_syn || !out_logits || d_hub <= 0 || num_classes <= 0) {
        return ASI_ERR_INVALID_ARG;
    }
    size_t bias_row = (size_t)d_hub * (size_t)d_hub;
    for (int c = 0; c < num_classes; ++c) {
        out_logits[c] = W_syn[bias_row * (size_t)num_classes + (size_t)c];
    }
    for (int i = 0; i < d_hub; ++i) {
        double za = z_a[i];
        size_t row_base = (size_t)i * (size_t)d_hub;
        for (int j = 0; j < d_hub; ++j) {
            double kron = za * z_b[j];
            const double *w_ptr = W_syn + (row_base + (size_t)j) * (size_t)num_classes;
            for (int c = 0; c < num_classes; ++c) {
                out_logits[c] += kron * w_ptr[c];
            }
        }
    }
    return ASI_OK;
}

/* Memory Fabric Hard Room-Masked Pre-Softmax Recall (0.0 cross-room leakage). */
int asi_room_masked_recall(
    const double *q,
    const double *K,
    const double *V,
    const int *slot_rooms,
    int query_room,
    const double *decay_bias,
    double beta,
    int N,
    int d_k,
    int d_v,
    double *out_v,
    double *out_weights
) {
    if (!q || !K || !V || !slot_rooms || !out_v || !out_weights || N <= 0 || d_k <= 0 || d_v <= 0) {
        return ASI_ERR_INVALID_ARG;
    }
    double max_logit = -INFINITY;
    for (int i = 0; i < N; ++i) {
        if (slot_rooms[i] != query_room) {
            out_weights[i] = -INFINITY;
            continue;
        }
        const double *ki = K + (size_t)i * (size_t)d_k;
        double dot = 0.0;
        for (int j = 0; j < d_k; ++j) dot += q[j] * ki[j];
        double b = decay_bias ? decay_bias[i] : 0.0;
        double logit = beta * dot + b;
        out_weights[i] = logit;
        if (logit > max_logit) max_logit = logit;
    }

    if (!isfinite(max_logit)) {
        for (int i = 0; i < N; ++i) out_weights[i] = 0.0;
        for (int j = 0; j < d_v; ++j) out_v[j] = 0.0;
        return ASI_OK;
    }

    double sum_exp = 0.0;
    for (int i = 0; i < N; ++i) {
        if (slot_rooms[i] != query_room) {
            out_weights[i] = 0.0;
        } else {
            double e = exp(out_weights[i] - max_logit);
            out_weights[i] = e;
            sum_exp += e;
        }
    }

    double inv_sum = 1.0 / (sum_exp > 1e-300 ? sum_exp : 1.0);
    for (int j = 0; j < d_v; ++j) out_v[j] = 0.0;
    for (int i = 0; i < N; ++i) {
        double w = out_weights[i] * inv_sum;
        out_weights[i] = w;
        if (w > 0.0) {
            const double *vi = V + (size_t)i * (size_t)d_v;
            for (int j = 0; j < d_v; ++j) {
                out_v[j] += w * vi[j];
            }
        }
    }
    return ASI_OK;
}

/* Exact continuous-time Ember LADC Heat (H = A) ODE step (matching rust/dynamics.rs). */
int asi_ladc_heat_step(
    const double *H_prev,
    const double *Q,
    const double *direct,
    const double *U,
    double alpha,
    double eps_a,
    double rho,
    double delta,
    double dt,
    int N,
    double *H_out
) {
    if (!H_prev || !Q || !direct || !U || !H_out || N <= 0) {
        return ASI_ERR_INVALID_ARG;
    }
    for (int i = 0; i < N; ++i) {
        double B = 2.0 * U[i] - 1.0;
        double Qp = Q[i] * (1.0 + alpha * B);
        double u = rho * Qp;
        double v = rho * ((1.0 - direct[i]) + delta);
        double total = u + v;
        double H_eq = eps_a + (1.0 - 2.0 * eps_a) * (u / total);
        double H_n = H_prev[i] + (H_eq - H_prev[i]) * (-expm1(-total * dt));
        if (H_n < eps_a) H_n = eps_a;
        if (H_n > 1.0 - eps_a) H_n = 1.0 - eps_a;
        H_out[i] = H_n;
    }
    return ASI_OK;
}

/* Exact Matrix-Vector 1-Hop Pairing Matrix Selection (W > w0, zero direct displacement). */
int asi_pairing_select(
    const double *P_ctx,
    int primary_idx,
    const int *direct_mask,
    double w0,
    int N,
    int *best_target_out,
    double *best_w_out
) {
    if (!P_ctx || !direct_mask || !best_target_out || !best_w_out || primary_idx < 0 || primary_idx >= N) {
        return ASI_ERR_INVALID_ARG;
    }
    const double *row = P_ctx + (size_t)primary_idx * (size_t)N;
    double best_w = w0;
    int best_j = -1;
    for (int j = 0; j < N; ++j) {
        if (direct_mask[j] != 0) continue;
        double w = row[j];
        if (w > best_w) {
            best_w = w;
            best_j = j;
        }
    }
    *best_target_out = best_j;
    *best_w_out = (best_j >= 0) ? best_w : w0;
    return ASI_OK;
}
