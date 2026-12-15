#define _POSIX_C_SOURCE 200809L
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
#include "asi_v2.h"
}
#include "../include/asi_graph_v2.h"

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static bool write_zeros(std::FILE *f, uint64_t n, uint64_t *crc) {
    static const uint8_t z[65536] = {0};
    while (n > 0) {
        size_t chunk = (size_t)(n < sizeof(z) ? n : sizeof(z));
        if (std::fwrite(z, 1, chunk, f) != chunk) return false;
        if (crc) {
            /* asi_v2_crc64 is not incremental in header, so we compute section CRC on buffer or via incremental helper */
        }
        n -= chunk;
    }
    return true;
}

static uint64_t crc64_update(uint64_t crc, const uint8_t *data, size_t len) {
    static uint64_t tab[256];
    static bool init = false;
    if (!init) {
        for (uint64_t i = 0; i < 256; ++i) {
            uint64_t c = i << 56;
            for (int b = 0; b < 8; ++b) c = (c & 0x8000000000000000ULL) ? ((c << 1) ^ 0x42F0E1EBA9EA3693ULL) : (c << 1);
            tab[i] = c;
        }
        init = true;
    }
    for (size_t i = 0; i < len; ++i) {
        crc = tab[(crc >> 56) ^ data[i]] ^ (crc << 8);
    }
    return crc;
}

static bool write_buf(std::FILE *f, const void *p, size_t n, uint64_t *crc) {
    if (n == 0) return true;
    if (std::fwrite(p, 1, n, f) != n) return false;
    if (crc) *crc = crc64_update(*crc, (const uint8_t *)p, n);
    return true;
}

static bool write_pad(std::FILE *f, uint64_t n, uint64_t *crc) {
    static const uint8_t z[65536] = {0};
    while (n > 0) {
        size_t chunk = (size_t)(n < sizeof(z) ? n : sizeof(z));
        if (!write_buf(f, z, chunk, crc)) return false;
        n -= chunk;
    }
    return true;
}

static void build_graph_from_cart(const AsiV2Cartridge &cart, std::vector<uint8_t> &out_sec) {
    std::unordered_map<std::string, int32_t> tmap;
    for (uint32_t i = 0; i < cart.n_tensors; ++i) {
        tmap[cart.tensors[i].name] = (int32_t)i;
    }
    auto find_t = [&](const std::string &name) -> int32_t {
        auto it = tmap.find(name);
        return (it != tmap.end()) ? it->second : -1;
    };
    auto find_t_any = [&](std::initializer_list<std::string> names) -> int32_t {
        for (const auto &n : names) {
            int32_t idx = find_t(n);
            if (idx >= 0) return idx;
        }
        return -1;
    };
    auto make_node = [](uint32_t op) -> AsiGraphV2Node {
        AsiGraphV2Node n{};
        n.op_code = op;
        for (int k = 0; k < 4; ++k) { n.in_slots[k] = -1; n.out_slots[k] = -1; n.weight_idx[k] = -1; }
        return n;
    };

    constexpr int32_t SLOT_TOK = 0, SLOT_X = 1, SLOT_NORM = 2, SLOT_Q = 3, SLOT_K = 4, SLOT_V = 5, SLOT_BETA = 6;
    constexpr int32_t SLOT_ATTN_OUT = 7, SLOT_PROJ_OUT = 8, SLOT_FFN_GATE = 9, SLOT_FFN_UP = 10, SLOT_LOGITS = 13;
    std::vector<AsiGraphV2Node> nodes;
    const float eps = cart.config.rms_norm_eps;
    const uint32_t H = cart.config.hidden_size;

    int32_t w_emb = find_t("token_embd.weight");
    if (w_emb >= 0) {
        AsiGraphV2Node n = make_node(ASI_V2_OP_EMBED_LOOKUP);
        n.in_slots[0] = SLOT_TOK; n.out_slots[0] = SLOT_X; n.weight_idx[0] = w_emb; n.f_params[0] = cart.config.embed_scale;
        nodes.push_back(n);
    }

    for (uint32_t i = 0; i < cart.config.n_layers; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        int32_t w_anorm = find_t(p + "attn_norm.weight");
        int32_t w_conv = find_t(p + "ssm_conv1d.weight");
        int32_t w_a = find_t(p + "ssm_a");
        if (w_conv >= 0 && w_a >= 0) {
            int32_t in_s = SLOT_X;
            if (w_anorm >= 0) {
                AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X; rn.out_slots[0] = SLOT_NORM; rn.weight_idx[0] = w_anorm; rn.f_params[0] = eps;
                nodes.push_back(rn); in_s = SLOT_NORM;
            }
            AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
            mv.in_slots[0] = in_s;
            mv.out_slots[0] = SLOT_Q; mv.out_slots[1] = SLOT_K; mv.out_slots[2] = SLOT_V; mv.out_slots[3] = SLOT_BETA;
            mv.weight_idx[0] = find_t(p + "attn_qkv.weight");
            mv.weight_idx[1] = find_t(p + "attn_gate.weight");
            mv.weight_idx[2] = find_t(p + "ssm_alpha.weight");
            mv.weight_idx[3] = find_t(p + "ssm_beta.weight");
            mv.i_params[0] = 4; nodes.push_back(mv);

            uint32_t qkv_dim = (uint32_t)cart.tensors[w_conv].shape[1];
            uint32_t k_conv = cart.config.ssm_conv_kernel > 0 ? cart.config.ssm_conv_kernel : (uint32_t)cart.tensors[w_conv].shape[0];
            AsiGraphV2Node cv = make_node(ASI_V2_OP_CONV1D_STATE);
            cv.in_slots[0] = SLOT_Q; cv.out_slots[0] = SLOT_Q; cv.weight_idx[0] = w_conv;
            cv.i_params[0] = (int32_t)i; cv.i_params[1] = (int32_t)qkv_dim; cv.i_params[2] = (int32_t)k_conv;
            nodes.push_back(cv);

            uint32_t v_dim = cart.config.ssm_group_count ? (cart.config.ssm_inner_size / cart.config.ssm_group_count) : 0;
            AsiGraphV2Node dn = make_node(ASI_V2_OP_DELTANET_STEP);
            dn.in_slots[0] = SLOT_Q; dn.in_slots[1] = SLOT_K; dn.in_slots[2] = SLOT_V; dn.in_slots[3] = SLOT_BETA;
            dn.out_slots[0] = SLOT_ATTN_OUT;
            dn.weight_idx[0] = w_a; dn.weight_idx[1] = find_t(p + "ssm_dt.bias"); dn.weight_idx[2] = find_t(p + "ssm_norm.weight");
            dn.i_params[0] = (int32_t)i; dn.i_params[1] = (int32_t)cart.config.ssm_group_count;
            dn.i_params[2] = (int32_t)cart.config.ssm_state_size; dn.i_params[3] = (int32_t)v_dim;
            dn.i_params[4] = (int32_t)cart.config.ssm_inner_size; dn.i_params[5] = (int32_t)qkv_dim;
            dn.f_params[0] = eps; nodes.push_back(dn);

            AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
            mo.in_slots[0] = SLOT_ATTN_OUT; mo.out_slots[0] = SLOT_PROJ_OUT; mo.weight_idx[0] = find_t(p + "ssm_out.weight"); mo.i_params[0] = 1;
            nodes.push_back(mo);

            AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
            ar.in_slots[0] = SLOT_X; ar.in_slots[1] = SLOT_PROJ_OUT; ar.out_slots[0] = SLOT_X; ar.i_params[0] = (int32_t)H;
            nodes.push_back(ar);
        } else {
            int32_t w_q = find_t(p + "attn_q.weight"), w_k = find_t(p + "attn_k.weight"), w_v = find_t(p + "attn_v.weight");
            if (w_q >= 0 && w_k >= 0 && w_v >= 0) {
                AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
                mv.flags = (w_anorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u;
                mv.in_slots[0] = SLOT_X; mv.out_slots[0] = SLOT_Q; mv.out_slots[1] = SLOT_K; mv.out_slots[2] = SLOT_V;
                mv.weight_idx[0] = w_q; mv.weight_idx[1] = w_k; mv.weight_idx[2] = w_v; mv.weight_idx[3] = w_anorm;
                mv.i_params[0] = 3; mv.f_params[0] = eps; nodes.push_back(mv);

                int32_t w_qn = find_t(p + "attn_q_norm.weight"), w_kn = find_t(p + "attn_k_norm.weight");
                if (w_qn >= 0 && w_kn >= 0) {
                    AsiGraphV2Node qkn = make_node(ASI_V2_OP_QK_NORM);
                    qkn.in_slots[0] = SLOT_Q; qkn.in_slots[1] = SLOT_K; qkn.out_slots[0] = SLOT_Q; qkn.out_slots[1] = SLOT_K;
                    qkn.weight_idx[0] = w_qn; qkn.weight_idx[1] = w_kn;
                    qkn.i_params[0] = (int32_t)cart.config.n_heads; qkn.i_params[1] = (int32_t)cart.config.n_kv_heads; qkn.i_params[2] = (int32_t)cart.config.head_dim;
                    qkn.f_params[0] = eps; nodes.push_back(qkn);
                }
                AsiGraphV2Node rp = make_node(ASI_V2_OP_ROPE_1D);
                rp.in_slots[0] = SLOT_Q; rp.in_slots[1] = SLOT_K; rp.out_slots[0] = SLOT_Q; rp.out_slots[1] = SLOT_K;
                rp.i_params[0] = (int32_t)cart.config.n_heads; rp.i_params[1] = (int32_t)cart.config.n_kv_heads;
                rp.i_params[2] = (int32_t)cart.config.head_dim; rp.i_params[3] = (int32_t)cart.config.rope_dim;
                rp.f_params[0] = cart.config.rope_theta; nodes.push_back(rp);

                AsiGraphV2Node gqa = make_node(ASI_V2_OP_KV_GQA_ATTN);
                gqa.in_slots[0] = SLOT_Q; gqa.in_slots[1] = SLOT_K; gqa.in_slots[2] = SLOT_V; gqa.out_slots[0] = SLOT_ATTN_OUT;
                gqa.i_params[0] = (int32_t)i; gqa.i_params[1] = (int32_t)cart.config.n_heads;
                gqa.i_params[2] = (int32_t)cart.config.n_kv_heads; gqa.i_params[3] = (int32_t)cart.config.head_dim;
                nodes.push_back(gqa);

                AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
                mo.in_slots[0] = SLOT_ATTN_OUT; mo.out_slots[0] = SLOT_PROJ_OUT; mo.weight_idx[0] = find_t(p + "attn_output.weight"); mo.i_params[0] = 1;
                nodes.push_back(mo);

                AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X; ar.in_slots[1] = SLOT_PROJ_OUT; ar.out_slots[0] = SLOT_X; ar.i_params[0] = (int32_t)H;
                nodes.push_back(ar);
            }
        }

        int32_t w_fnorm = find_t_any({p + "post_attention_norm.weight", p + "ffn_norm.weight"});
        int32_t w_fg = find_t(p + "ffn_gate.weight"), w_fu = find_t(p + "ffn_up.weight"), w_fd = find_t(p + "ffn_down.weight");
        if (w_fg >= 0 && w_fu >= 0 && w_fd >= 0) {
            AsiGraphV2Node gu = make_node(ASI_V2_OP_MATVEC_FUSED);
            gu.flags = ASI_NODE_F_SILU_MUL | ((w_fnorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u);
            gu.in_slots[0] = SLOT_X; gu.out_slots[0] = SLOT_FFN_GATE; gu.out_slots[1] = SLOT_FFN_UP;
            gu.weight_idx[0] = w_fg; gu.weight_idx[1] = w_fu; gu.weight_idx[3] = w_fnorm;
            gu.i_params[0] = 2; gu.f_params[0] = eps; nodes.push_back(gu);

            AsiGraphV2Node dn = make_node(ASI_V2_OP_MATVEC_FUSED);
            dn.in_slots[0] = SLOT_FFN_GATE; dn.out_slots[0] = SLOT_PROJ_OUT; dn.weight_idx[0] = w_fd; dn.i_params[0] = 1;
            nodes.push_back(dn);

            AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
            ar.in_slots[0] = SLOT_X; ar.in_slots[1] = SLOT_PROJ_OUT; ar.out_slots[0] = SLOT_X; ar.i_params[0] = (int32_t)H;
            nodes.push_back(ar);
        }
    }

    int32_t w_onorm = find_t("output_norm.weight");
    if (w_onorm >= 0) {
        AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
        rn.in_slots[0] = SLOT_X; rn.out_slots[0] = SLOT_NORM; rn.weight_idx[0] = w_onorm; rn.f_params[0] = eps;
        nodes.push_back(rn);
    }
    int32_t w_lm = find_t_any({"output.weight", "token_embd.weight"});
    if (w_lm >= 0) {
        AsiGraphV2Node lm = make_node(ASI_V2_OP_SIEVE_LM_HEAD);
        lm.in_slots[0] = (w_onorm >= 0) ? SLOT_NORM : SLOT_X; lm.out_slots[0] = SLOT_LOGITS; lm.weight_idx[0] = w_lm;
        lm.i_params[0] = (int32_t)cart.config.vocab_size; lm.i_params[1] = (int32_t)H;
        nodes.push_back(lm);
    }

    AsiGraphV2Header gh{};
    std::memcpy(gh.magic, ASI_GRAPH_V2_MAGIC, 8);
    gh.format_version = ASI_GRAPH_V2_FORMAT_VERSION;
    gh.n_slots = 14;
    gh.n_nodes = (uint32_t)nodes.size();
    gh.n_state_slots = cart.config.n_layers;
    gh.input_slot = SLOT_TOK;
    gh.output_slot = SLOT_LOGITS;
    gh.flags = ASI_GRAPH_F_WAFER_ALIGNED_256K | (asi_v2_find_section(&cart, ASI_SEC_SIEVE_SKETCH) ? ASI_GRAPH_F_HAS_SIEVE : 0u);
    gh.min_kernel_abi = 2u;

    out_sec.resize(sizeof(gh) + nodes.size() * sizeof(AsiGraphV2Node));
    std::memcpy(out_sec.data(), &gh, sizeof(gh));
    if (!nodes.empty()) std::memcpy(out_sec.data() + sizeof(gh), nodes.data(), nodes.size() * sizeof(AsiGraphV2Node));
}

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <in.asi> <out.asi>\n", argv[0]); return 2; }
    AsiV2Cartridge cart;
    char err[512] = {0};
    if (asi_v2_open(argv[1], &cart, err, sizeof(err)) != 0) {
        std::fprintf(stderr, "asi_v2_open failed: %s\n", err); return 1;
    }

    std::vector<uint8_t> graph_sec;
    build_graph_from_cart(cart, graph_sec);

    std::vector<const AsiV2SectionEntry *> copy_secs;
    for (uint32_t i = 0; i < cart.header.n_sections; ++i) {
        if (cart.sections[i].type != ASI_SEC_GRAPH) copy_secs.push_back(&cart.sections[i]);
    }
    const uint32_t n_sec = (uint32_t)copy_secs.size() + 1u;
    const uint64_t tbl_off = sizeof(AsiV2Header);
    const uint64_t first_off = align_up(tbl_off + (uint64_t)n_sec * sizeof(AsiV2SectionEntry), ASI_V2_PAGE_SIZE);

    std::FILE *out = std::fopen(argv[2], "wb");
    if (!out) { asi_v2_close(&cart); return 1; }

    AsiV2Header hdr = cart.header;
    hdr.n_sections = n_sec;
    hdr.section_table_offset = tbl_off;
    std::vector<AsiV2SectionEntry> secs(n_sec);
    write_buf(out, &hdr, sizeof(hdr), nullptr);
    write_buf(out, secs.data(), secs.size() * sizeof(AsiV2SectionEntry), nullptr);
    write_pad(out, first_off - (tbl_off + secs.size() * sizeof(AsiV2SectionEntry)), nullptr);

    uint64_t file_off = first_off;
    for (uint32_t si = 0; si < n_sec; ++si) {
        uint32_t stype = (si < copy_secs.size()) ? copy_secs[si]->type : ASI_SEC_GRAPH;
        secs[si].type = stype;
        secs[si].flags = 0;
        secs[si].offset = file_off;
        uint64_t crc = 0;

        if (stype == ASI_SEC_WEIGHTS) {
            uint64_t dir_bytes = sizeof(AsiV2WeightsHeader) + (uint64_t)cart.n_tensors * sizeof(AsiV2TensorEntry);
            uint64_t w_data_off = align_up(dir_bytes, ASI_WAFER_ALIGN);
            std::vector<AsiV2TensorEntry> tentries(cart.n_tensors);
            uint64_t w_cur = 0;
            for (uint32_t ti = 0; ti < cart.n_tensors; ++ti) {
                tentries[ti] = cart.tensors[ti];
                tentries[ti].data_offset = w_cur;
                w_cur += align_up(tentries[ti].data_size, ASI_WAFER_ALIGN);
            }
            secs[si].size = w_data_off + w_cur;
            AsiV2WeightsHeader wh{cart.n_tensors, 0, w_data_off};
            write_buf(out, &wh, sizeof(wh), &crc);
            write_buf(out, tentries.data(), tentries.size() * sizeof(AsiV2TensorEntry), &crc);
            write_pad(out, w_data_off - dir_bytes, &crc);
            for (uint32_t ti = 0; ti < cart.n_tensors; ++ti) {
                const AsiV2TensorEntry &src_t = cart.tensors[ti];
                write_buf(out, cart.weights_data + src_t.data_offset, (size_t)src_t.data_size, &crc);
                write_pad(out, align_up(src_t.data_size, ASI_WAFER_ALIGN) - src_t.data_size, &crc);
            }
        } else if (stype == ASI_SEC_GRAPH) {
            secs[si].size = graph_sec.size();
            write_buf(out, graph_sec.data(), graph_sec.size(), &crc);
        } else {
            secs[si].size = copy_secs[si]->size;
            write_buf(out, cart.base + copy_secs[si]->offset, (size_t)copy_secs[si]->size, &crc);
        }

        secs[si].checksum = crc;
        uint64_t next_align = ASI_V2_PAGE_SIZE;
        if (si + 1u < n_sec) {
            uint32_t nt = (si + 1u < copy_secs.size()) ? copy_secs[si + 1u]->type : ASI_SEC_GRAPH;
            if (nt == ASI_SEC_WEIGHTS || nt == ASI_SEC_SIEVE_SKETCH) next_align = ASI_WAFER_ALIGN;
        }
        uint64_t end_off = file_off + secs[si].size;
        uint64_t next_off = align_up(end_off, next_align);
        write_pad(out, next_off - end_off, nullptr);
        file_off = next_off;
    }

    hdr.total_size = file_off;
    fseeko(out, 0, SEEK_SET);
    write_buf(out, &hdr, sizeof(hdr), nullptr);
    write_buf(out, secs.data(), secs.size() * sizeof(AsiV2SectionEntry), nullptr);
    std::fclose(out);
    asi_v2_close(&cart);
    std::printf("Upgraded %s -> %s (%.2f MiB)\n", argv[1], argv[2], (double)file_off / (1024.0 * 1024.0));
    return 0;
}
