



















































































































































































































































































































































static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q4k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw, block, 2);
    std::memcpy(&dmin_raw, block + 2, 2);
    float d = fp16_to_fp32(d_raw);
    float mn = fp16_to_fp32(dmin_raw);
    const uint8_t *sc_p = block + 4;
    const uint8_t *qs = block + 16;
    int is = 0;
    float *y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, sc_p, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, sc_p, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (qs[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (qs[l] >> 4) - m2;
        qs += 32;
        is += 2;
    }
}

static void dequant_q5k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw, block, 2);
    std::memcpy(&dmin_raw, block + 2, 2);
    float d = fp16_to_fp32(d_raw);
    float mn = fp16_to_fp32(dmin_raw);
    const uint8_t *sc_p = block + 4;
    const uint8_t *qh = block + 16;
    const uint8_t *ql = block + 48;
    int is = 0;
    uint8_t u1 = 1u, u2 = 2u;
    float *y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, sc_p, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, sc_p, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

static void dequant_q6k_block(float *out, const uint8_t *block) {
    const uint8_t *ql = block;
    const uint8_t *qh = block + 128;
    const int8_t *sc = reinterpret_cast<const int8_t *>(block + 192);
    uint16_t d_raw;
    std::memcpy(&d_raw, block + 208, 2);
    float d = fp16_to_fp32(d_raw);
    float *y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l >> 4;
            int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;






















































    if (qt == QUANT_BF16) {
        for (uint64_t i = 0; i < cols; ++i) {
            uint16_t b; std::memcpy(&b, src + i * 2u, 2);
            dst[i] = bf16_to_fp32(b);
        }
        return true;
    }
    if (qt == QUANT_Q4_0) {
        uint64_t nb = (cols + 31u) / 32u;
        float tmp[32];
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * 18u;
            uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
            float d = fp16_to_fp32(d_raw);
            for (int j = 0; j < 16; ++j) {
                tmp[j] = d * (float)((int)(blk[2 + j] & 0x0F) - 8);
                tmp[j + 16] = d * (float)((int)(blk[2 + j] >> 4) - 8);
            }
            uint64_t base = b * 32u;
            uint64_t n = std::min<uint64_t>(32u, cols - base);
            std::memcpy(dst + base, tmp, n * sizeof(float));
        }
        return true;
    }
    if (qt == QUANT_Q8_0) {
        uint64_t nb = (cols + 31u) / 32u;
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * 34u;
            uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
            float d = fp16_to_fp32(d_raw);
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            uint64_t base = b * 32u;
            uint64_t n = std::min<uint64_t>(32u, cols - base);
            for (uint64_t j = 0; j < n; ++j) dst[base + j] = d * (float)qs[j];
        }
        return true;
    }
    if (qt == QUANT_Q4_K || qt == QUANT_Q5_K || qt == QUANT_Q6_K) {
        uint64_t blk_sz = (qt == QUANT_Q4_K) ? 144u : ((qt == QUANT_Q5_K) ? 176u : 210u);
        uint64_t nb = (cols + 255u) / 256u;
        float tmp[256];
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * blk_sz;
            if (qt == QUANT_Q4_K) dequant_q4k_block(tmp, blk);
            else if (qt == QUANT_Q5_K) dequant_q5k_block(tmp, blk);
            else dequant_q6k_block(tmp, blk);
            uint64_t base = b * 256u;
            uint64_t n = std::min<uint64_t>(256u, cols - base);
            std::memcpy(dst + base, tmp, n * sizeof(float));
        }
        return true;
    }
    return false;
}

static void quant_row_f16(const float *src, uint8_t *dst, uint64_t cols) {
    for (uint64_t i = 0; i < cols; ++i) {
        uint16_t h = fp32_to_fp16(src[i]);
        std::memcpy(dst + i * 2u, &h, 2);
    }
}













































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































































        n.op_code = op;
        n.flags = 0u;
        for (int k = 0; k < 4; ++k) {
            n.in_slots[k] = -1;
            n.out_slots[k] = -1;
            n.weight_idx[k] = -1;
        }
        return n;
    };

    constexpr int32_t SLOT_TOK = 0;
    constexpr int32_t SLOT_X = 1;
    constexpr int32_t SLOT_NORM = 2;
    constexpr int32_t SLOT_Q = 3;
    constexpr int32_t SLOT_K = 4;
    constexpr int32_t SLOT_V = 5;
    constexpr int32_t SLOT_BETA = 6;
    constexpr int32_t SLOT_ATTN_OUT = 7;
    constexpr int32_t SLOT_PROJ_OUT = 8;
    constexpr int32_t SLOT_FFN_GATE = 9;
    constexpr int32_t SLOT_FFN_UP = 10;
    constexpr int32_t SLOT_ROUTER_IDS = 11;
    constexpr int32_t SLOT_ROUTER_W = 12;
    constexpr int32_t SLOT_LOGITS = 13;
    constexpr uint32_t N_SLOTS = 14;

    std::vector<AsiGraphV2Node> nodes;
    nodes.reserve((size_t)plan.cfg.n_layers * 10u + 4u);

    const float eps = plan.cfg.rms_norm_eps;
    const uint32_t H = plan.cfg.hidden_size;

    int32_t w_emb = find_t("token_embd.weight");
    if (w_emb >= 0) {
        AsiGraphV2Node n = make_node(ASI_V2_OP_EMBED_LOOKUP);
        n.in_slots[0] = SLOT_TOK;
        n.out_slots[0] = SLOT_X;
        n.weight_idx[0] = w_emb;
        n.f_params[0] = plan.cfg.embed_scale;
        nodes.push_back(n);
    }

    for (uint32_t i = 0; i < plan.cfg.n_layers; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        int32_t w_anorm = find_t(p + "attn_norm.weight");

        /* Recurrent / SSM branch (purely tensor-driven) */
        int32_t w_conv = find_t(p + "ssm_conv1d.weight");
        int32_t w_a = find_t(p + "ssm_a");
        if (w_conv >= 0 && w_a >= 0) {
            int32_t w_qkv = find_t(p + "attn_qkv.weight");
            int32_t w_gate = find_t(p + "attn_gate.weight");
            int32_t w_alpha = find_t(p + "ssm_alpha.weight");
            int32_t w_beta = find_t(p + "ssm_beta.weight");
            int32_t w_dt = find_t(p + "ssm_dt.bias");
            int32_t w_snorm = find_t(p + "ssm_norm.weight");
            int32_t w_sout = find_t(p + "ssm_out.weight");

            int32_t in_s = SLOT_X;
            if (w_anorm >= 0) {
                AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_anorm;
                rn.f_params[0] = eps;
                nodes.push_back(rn);
                in_s = SLOT_NORM;
            }

            {
                AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
                mv.in_slots[0] = in_s;
                mv.out_slots[0] = SLOT_Q;
                mv.out_slots[1] = SLOT_K;
                mv.out_slots[2] = SLOT_V;
                mv.out_slots[3] = SLOT_BETA;
                mv.weight_idx[0] = w_qkv;
                mv.weight_idx[1] = w_gate;
                mv.weight_idx[2] = w_alpha;
                mv.weight_idx[3] = w_beta;
                mv.i_params[0] = 4;
                nodes.push_back(mv);
            }

            uint32_t qkv_dim = (uint32_t)plan.tensors[(size_t)w_conv].rows;
            uint32_t k_conv = plan.cfg.ssm_conv_kernel > 0 ? plan.cfg.ssm_conv_kernel : (uint32_t)plan.tensors[(size_t)w_conv].cols;
            {
                AsiGraphV2Node cv = make_node(ASI_V2_OP_CONV1D_STATE);
                cv.in_slots[0] = SLOT_Q;
                cv.out_slots[0] = SLOT_Q;
                cv.weight_idx[0] = w_conv;
                cv.i_params[0] = (int32_t)i;
                cv.i_params[1] = (int32_t)qkv_dim;
                cv.i_params[2] = (int32_t)k_conv;
                nodes.push_back(cv);
            }

            uint32_t ssm_groups = plan.cfg.ssm_group_count;
            uint32_t ssm_state = plan.cfg.ssm_state_size;
            uint32_t ssm_inner = plan.cfg.ssm_inner_size;
            uint32_t v_dim = (ssm_groups > 0) ? (ssm_inner / ssm_groups) : 0u;
            {
                AsiGraphV2Node dn = make_node(ASI_V2_OP_DELTANET_STEP);
                dn.in_slots[0] = SLOT_Q;
                dn.in_slots[1] = SLOT_K;
                dn.in_slots[2] = SLOT_V;
                dn.in_slots[3] = SLOT_BETA;
                dn.out_slots[0] = SLOT_ATTN_OUT;
                dn.weight_idx[0] = w_a;
                dn.weight_idx[1] = w_dt;
                dn.weight_idx[2] = w_snorm;
                dn.i_params[0] = (int32_t)i;
                dn.i_params[1] = (int32_t)ssm_groups;
                dn.i_params[2] = (int32_t)ssm_state;
                dn.i_params[3] = (int32_t)v_dim;
                dn.i_params[4] = (int32_t)ssm_inner;
                dn.i_params[5] = (int32_t)qkv_dim;
                dn.f_params[0] = eps;
                nodes.push_back(dn);
            }

            if (w_sout >= 0) {
                AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
                mo.in_slots[0] = SLOT_ATTN_OUT;
                mo.out_slots[0] = SLOT_PROJ_OUT;
                mo.weight_idx[0] = w_sout;
                mo.i_params[0] = 1;
                nodes.push_back(mo);

                AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes.push_back(ar);
            }
        } else {
            /* Standard Attention branch (purely tensor-driven) */
            int32_t w_q = find_t(p + "attn_q.weight");
            int32_t w_k = find_t(p + "attn_k.weight");
            int32_t w_v = find_t(p + "attn_v.weight");
            int32_t w_o = find_t(p + "attn_output.weight");
            if (w_q >= 0 && w_k >= 0 && w_v >= 0) {
                AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
                mv.flags = (w_anorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u;
                mv.in_slots[0] = SLOT_X;
                mv.out_slots[0] = SLOT_Q;
                mv.out_slots[1] = SLOT_K;
                mv.out_slots[2] = SLOT_V;
                mv.weight_idx[0] = w_q;
                mv.weight_idx[1] = w_k;
                mv.weight_idx[2] = w_v;
                mv.weight_idx[3] = w_anorm;
                mv.i_params[0] = 3;
                mv.f_params[0] = eps;
                nodes.push_back(mv);

                int32_t w_qn = find_t(p + "attn_q_norm.weight");
                int32_t w_kn = find_t(p + "attn_k_norm.weight");
                if (w_qn >= 0 && w_kn >= 0) {
                    AsiGraphV2Node qkn = make_node(ASI_V2_OP_QK_NORM);
                    qkn.in_slots[0] = SLOT_Q;
                    qkn.in_slots[1] = SLOT_K;
                    qkn.out_slots[0] = SLOT_Q;
                    qkn.out_slots[1] = SLOT_K;
                    qkn.weight_idx[0] = w_qn;
                    qkn.weight_idx[1] = w_kn;
                    qkn.i_params[0] = (int32_t)plan.cfg.n_heads;
                    qkn.i_params[1] = (int32_t)plan.cfg.n_kv_heads;
                    qkn.i_params[2] = (int32_t)plan.cfg.head_dim;
                    qkn.f_params[0] = eps;
                    nodes.push_back(qkn);
                }

                {
                    AsiGraphV2Node rp = make_node(ASI_V2_OP_ROPE_1D);
                    rp.in_slots[0] = SLOT_Q;
                    rp.in_slots[1] = SLOT_K;
                    rp.out_slots[0] = SLOT_Q;
                    rp.out_slots[1] = SLOT_K;
                    rp.i_params[0] = (int32_t)plan.cfg.n_heads;
                    rp.i_params[1] = (int32_t)plan.cfg.n_kv_heads;
                    rp.i_params[2] = (int32_t)plan.cfg.head_dim;
                    rp.i_params[3] = (int32_t)plan.cfg.rope_dim;
                    rp.f_params[0] = plan.cfg.rope_theta;
                    nodes.push_back(rp);
                }

                {
                    AsiGraphV2Node gqa = make_node(ASI_V2_OP_KV_GQA_ATTN);
                    gqa.in_slots[0] = SLOT_Q;
                    gqa.in_slots[1] = SLOT_K;
                    gqa.in_slots[2] = SLOT_V;
                    gqa.out_slots[0] = SLOT_ATTN_OUT;
                    gqa.i_params[0] = (int32_t)i;
                    gqa.i_params[1] = (int32_t)plan.cfg.n_heads;
                    gqa.i_params[2] = (int32_t)plan.cfg.n_kv_heads;
                    gqa.i_params[3] = (int32_t)plan.cfg.head_dim;
                    nodes.push_back(gqa);
                }

                if (w_o >= 0) {
                    AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
                    mo.in_slots[0] = SLOT_ATTN_OUT;
                    mo.out_slots[0] = SLOT_PROJ_OUT;
                    mo.weight_idx[0] = w_o;
                    mo.i_params[0] = 1;
                    nodes.push_back(mo);

                    AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                    ar.in_slots[0] = SLOT_X;
                    ar.in_slots[1] = SLOT_PROJ_OUT;
                    ar.out_slots[0] = SLOT_X;
                    ar.i_params[0] = (int32_t)H;
                    nodes.push_back(ar);
                }
            }
        }

        /* FFN / MoE branch (purely tensor-driven) */
        int32_t w_fnorm = find_t_any({p + "post_attention_norm.weight", p + "ffn_norm.weight"});
        int32_t w_router = find_t(p + "ffn_gate_inp.weight");
        if (w_router >= 0) {
            int32_t in_s = SLOT_X;
            if (w_fnorm >= 0) {
                AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_fnorm;
                rn.f_params[0] = eps;
                nodes.push_back(rn);
                in_s = SLOT_NORM;
            }
            uint32_t n_exp = (uint32_t)plan.tensors[(size_t)w_router].rows;
            AsiGraphV2Node rt = make_node(ASI_V2_OP_TOPK_ROUTER);
            rt.in_slots[0] = in_s;
            rt.out_slots[0] = SLOT_ROUTER_IDS;
            rt.out_slots[1] = SLOT_ROUTER_W;
            rt.weight_idx[0] = w_router;
            rt.i_params[0] = (int32_t)n_exp;
            rt.i_params[1] = 2;
            nodes.push_back(rt);

            AsiGraphV2Node md = make_node(ASI_V2_OP_MOE_DISPATCH);
            md.in_slots[0] = in_s;
            md.in_slots[1] = SLOT_ROUTER_IDS;
            md.in_slots[2] = SLOT_ROUTER_W;
            md.out_slots[0] = SLOT_PROJ_OUT;
            md.weight_idx[0] = find_t(p + "ffn_gate_exps.weight");
            md.weight_idx[1] = find_t(p + "ffn_up_exps.weight");
            md.weight_idx[2] = find_t(p + "ffn_down_exps.weight");
            md.i_params[0] = (int32_t)n_exp;
            md.i_params[1] = 2;
            md.i_params[2] = (int32_t)H;
            md.i_params[3] = (int32_t)plan.cfg.intermediate_size;
            nodes.push_back(md);

            AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
            ar.in_slots[0] = SLOT_X;
            ar.in_slots[1] = SLOT_PROJ_OUT;
            ar.out_slots[0] = SLOT_X;
            ar.i_params[0] = (int32_t)H;
            nodes.push_back(ar);
        } else {
            int32_t w_fg = find_t(p + "ffn_gate.weight");
            int32_t w_fu = find_t(p + "ffn_up.weight");
            int32_t w_fd = find_t(p + "ffn_down.weight");
            if (w_fg >= 0 && w_fu >= 0 && w_fd >= 0) {
                AsiGraphV2Node gu = make_node(ASI_V2_OP_MATVEC_FUSED);
                gu.flags = ASI_NODE_F_SILU_MUL | ((w_fnorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u);
                gu.in_slots[0] = SLOT_X;
                gu.out_slots[0] = SLOT_FFN_GATE;
                gu.out_slots[1] = SLOT_FFN_UP;
                gu.weight_idx[0] = w_fg;
                gu.weight_idx[1] = w_fu;
                gu.weight_idx[3] = w_fnorm;
                gu.i_params[0] = 2;
                gu.f_params[0] = eps;
                nodes.push_back(gu);

                AsiGraphV2Node dn = make_node(ASI_V2_OP_MATVEC_FUSED);
                dn.in_slots[0] = SLOT_FFN_GATE;
                dn.out_slots[0] = SLOT_PROJ_OUT;
                dn.weight_idx[0] = w_fd;
                dn.i_params[0] = 1;
                nodes.push_back(dn);

                AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes.push_back(ar);
            }
        }
    }

    int32_t w_onorm = find_t("output_norm.weight");
    if (w_onorm >= 0) {
        AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
        rn.in_slots[0] = SLOT_X;
        rn.out_slots[0] = SLOT_NORM;
        rn.weight_idx[0] = w_onorm;
        rn.f_params[0] = eps;
        nodes.push_back(rn);
    }
    int32_t w_lm = find_t_any({"output.weight", "token_embd.weight"});
    if (w_lm >= 0) {
        AsiGraphV2Node lm = make_node(ASI_V2_OP_SIEVE_LM_HEAD);
        lm.in_slots[0] = (w_onorm >= 0) ? SLOT_NORM : SLOT_X;
        lm.out_slots[0] = SLOT_LOGITS;
        lm.weight_idx[0] = w_lm;
        lm.i_params[0] = (int32_t)plan.cfg.vocab_size;
        lm.i_params[1] = (int32_t)H;
        nodes.push_back(lm);
    }

    AsiGraphV2Header gh{};
    std::memcpy(gh.magic, ASI_GRAPH_V2_MAGIC, 8);
    gh.format_version = ASI_GRAPH_V2_FORMAT_VERSION;
    gh.n_slots = N_SLOTS;
    gh.n_nodes = (uint32_t)nodes.size();
    gh.n_state_slots = plan.cfg.n_layers;
    gh.input_slot = SLOT_TOK;
    gh.output_slot = SLOT_LOGITS;
    gh.flags = (wafer_aligned_256k ? ASI_GRAPH_F_WAFER_ALIGNED_256K : 0u) |





















































































































































































































































            for (uint32_t ti = 0; ti < n_tensors; ++ti) {
                const auto &ts = plan.tensors[ti];
                if (ts.source_file != cur_src_file) {
                    if (in) std::fclose(in);
                    in = std::fopen(ts.source_file.c_str(), "rb");
                    if (!in) { std::fclose(out); err = "cannot open shard: " + ts.source_file; return false; }
                    cur_src_file = ts.source_file;
                }
                if (fseeko(in, (off_t)ts.data_offset, SEEK_SET) != 0) {
                    std::fclose(in); std::fclose(out); err = "seek failed on tensor " + ts.name; return false;
                }
                uint64_t src_rb = quant_row_bytes(ts.src_dtype, ts.cols);
                uint64_t dst_rb = quant_row_bytes(ts.dst_dtype, ts.cols);
                uint64_t max_chunk_rows = std::max<uint64_t>(1u, std::min<uint64_t>(512u, (16ULL * 1024ULL * 1024ULL) / std::max<uint64_t>(1u, ts.cols * 4u)));

                for (uint64_t r0 = 0; r0 < ts.rows; r0 += max_chunk_rows) {
                    uint64_t rc = std::min(max_chunk_rows, ts.rows - r0);
                    size_t sbytes = (size_t)(rc * src_rb);
                    src_buf.resize(sbytes);
                    if (!fread_exact(in, src_buf.data(), sbytes)) {
                        std::fclose(in); std::fclose(out); err = "short read on tensor " + ts.name; return false;
                    }
                    if (ts.src_dtype == ts.dst_dtype) {
                        if (!write_bytes(out, src_buf.data(), sbytes, &crc, &id_sha)) {
                            std::fclose(in); std::fclose(out); err = "write failed"; return false;
                        }
                    } else {
                        f32_buf.resize((size_t)(rc * ts.cols));
                        size_t dbytes = (size_t)(rc * dst_rb);
                        dst_buf.resize(dbytes);
                        bool dequant_ok = true;
                        #pragma omp parallel for schedule(static) if(rc >= 16)
                        for (uint64_t r = 0; r < rc; ++r) {
                            float *frow = f32_buf.data() + (size_t)(r * ts.cols);
                            if (!dequant_row_f32(ts.src_dtype, src_buf.data() + (size_t)(r * src_rb), frow, ts.cols)) {
                                #pragma omp atomic write
                                dequant_ok = false;
                                continue;
                            }
                            uint8_t *drow = dst_buf.data() + (size_t)(r * dst_rb);
                            if (ts.dst_dtype == QUANT_F32) std::memcpy(drow, frow, (size_t)(ts.cols * 4u));
                            else if (ts.dst_dtype == QUANT_F16) quant_row_f16(frow, drow, ts.cols);
                            else if (ts.dst_dtype == QUANT_Q8_0) quant_row_q8_0(frow, drow, ts.cols);
                            else if (ts.dst_dtype == QUANT_Q4_REPACK) quant_row_q4_repack(frow, drow, ts.cols);
                        }
                        if (!dequant_ok) {
                            std::fclose(in); std::fclose(out); err = "dequant failed on " + ts.name; return false;
                        }
                        if (!write_bytes(out, dst_buf.data(), dbytes, &crc, &id_sha)) {
                            std::fclose(in); std::fclose(out); err = "write failed"; return false;
                        }
                    }
                }
                uint64_t pad_t = align_up(ts.dst_nbytes, t_align) - ts.dst_nbytes;
                if (!write_zeros(out, pad_t, &crc, &id_sha)) {
                    if (in) std::fclose(in);
                    std::fclose(out); err = "tensor align pad write failed"; return false;
                }
            }
            if (in) std::fclose(in);
        } else if (stype == ASI_SEC_TOKENIZER) {
            secs[si].size = plan.tokenizer_json.size();
            if (!write_bytes(out, plan.tokenizer_json.data(), plan.tokenizer_json.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write TOKENIZER failed"; return false;
            }
        } else if (stype == ASI_SEC_CHAT_TEMPLATE) {
            secs[si].size = plan.chat_template.size();
            if (!write_bytes(out, plan.chat_template.data(), plan.chat_template.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write CHAT_TEMPLATE failed"; return false;
            }
        } else if (stype == ASI_SEC_METADATA) {
            secs[si].size = meta_json.size();
            if (!write_bytes(out, meta_json.data(), meta_json.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write METADATA failed"; return false;
            }
        } else if (stype == ASI_SEC_GRAPH) {
            secs[si].size = graph_sec.size();
            if (!write_bytes(out, graph_sec.data(), graph_sec.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write GRAPH failed"; return false;
            }
        } else if (stype == ASI_SEC_SIEVE_SKETCH) {
            uint64_t sieve_sz = 0;
            if (!stream_sieve_sketch_section(out, sieve_lm, sieve_norm, &sieve_sz, &crc, &id_sha, err)) {
                std::fclose(out); return false;
            }
            secs[si].size = sieve_sz;
        }

        secs[si].checksum = crc;
        uint64_t next_align = ASI_V2_PAGE_SIZE;
        if (si + 1u < n_sec && (sec_types[si + 1u] == ASI_SEC_WEIGHTS || sec_types[si + 1u] == ASI_SEC_SIEVE_SKETCH)) {
            next_align = std::max<uint64_t>(ASI_V2_PAGE_SIZE, t_align);
        }
        uint64_t end_off = file_off + secs[si].size;
        uint64_t next_off = align_up(end_off, next_align);