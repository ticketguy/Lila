#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#include "lila_asi.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    double vm_rss_mib;
    double peak_rss_mib;
    double vm_size_mib;
    int    threads;
    long   majflt;
    long   minflt;
    double disk_read_mib;
    double rchar_mib;
    double cpu_time_ms;
} ProcStats;

static void read_proc_stats(ProcStats *ps) {
    memset(ps, 0, sizeof(*ps));
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long v;
        int ti;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "VmRSS: %lu kB", &v) == 1) ps->vm_rss_mib = (double)v / 1024.0;
            else if (sscanf(line, "VmHWM: %lu kB", &v) == 1) ps->peak_rss_mib = (double)v / 1024.0;
            else if (sscanf(line, "VmSize: %lu kB", &v) == 1) ps->vm_size_mib = (double)v / 1024.0;
            else if (sscanf(line, "Threads: %d", &ti) == 1) ps->threads = ti;
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        ps->majflt = ru.ru_majflt;
        ps->minflt = ru.ru_minflt;
        ps->cpu_time_ms = ((double)ru.ru_utime.tv_sec + (double)ru.ru_stime.tv_sec) * 1000.0
                        + ((double)ru.ru_utime.tv_usec + (double)ru.ru_stime.tv_usec) * 1e-3;
        if (ps->peak_rss_mib <= 0.0) ps->peak_rss_mib = (double)ru.ru_maxrss / 1024.0;
    }
    FILE *fio = fopen("/proc/self/io", "r");
    if (fio) {
        char line[256];
        unsigned long long b;
        while (fgets(line, sizeof(line), fio)) {
            if (sscanf(line, "read_bytes: %llu", &b) == 1) ps->disk_read_mib = (double)b / (1024.0 * 1024.0);
            else if (sscanf(line, "rchar: %llu", &b) == 1) ps->rchar_mib = (double)b / (1024.0 * 1024.0);
        }
        fclose(fio);
    }
}

static void print_json_str(const char *s, size_t len) {
    putchar('"');
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') fputs("\\\"", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\b') fputs("\\b", stdout);
        else if (c == '\f') fputs("\\f", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar((int)c);
    }
    putchar('"');
}

typedef struct {
    int32_t id;
    float   logit;
} TopCand;

static void analyze_logits(const float *logits,
                           uint32_t vocab,
                           TopCand top50[50],
                           float probs50[50],
                           double *out_entropy,
                           double *out_margin) {
    for (int k = 0; k < 50; ++k) {
        top50[k].id = -1;
        top50[k].logit = -1e30f;
    }
    float max_l = -1e30f;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (v > max_l) max_l = v;
        if (v > top50[49].logit) {
            int pos = 49;
            while (pos > 0 && v > top50[pos - 1].logit) {
                top50[pos] = top50[pos - 1];
                pos--;
            }
            top50[pos].id = (int32_t)i;
            top50[pos].logit = v;
        }
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (isfinite(v) && v > max_l - 30.0f) {
            sum_exp += exp((double)(v - max_l));
        }
    }
    if (sum_exp <= 0.0) sum_exp = 1.0;

    double ent = 0.0;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (isfinite(v) && v > max_l - 30.0f) {
            double p = exp((double)(v - max_l)) / sum_exp;
            if (p > 1e-12) ent -= p * log(p);
        }
    }
    *out_entropy = ent;
    *out_margin = (top50[0].id >= 0 && top50[1].id >= 0) ? (double)(top50[0].logit - top50[1].logit) : 0.0;
    for (int k = 0; k < 50; ++k) {
        probs50[k] = (top50[k].id >= 0) ? (float)(exp((double)(top50[k].logit - max_l)) / sum_exp) : 0.0f;
    }
}

static void state_sizes_mib(const AsiV2ModelConfig *cfg, uint32_t ctx_len, double *dn_mib, double *kv_mib) {
    uint32_t n_fa = 0, n_dn = 0;
    if (cfg->full_attention_interval > 0) {
        for (uint32_t l = 0; l < cfg->n_layers; ++l) {
            if (((l + 1u) % cfg->full_attention_interval) == 0u) n_fa++;
            else n_dn++;
        }
    } else {
        n_fa = cfg->n_layers;
    }
    double dn_bytes = (double)n_dn * (double)cfg->ssm_time_step_rank * (double)cfg->ssm_state_size *
                      (double)(cfg->ssm_inner_size / (cfg->ssm_time_step_rank ? cfg->ssm_time_step_rank : 1u)) * 4.0;
    double kv_bytes = (double)n_fa * 2.0 * (double)cfg->n_kv_heads * (double)cfg->head_dim * 2.0 * (double)ctx_len;
    *dn_mib = dn_bytes / (1024.0 * 1024.0);
    *kv_mib = kv_bytes / (1024.0 * 1024.0);
}

static int run_verify_sieve(LilaAsiModel *model,
                            const AsiV2ModelConfig *cfg,
                            LilaAsiTokenizer *tok,
                            const int32_t *prompt_ids,
                            int32_t n_prompt,
                            int max_tokens,
                            int threads,
                            const char *sieve_mode) {
    char err[512] = {0};

    /* Create Sieve session */
    setenv("LILA_ASI_MODE", sieve_mode, 1);
    setenv("LILA_ASI_SPECULATIVE", "0", 1);
    setenv("LILA_ASI_SPEC_GATE", "0", 1);
    setenv("LILA_ASI_LMHEAD_MODE", (strcmp(sieve_mode, "balanced") == 0) ? "2bit1024" : "1bit1024", 1);
    setenv("LILA_ASI_LMHEAD_K", (strcmp(sieve_mode, "balanced") == 0) ? "1024" : "2048", 1);
    LilaAsiSession *s_sieve = lila_asi_session_create(model, 1024, (uint32_t)threads, err, sizeof(err));

    /* Create Exact session */
    setenv("LILA_ASI_MODE", "exact", 1);
    setenv("LILA_ASI_LMHEAD_MODE", "off", 1);
    LilaAsiSession *s_exact = lila_asi_session_create(model, 1024, (uint32_t)threads, err, sizeof(err));

    if (!s_sieve || !s_exact) {
        printf("{\"type\":\"error\",\"msg\":\"verify_sieve session init failed\"}\n");
        fflush(stdout);
        if (s_sieve) lila_asi_session_free(s_sieve);
        if (s_exact) lila_asi_session_free(s_exact);
        return 1;
    }

    float *log_s = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
    float *log_e = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
    if (!log_s || !log_e) return 1;

    lila_asi_eval_batch(s_sieve, prompt_ids, (uint32_t)n_prompt, 0, log_s);
    lila_asi_eval_batch(s_exact, prompt_ids, (uint32_t)n_prompt, 0, log_e);

    uint32_t pos = (uint32_t)n_prompt;
    int32_t eos_id = lila_asi_tok_eos_id(tok);

    for (int step = 0; step < max_tokens; ++step) {
        TopCand ts[50], te[50];
        float ps[50], pe[50];
        double es = 0, ee = 0, ms_m = 0, me_m = 0;
        analyze_logits(log_s, cfg->vocab_size, ts, ps, &es, &ms_m);
        analyze_logits(log_e, cfg->vocab_size, te, pe, &ee, &me_m);

        int32_t id_s = ts[0].id;
        int32_t id_e = te[0].id;
        int top1_match = (id_s == id_e) ? 1 : 0;

        /* Check if exact Top-1 / Top-5 / Top-10 were retained in Sieve's scored Top-50 (or finite logits) */
        int rec1 = (isfinite(log_s[id_e]) && log_s[id_e] > -1e20f) ? 1 : 0;
        int rec5 = 0, rec10 = 0;
        for (int k = 0; k < 5; ++k) if (te[k].id >= 0 && isfinite(log_s[te[k].id]) && log_s[te[k].id] > -1e20f) rec5++;
        for (int k = 0; k < 10; ++k) if (te[k].id >= 0 && isfinite(log_s[te[k].id]) && log_s[te[k].id] > -1e20f) rec10++;

        double max_logit_err = 0.0;
        double kl = 0.0;
        for (int k = 0; k < 50; ++k) {
            int32_t id = te[k].id;
            if (id < 0) continue;
            if (isfinite(log_s[id]) && log_s[id] > -1e20f) {
                double diff = fabs((double)log_e[id] - (double)log_s[id]);
                if (diff > max_logit_err) max_logit_err = diff;
            }
            double p_e = (double)pe[k];
            double p_s = 1e-9;
            for (int j = 0; j < 50; ++j) if (ts[j].id == id) { p_s = fmax((double)ps[j], 1e-9); break; }
            if (p_e > 1e-9) kl += p_e * log(p_e / p_s);
        }

        char txt_s[128], txt_e[128];
        int32_t ls = lila_asi_tok_decode(tok, &id_s, 1, txt_s, sizeof(txt_s) - 1);
        int32_t le = lila_asi_tok_decode(tok, &id_e, 1, txt_e, sizeof(txt_e) - 1);
        if (ls < 0) ls = 0;
        if (le < 0) le = 0;
        txt_s[ls] = '\0'; txt_e[le] = '\0';

        double t_s0 = now_ms();
        int rc_s = (step + 1 < max_tokens) ? lila_asi_eval_token(s_sieve, id_e, pos, log_s) : 0;
        double dt_s = (step + 1 < max_tokens) ? (now_ms() - t_s0) : 0.0;

        double t_e0 = now_ms();
        int rc_e = (step + 1 < max_tokens) ? lila_asi_eval_token(s_exact, id_e, pos, log_e) : 0;
        double dt_e = (step + 1 < max_tokens) ? (now_ms() - t_e0) : 0.0;

        printf("{\"type\":\"sieve_verify\",\"step\":%d,\"top1_match\":%d,\"recall1\":%d,"
               "\"recall5\":%.2f,\"recall10\":%.2f,\"kl_div\":%.5f,\"max_logit_err\":%.4f,"
               "\"sieve_ms\":%.2f,\"exact_ms\":%.2f,\"sieve_tok\":",
               step + 1, top1_match, rec1, (double)rec5 / 5.0, (double)rec10 / 10.0,
               kl, max_logit_err, dt_s, dt_e);
        print_json_str(txt_s, (size_t)ls);
        printf(",\"exact_tok\":");
        print_json_str(txt_e, (size_t)le);
        printf("}\n");
        fflush(stdout);

        if (id_e == eos_id || rc_s != 0 || rc_e != 0) break;
        pos++;
    }

    printf("{\"type\":\"done\",\"mode\":\"verify_sieve\"}\n");
    fflush(stdout);
    free(log_s);
    free(log_e);
    lila_asi_session_free(s_sieve);
    lila_asi_session_free(s_exact);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "Explain in two clear sentences how CPU caches speed up programs.";
    int max_tokens = 32;
    int threads = 2;
    const char *mode = "fast";
    int spec = 1;
    float temp = 0.0f;
    int chat_wrap = 1;
    int verify_sieve = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) spec = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0 && i + 1 < argc) chat_wrap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify-sieve") == 0) verify_sieve = 1;
    }
    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <path.asi> ...\n", argv[0]);
        return 2;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 256) max_tokens = 256;

    setenv("LILA_ASI_PROFILE", "1", 1);
    setenv("LILA_ASI_SPEC_STATS", "1", 1);
    setenv("LILA_ASI_LMHEAD_STATS", "1", 1);
    setenv("LILA_ASI_MODE", mode, 1);
    setenv("LILA_ASI_SPECULATIVE", spec ? "1" : "0", 1);
    setenv("LILA_ASI_SPEC_GATE", spec ? "1" : "0", 1);
    if (strcmp(mode, "exact") == 0) {
        setenv("LILA_ASI_LMHEAD_MODE", "off", 1);
    } else if (strcmp(mode, "balanced") == 0) {
        setenv("LILA_ASI_LMHEAD_MODE", "2bit1024", 1);
        setenv("LILA_ASI_LMHEAD_K", "1024", 1);
    } else {
        setenv("LILA_ASI_LMHEAD_MODE", "1bit1024", 1);
        setenv("LILA_ASI_LMHEAD_K", "2048", 1);
    }

    char err[512] = {0};
    double t_open0 = now_ms();
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    if (!model) {
        printf("{\"type\":\"error\",\"msg\":");
        print_json_str(err, strlen(err));
        printf("}\n");
        fflush(stdout);
        return 1;
    }
    double open_ms = now_ms() - t_open0;

    AsiV2ModelConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    lila_asi_model_info(model, &cfg);

    struct stat st;
    double file_mib = (stat(model_path, &st) == 0) ? (double)st.st_size / (1024.0 * 1024.0) : 0.0;
    char cpu_buf[256] = {0};
    lila_asi_cpu_info(cpu_buf, sizeof(cpu_buf));

    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    if (!tok) {
        printf("{\"type\":\"error\",\"msg\":\"tokenizer init failed\"}\n");
        fflush(stdout);
        lila_asi_close(model);
        return 1;
    }

    char *full_prompt = NULL;
    const char *enc_in = prompt;
    if (chat_wrap) {
        size_t plen = strlen(prompt) + 128;
        full_prompt = (char *)malloc(plen);
        snprintf(full_prompt, plen, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        enc_in = full_prompt;
    }

    int32_t prompt_ids[512];
    double t_tok0 = now_ms();
    int32_t n_prompt = lila_asi_tok_encode(tok, enc_in, strlen(enc_in),
                                           chat_wrap ? LILA_ASI_TOK_ENCODE_SPECIALS : LILA_ASI_TOK_ENCODE_RAW,
                                           prompt_ids, 512);
    double tokenize_ms = now_ms() - t_tok0;
    if (full_prompt) free(full_prompt);
    if (n_prompt <= 0) {
        prompt_ids[0] = 1;
        n_prompt = 1;
    }

    printf("{\"type\":\"meta\",\"n_layers\":%u,\"hidden\":%u,\"inter\":%u,\"vocab\":%u,"
           "\"full_attn_interval\":%u,\"file_mib\":%.2f,\"open_ms\":%.2f,\"mode\":\"%s\","
           "\"spec\":%d,\"threads\":%d,\"sieve\":%d,\"max_ctx\":1024,\"cpu\":",
           cfg.n_layers, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size,
           cfg.full_attention_interval, file_mib, open_ms, mode, spec, threads,
           (strcmp(mode, "exact") != 0) ? 1 : 0);
    print_json_str(cpu_buf, strlen(cpu_buf));
    printf("}\n");
    fflush(stdout);

    printf("{\"type\":\"tokens\",\"tokenize_ms\":%.3f,\"n_prompt\":%d,\"ids\":[", tokenize_ms, n_prompt);
    for (int i = 0; i < n_prompt; ++i) printf("%s%d", i ? "," : "", prompt_ids[i]);
    printf("],\"pieces\":[");
    for (int i = 0; i < n_prompt; ++i) {
        char piece[256];
        int32_t plen = lila_asi_tok_decode(tok, &prompt_ids[i], 1, piece, sizeof(piece) - 1);
        if (plen < 0) plen = 0;
        piece[plen] = '\0';
        if (i) putchar(',');
        print_json_str(piece, (size_t)plen);
    }
    printf("]}\n");
    fflush(stdout);

    if (verify_sieve) {
        int vrc = run_verify_sieve(model, &cfg, tok, prompt_ids, n_prompt, max_tokens, threads,
                                   (strcmp(mode, "balanced") == 0) ? "balanced" : "fast");
        lila_asi_tok_free(tok);
        lila_asi_close(model);
        return vrc;
    }

    LilaAsiSession *sess = lila_asi_session_create(model, 1024, (uint32_t)threads, err, sizeof(err));
    if (!sess) {
        printf("{\"type\":\"error\",\"msg\":");
        print_json_str(err, strlen(err));
        printf("}\n");
        fflush(stdout);
        lila_asi_tok_free(tok);
        lila_asi_close(model);
        return 1;
    }

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    if (!logits) return 1;

    ProcStats ps0, ps1;
    read_proc_stats(&ps0);
    double t_pf0 = now_ms();
    int rc = lila_asi_eval_batch(sess, prompt_ids, (uint32_t)n_prompt, 0, logits);
    double t_pf1 = now_ms();
    read_proc_stats(&ps1);
    double prefill_ms = t_pf1 - t_pf0;
    double ttft_ms = tokenize_ms + prefill_ms;
    double prefill_tps = (prefill_ms > 0.0) ? ((double)n_prompt / (prefill_ms / 1000.0)) : 0.0;
    double dn_mib = 0.0, kv_mib = 0.0;
    state_sizes_mib(&cfg, (uint32_t)n_prompt, &dn_mib, &kv_mib);

    printf("{\"type\":\"prefill\",\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"ttft_ms\":%.2f,"
           "\"vm_rss_mib\":%.1f,\"rss_mib\":%.1f,\"vm_size_mib\":%.1f,\"threads\":%d,"
           "\"majflt\":%ld,\"minflt\":%ld,\"disk_read_mib\":%.2f,\"dn_state_mib\":%.3f,\"kv_state_mib\":%.3f}\n",
           prefill_ms, prefill_tps, ttft_ms, ps1.vm_rss_mib, ps1.peak_rss_mib, ps1.vm_size_mib,
           ps1.threads, ps1.majflt, ps1.minflt, ps1.disk_read_mib, dn_mib, kv_mib);
    fflush(stdout);

    if (rc != 0) {
        printf("{\"type\":\"error\",\"msg\":\"prefill eval failed\"}\n");
        fflush(stdout);
        free(logits);
        lila_asi_tok_free(tok);
        lila_asi_session_free(sess);
        lila_asi_close(model);
        return 1;
    }

    uint64_t rng = 42ULL;
    int32_t eos_id = lila_asi_tok_eos_id(tok);
    uint32_t pos = (uint32_t)n_prompt;
    double decode_start_ms = now_ms();
    int generated = 0;
    const char *stop_reason = "max_tokens";

    int32_t next_id = lila_asi_sample(logits, cfg.vocab_size, temp, 40, 0.95f, &rng);
    for (int step = 0; step < max_tokens; ++step) {
        if (next_id == eos_id) {
            stop_reason = "eos";
            break;
        }
        char piece[256];
        int32_t plen = lila_asi_tok_decode(tok, &next_id, 1, piece, sizeof(piece) - 1);
        if (plen < 0) plen = 0;
        piece[plen] = '\0';

        TopCand top50[50];
        float probs50[50];
        double entropy = 0.0, margin = 0.0;
        analyze_logits(logits, cfg.vocab_size, top50, probs50, &entropy, &margin);

        ProcStats p_before, p_after;
        read_proc_stats(&p_before);
        double t_step0 = now_ms();
        int32_t cur_id = next_id;
        int next_rc = 0;
        double tok_ms = (step == 0) ? prefill_ms : 0.0;
        if (step + 1 < max_tokens) {
            next_rc = lila_asi_eval_token(sess, cur_id, pos, logits);
            tok_ms = now_ms() - t_step0;
        }
        read_proc_stats(&p_after);
        double cpu_pct = (tok_ms > 0.01) ? ((p_after.cpu_time_ms - p_before.cpu_time_ms) / tok_ms) * 100.0 : 0.0;
        if (cpu_pct < 0.0) cpu_pct = 0.0;

        generated++;
        double elapsed_decode_ms = now_ms() - decode_start_ms;
        double tps_inst = (tok_ms > 0.0) ? (1000.0 / tok_ms) : 0.0;
        double tps_avg = (elapsed_decode_ms > 0.0) ? ((double)generated / (elapsed_decode_ms / 1000.0)) : 0.0;
        state_sizes_mib(&cfg, pos + 1u, &dn_mib, &kv_mib);

        printf("{\"type\":\"token\",\"idx\":%d,\"id\":%d,\"text\":", generated, cur_id);
        print_json_str(piece, (size_t)plen);
        printf(",\"tok_ms\":%.2f,\"tps_inst\":%.2f,\"tps_avg\":%.2f,\"elapsed_ms\":%.2f,"
               "\"vm_rss_mib\":%.1f,\"rss_mib\":%.1f,\"vm_size_mib\":%.1f,\"threads\":%d,"
               "\"majflt\":%ld,\"minflt\":%ld,\"disk_read_mib\":%.2f,\"cpu_pct\":%.1f,"
               "\"entropy\":%.4f,\"margin\":%.4f,\"dn_state_mib\":%.3f,\"kv_state_mib\":%.3f,\"top50\":[",
               tok_ms, tps_inst, tps_avg, ttft_ms + elapsed_decode_ms,
               p_after.vm_rss_mib, p_after.peak_rss_mib, p_after.vm_size_mib, p_after.threads,
               p_after.majflt, p_after.minflt, p_after.disk_read_mib, cpu_pct,
               entropy, margin, dn_mib, kv_mib);
        for (int k = 0; k < 50; ++k) {
            char tp[128];
            int32_t tlen = (top50[k].id >= 0)
                ? lila_asi_tok_decode(tok, &top50[k].id, 1, tp, sizeof(tp) - 1)
                : 0;
            if (tlen < 0) tlen = 0;
            tp[tlen] = '\0';
            printf("%s{\"id\":%d,\"prob\":%.5f,\"logit\":%.3f,\"text\":",
                   k ? "," : "", top50[k].id, probs50[k], top50[k].logit);
            print_json_str(tp, (size_t)tlen);
            putchar('}');
        }
        printf("]}\n");
        fflush(stdout);

        if (next_rc != 0) {
            stop_reason = "eval_error";
            break;
        }
        pos++;
        if (step + 1 < max_tokens) {
            next_id = lila_asi_sample(logits, cfg.vocab_size, temp, 40, 0.95f, &rng);
        }
    }

    double decode_ms = now_ms() - decode_start_ms;
    double decode_tps = (decode_ms > 0.0 && generated > 0) ? ((double)generated / (decode_ms / 1000.0)) : 0.0;
    ProcStats pf;
    read_proc_stats(&pf);

    printf("{\"type\":\"done\",\"n_gen\":%d,\"decode_ms\":%.2f,\"total_ms\":%.2f,"
           "\"decode_tps\":%.2f,\"ttft_ms\":%.2f,\"vm_rss_mib\":%.1f,\"rss_mib\":%.1f,"
           "\"vm_size_mib\":%.1f,\"majflt\":%ld,\"minflt\":%ld,\"disk_read_mib\":%.2f,\"stop_reason\":\"%s\"}\n",
           generated, decode_ms, ttft_ms + decode_ms, decode_tps, ttft_ms,
           pf.vm_rss_mib, pf.peak_rss_mib, pf.vm_size_mib, pf.majflt, pf.minflt, pf.disk_read_mib, stop_reason);
    fflush(stdout);

    free(logits);
    lila_asi_tok_free(tok);
    lila_asi_session_free(sess);
    lila_asi_close(model);
    return 0;
}
