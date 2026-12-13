

































































































































































































                return 3;
            }
            pos++;
            next_tok = argmax_f32(logits, cfg.vocab_size);
        }
        double td1 = now_ms();
        double prefill_ms = t1 - t0;
        double decode_ms = td1 - td0;
        double prefill_tps = (double)p_len / (prefill_ms / 1000.0);
        double decode_tps = (double)n_gen / (decode_ms / 1000.0);
        double ms_per_tok = decode_ms / (double)n_gen;
        printf("RESULT mode=decode domain=%s p_len=%d n_gen=%u prefill_ms=%.3f prefill_tps=%.4f decode_ms=%.3f decode_tps=%.4f ms_per_tok=%.4f rss_mib=%.2f\n",
               domain, p_len, n_gen, prefill_ms, prefill_tps, decode_ms, decode_tps, ms_per_tok, peak_rss_mib());
        if (print_tokens) {
            printf("PROMPT_IDS");
            for (int pi = 0; pi < p_len; ++pi) printf("%s%d", pi ? "," : " ", prompt_ids[pi]);
            printf("\n");
            printf("TOKENS");
            for (uint32_t g = 0; g < n_gen; ++g) printf(" %d", gen_toks[g]);
            printf("\n");
        }
        free(gen_toks);
    } else if (strcmp(mode, "prefill") == 0) {
        double t0 = now_ms();
        if (lila_asi_eval_batch(sess, prompt_ids, (uint32_t)p_len, 0, logits) != 0) {
            fprintf(stderr, "eval_batch failed\n");
            return 3;
        }
        double t1 = now_ms();
        double prefill_ms = t1 - t0;
        double prefill_tps = (double)p_len / (prefill_ms / 1000.0);
        printf("RESULT mode=prefill p_len=%d threads=%u prefill_ms=%.3f prefill_tps=%.4f rss_mib=%.2f\n",
               p_len, n_threads, prefill_ms, prefill_tps, peak_rss_mib());
    } else if (strcmp(mode, "anchor") == 0) {
        if (p_len < 32) {
            p_len = build_prompt_tokens(tok, domain, 32, prompt_ids, 1024);
        }
        if (lila_asi_eval_batch(sess, prompt_ids, (uint32_t)p_len, 0, logits) != 0) {
            fprintf(stderr, "eval_batch failed\n");
            return 3;
        }
        /* Pick 4 candidate branch tokens */
        int32_t branch_toks[4];
        branch_toks[0] = argmax_f32(logits, cfg.vocab_size);
        branch_toks[1] = (branch_toks[0] + 1) % (int32_t)cfg.vocab_size;
        branch_toks[2] = (branch_toks[0] + 2) % (int32_t)cfg.vocab_size;
        branch_toks[3] = (branch_toks[0] + 3) % (int32_t)cfg.vocab_size;

        if (lila_asi_session_save_prefix(sess, (uint32_t)p_len) != 0) {
            fprintf(stderr, "save_prefix failed\n");
            return 3;
        }
        float *seq_logits = (float *)malloc((size_t)4u * cfg.vocab_size * sizeof(float));
        float *par_logits = (float *)malloc((size_t)4u * cfg.vocab_size * sizeof(float));
        if (!seq_logits || !par_logits) return 2;

        /* 4 sequential B=1 Anchor passes */
        double ts0 = now_ms();
        for (int b = 0; b < 4; ++b) {
            uint32_t restored = 0;
            if (lila_asi_session_restore_prefix(sess, &restored) != 0) {
                fprintf(stderr, "restore_prefix failed\n");
                return 3;
            }
            if (lila_asi_eval_token(sess, branch_toks[b], (uint32_t)p_len, seq_logits + (size_t)b * cfg.vocab_size) != 0) {
                fprintf(stderr, "seq eval_token failed\n");
                return 3;
            }
        }