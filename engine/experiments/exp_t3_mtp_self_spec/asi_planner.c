































































































































































































































































































































static const uint8_t *planner_resolve_weight(void *ctx, int32_t weight_idx)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    if (weight_idx < 0 || (uint32_t)weight_idx >= p->cart.n_tensors) return NULL;
    const AsiV2TensorEntry *t = &p->cart.tensors[weight_idx];
    uint64_t dsize_u64 = (uint64_t)t->data_size;
    __sync_fetch_and_add(&p->stats.quartz_lookups, 1ULL);
    __sync_fetch_and_add(&p->stats.quartz_total_bytes, dsize_u64);
    if (p->pinned_ptrs[weight_idx]) {
        __sync_fetch_and_add(&p->stats.quartz_hits, 1ULL);
        __sync_fetch_and_add(&p->stats.quartz_pinned_hit_bytes, dsize_u64);
        return p->pinned_ptrs[weight_idx];
    }

    uint64_t foff = p->weights_file_base + t->data_offset;
    size_t dsize = (size_t)t->data_size;

    /* Large tensor fallback (> 2 MiB slot): up to 4 concurrent pinned tensors per node */
    if (dsize + 2u * WAFER_OD_ALIGN > WAFER_RING_SLOT_SIZE) {
        pthread_mutex_lock(&p->io_mu);
        for (int s = 0; s < 4; ++s) {
            if (p->large_slots[s].widx == weight_idx && p->large_slots[s].buf) {
                __sync_fetch_and_add(&p->stats.quartz_hits, 1ULL);
                __sync_fetch_and_add(&p->stats.quartz_ring_hit_bytes, dsize_u64);
                p->large_slots[s].pin_count++;
                p->large_slots[s].lru_tick = ++p->ring_tick;
                uint64_t align_off = foff & ~((uint64_t)WAFER_OD_ALIGN - 1ULL);
                const uint8_t *res = p->large_slots[s].buf + (size_t)(foff - align_off);
                pthread_mutex_unlock(&p->io_mu);
                return res;
            }
        }
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int s = 0; s < 4; ++s) {
            if (p->large_slots[s].pin_count > 0) continue;
            if (p->large_slots[s].widx < 0) { best = s; break; }
            if (p->large_slots[s].lru_tick < best_tick) {
                best_tick = p->large_slots[s].lru_tick;
                best = s;
            }
        }
        if (best < 0) {
            pthread_mutex_unlock(&p->io_mu);
            return NULL;
        }
        size_t need = dsize + 2u * WAFER_OD_ALIGN;
        if (need > p->large_slots[best].cap) {
            free(p->large_slots[best].buf);
            p->large_slots[best].buf = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, need);
            if (!p->large_slots[best].buf) {
                p->large_slots[best].cap = 0;
                p->large_slots[best].widx = -1;
                pthread_mutex_unlock(&p->io_mu);
                return NULL;
            }
            p->large_slots[best].cap = need;
        }
        p->large_slots[best].widx = weight_idx;
        p->large_slots[best].pin_count = 1;









































































































































































































































































































































        p->direct_fd = open(asi_path, O_RDONLY | O_DIRECT);
        if (p->direct_fd < 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "O_DIRECT open failed on %s: %s", asi_path, strerror(errno));
            asi_planner_free(p);
            return NULL;
        }
        p->stats.o_direct_active = 1;

        /* Allocate Wafer-Stream <= 32 MiB ring buffer */
        for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) {
            p->ring[i].buf = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, WAFER_RING_SLOT_SIZE);
            p->ring[i].buf_cap = WAFER_RING_SLOT_SIZE;
            if (!p->ring[i].buf) { asi_planner_free(p); return NULL; }
        }
        p->stats.wafer_ring_bytes = (uint64_t)WAFER_RING_SLOTS * WAFER_RING_SLOT_SIZE;

        /* Quartz Runner: pin hot tensors up to remaining RAM budget */
        uint64_t quartz_budget = (threshold_70 > p->stats.wafer_ring_bytes + 32ULL * 1024ULL * 1024ULL)
            ? (threshold_70 - p->stats.wafer_ring_bytes - 32ULL * 1024ULL * 1024ULL)
            : (threshold_70 / 2ULL);

        p->pinned_ptrs = (uint8_t **)calloc(p->cart.n_tensors, sizeof(uint8_t *));
        uint64_t pinned_bytes = 0;
        uint32_t pinned_cnt = 0;

        /* Pass 1: Pin all 1D / small tensors (<= 512 KiB, norms, conv1d, routers, biases) */
        uint8_t *od_stage = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, 2u * 1024u * 1024u);
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            const AsiV2TensorEntry *t = &p->cart.tensors[i];
            if (t->data_size <= 512ULL * 1024ULL && pinned_bytes + t->data_size <= quartz_budget) {
                uint8_t *buf = (uint8_t *)planner_aligned_alloc(64, (size_t)t->data_size);
                const uint8_t *rd = odirect_read_aligned(p, od_stage, 2u * 1024u * 1024u,
                                                         p->weights_file_base + t->data_offset, (size_t)t->data_size);
                if (buf && rd) {
                    memcpy(buf, rd, (size_t)t->data_size);
                    p->pinned_ptrs[i] = buf;
                    pinned_bytes += t->data_size;
                    pinned_cnt++;
                } else {
                    free(buf);
                }
            }
        }
        free(od_stage);

        /* Pass 2: Pin remaining non-embedding tensors up to quartz_budget */
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            if (p->pinned_ptrs[i]) continue;
            const AsiV2TensorEntry *t = &p->cart.tensors[i];
            if (strcmp(t->name, "token_embd.weight") == 0) {
                p->embed_tensor_idx = (int32_t)i;
























        p->stats.n_tensors_cold = p->cart.n_tensors - pinned_cnt;
        p->stats.recommended_batch = force_batch > 0 ? force_batch : 2u;

        /* Start async QD=16 Wafer-Stream worker */
        if (pthread_create(&p->io_thread, NULL, wafer_io_worker, p) == 0) {
            p->io_thread_started = 1;
        }
    }

    AsiVmWeightProvider prov;
    memset(&prov, 0, sizeof(prov));
    prov.provider_ctx = p;
    prov.resolve_weight = planner_resolve_weight;
    if (p->mmap_stream) {
        prov.prefetch_node = mmap_prefetch_node;
        prov.release_weight = mmap_release_weight;
    } else if (p->stats.mode == ASI_PLAN_LARGER_THAN_RAM) {
        prov.resolve_embed_row = planner_resolve_embed_row;
        prov.prefetch_node = planner_prefetch_node;
        prov.release_weight = planner_release_weight;
    }

    uint32_t max_b = p->stats.recommended_batch > 4u ? p->stats.recommended_batch : 4u;
    p->vm = asi_graph_vm_create(&p->cart, max_ctx, max_b, n_threads, &prov, err_buf, err_cap);
    if (!p->vm) {
        asi_planner_free(p);
        return NULL;
    }
    p->stats.file_size_bytes = (uint64_t)p->cart.file_size;
    p->stats.active_bytes_per_token = total_w;

    return p;
}

void asi_planner_free(AsiPlanner *p)
{