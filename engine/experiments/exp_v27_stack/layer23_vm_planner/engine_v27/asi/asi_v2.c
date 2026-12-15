





































































































































    {
        set_err(err_buf, err_cap, "invalid ASI magic");
        return -1;
    }
    if (out->header.version != ASI_V2_VERSION)
    {
        set_err(err_buf, err_cap, "unsupported ASI version (expected v2)");
        return -1;
    }
    if (out->header.total_size > size)
    {
        set_err(err_buf, err_cap, "truncated ASI v2 file");
        return -1;
    }
    if (out->header.n_sections == 0 || out->header.n_sections > 64)
    {
        set_err(err_buf, err_cap, "invalid section count");
        return -1;
    }

    uint64_t tbl_off = out->header.section_table_offset;
    uint64_t tbl_bytes = (uint64_t)out->header.n_sections * sizeof(AsiV2SectionEntry);
    if (tbl_off < sizeof(AsiV2Header) || tbl_off + tbl_bytes > size)
    {
        set_err(err_buf, err_cap, "section table out of bounds");
        return -1;
    }

    out->sections = (const AsiV2SectionEntry *)(data + tbl_off);

    for (uint32_t i = 0; i < out->header.n_sections; i++)
    {
        const AsiV2SectionEntry *s = &out->sections[i];
        if (s->offset > size || s->size > size - s->offset)
        {
            set_err(err_buf, err_cap, "section out of file bounds");
            return -1;
        }
        if ((s->offset % ASI_V2_PAGE_SIZE) != 0)
        {
            set_err(err_buf, err_cap, "section offset is not page-aligned");
            return -1;
        }
        int is_bulk_blob = (s->type == ASI_SEC_WEIGHTS || s->type == ASI_SEC_VISION ||
                            s->type == ASI_SEC_AUDIO || s->type == ASI_SEC_SIEVE_SKETCH);
        /* Bulk sections rely on lazy mmap demand paging by default; LILA_ASI_VERIFY_CRC=1
         * forces eager full-file CRC-64 checks at open() for cold integrity audits. */
        const char *verify_env = getenv("LILA_ASI_VERIFY_CRC");
        if (!is_bulk_blob || (verify_env && verify_env[0] == '1'))
        {
            uint64_t actual_crc = asi_v2_crc64(data + s->offset, (size_t)s->size);
            if (actual_crc != s->checksum)
            {
                set_err(err_buf, err_cap, "section CRC-64 checksum mismatch");
                return -1;
            }
        }
    }

    const AsiV2SectionEntry *cfg_sec = asi_v2_find_section(out, ASI_SEC_MODEL_CONFIG);
    if (!cfg_sec || cfg_sec->size < sizeof(AsiV2ModelConfig))
    {
        set_err(err_buf, err_cap, "missing or invalid MODEL_CONFIG section");
        return -1;
    }
    memcpy(&out->config, data + cfg_sec->offset, sizeof(AsiV2ModelConfig));
    if (out->config.n_layers == 0 || out->config.hidden_size == 0 || out->config.vocab_size == 0)
    {
        set_err(err_buf, err_cap, "MODEL_CONFIG has zero dimensions");
        return -1;
    }

    const AsiV2SectionEntry *w_sec = asi_v2_find_section(out, ASI_SEC_WEIGHTS);
    if (!w_sec || w_sec->size < sizeof(AsiV2WeightsHeader))
    {
        set_err(err_buf, err_cap, "missing or invalid WEIGHTS section");
        return -1;
    }
    AsiV2WeightsHeader wh;
    memcpy(&wh, data + w_sec->offset, sizeof(wh));
    uint64_t dir_bytes = sizeof(AsiV2WeightsHeader) + (uint64_t)wh.n_tensors * sizeof(AsiV2TensorEntry);
    if (wh.data_offset < dir_bytes || wh.data_offset > w_sec->size)
    {
        set_err(err_buf, err_cap, "WEIGHTS tensor directory out of bounds");
        return -1;
    }

    out->n_tensors = wh.n_tensors;
    out->tensors = (const AsiV2TensorEntry *)(data + w_sec->offset + sizeof(AsiV2WeightsHeader));
    out->weights_data = data + w_sec->offset + wh.data_offset;
    out->weights_data_size = (size_t)(w_sec->size - wh.data_offset);

    for (uint32_t i = 0; i < out->n_tensors; i++)
    {
        const AsiV2TensorEntry *t = &out->tensors[i];
        if (t->data_offset > out->weights_data_size ||
            t->data_size > out->weights_data_size - t->data_offset)
        {
            set_err(err_buf, err_cap, "tensor payload out of WEIGHTS bounds");
            return -1;
        }
    }

    if (!asi_v2_find_section(out, ASI_SEC_TOKENIZER))
    {
        set_err(err_buf, err_cap, "missing essential TOKENIZER section");
        return -1;
    }

    /* LILA_ASI_REQUIRE_SIGNATURE=1 fails closed on unsigned or tampered cartridges;
     * LILA_ASI_TRUSTED_PUBKEY=<64hex> pins the expected publisher Ed25519 key. */
    const char *req_sig = getenv("LILA_ASI_REQUIRE_SIGNATURE");
    if (req_sig && req_sig[0] == '1')
    {
        uint8_t pk_buf[32];
        const uint8_t *trusted_pk = NULL;
        const char *pk_hex = getenv("LILA_ASI_TRUSTED_PUBKEY");
        if (pk_hex && pk_hex[0] != '\0')
        {
            if (strlen(pk_hex) != 64)
            {
                set_err(err_buf, err_cap, "LILA_ASI_TRUSTED_PUBKEY must be 64 hex chars");
                return -1;
            }
            for (size_t i = 0; i < 32; i++)
            {