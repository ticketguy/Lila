/*
 * lila_catalog.h — Single source of truth for Lila's model-visible tools (F0)
 *
 * The catalog is a table of `LilaToolSpec` entries. Provider payloads (OpenAI
 * tools[], Anthropic tools[], MCP tools/list, policy defaults, lazy-loading
 * groups) are rendered from it. `hub_cmd` is dropped (it had no handler);
 * `file_write` and `memory_*` are included.
 */
#ifndef LILA_CATALOG_H
#define LILA_CATALOG_H

#include "lila_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Register every catalog tool into `r`. Returns number registered or < 0. */
int lila_catalog_register(LilaToolRegistry *r);

/* Number of specs in the catalog table. */
int lila_catalog_count(void);

/* Linear lookup of one catalog spec by tool id (NULL if not in catalog). */
const LilaToolSpec *lila_catalog_find(const char *id);

/* Render a JSON array of OpenAI function-tool objects:
 *   [{"type":"function","function":{"name":...,"description":...,"parameters":{...}}}, ...]
 * and the Anthropic equivalent:
 *   [{"name":...,"description":...,"input_schema":{...}}, ...]
 * Return bytes written or -1 on overflow. */
int lila_catalog_render_openai(const LilaToolRegistry *r, char *out, size_t cap);
int lila_catalog_render_anthropic(const LilaToolRegistry *r, char *out, size_t cap);
int lila_catalog_render_mcp(const LilaToolRegistry *r, char *out, size_t cap);

/* Convenience: build a temporary registry from the catalog and render. */
int lila_catalog_render_openai_all(char *out, size_t cap);
int lila_catalog_render_anthropic_all(char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_CATALOG_H */
