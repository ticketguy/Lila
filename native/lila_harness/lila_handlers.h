/*
 * lila_handlers.h — Registry-native catalog handlers for read-only tools
 *
 * These handlers are bound into the LilaToolRegistry so the registry dispatch
 * path executes the tool directly (not the host fallback), with typed
 * structured arguments (offset/length/limit) parsed from args_json.
 */
#ifndef LILA_HANDLERS_H
#define LILA_HANDLERS_H

#include "lila_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional context passed as `ctx` to native handlers (may be NULL). The
 * daemon supplies a trace callback so native executions are recorded in the
 * same verification trace ring as host fallback executions. */
typedef struct LilaToolHandlerCtx {
    void *harness;
    void (*trace)(void *harness, const char *tool, const char *status,
                  int verified, int exit_code, uint64_t duration_ms);
} LilaToolHandlerCtx;

/* Bind the native handlers to their catalog ids in `r`:
 *   file_read, file_list, result_read.
 * Returns number of handlers bound. */
int lila_tool_handlers_attach(LilaToolRegistry *r);

#ifdef __cplusplus
}
#endif

#endif /* LILA_HANDLERS_H */
