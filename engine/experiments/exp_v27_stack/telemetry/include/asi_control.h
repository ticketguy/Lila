#ifndef ASI_CONTROL_H
#define ASI_CONTROL_H

/*
 * ASI Engine Control ABI (v1)
 *
 * Strictly separated from the Telemetry ABI: handles validated lifecycle,
 * execution, runtime configuration, Anchor, and diagnostic commands.
 * Control responses NEVER embed raw telemetry streams.
 */

#include "asi_telemetry.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASI_CONTROL_ABI_VERSION 1U

typedef struct AsiControlEngine AsiControlEngine;

typedef struct {
    const char *const *allowed_model_roots;
    uint32_t           n_model_roots;
    uint32_t           default_max_ctx;
    uint32_t           default_n_threads;
} AsiControlConfig;

AsiControlEngine *asi_ctrl_create(const AsiControlConfig *cfg);
void              asi_ctrl_destroy(AsiControlEngine *eng);

/* Attach an external telemetry bus (nullable to disable telemetry) */
void asi_ctrl_set_telemetry_bus(AsiControlEngine *eng, AsiTelBus *bus);

/* Thread-safe cooperative cancellation for in-flight generation */
void asi_ctrl_request_cancel(AsiControlEngine *eng);

/* Returns 1 if 'shutdown' command was executed */
int asi_ctrl_should_shutdown(const AsiControlEngine *eng);

/* Execute a validated JSON command and write a single-line JSON response */
int asi_ctrl_exec_json(AsiControlEngine *eng,
                       const char *req_json,
                       char *resp_buf,
                       size_t resp_cap);

#ifdef __cplusplus
}
#endif

#endif /* ASI_CONTROL_H */
