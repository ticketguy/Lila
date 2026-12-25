#include "lila_agent_loop.h"

#include <stdio.h>
#include <string.h>

static void safe_copy(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    snprintf(dst, cap, "%s", src);
}

static size_t json_esc(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return 0;
    size_t o = 0;
    if (!src) { dst[0] = '\0'; return 0; }
    for (size_t i = 0; src[i] && o + 2 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (o + 3 >= cap) break;
            dst[o++] = '\\';
            dst[o++] = (char)c;
        } else if (c == '\n') {
            if (o + 3 >= cap) break;
            dst[o++] = '\\';
            dst[o++] = 'n';
        } else if (c == '\r') {
            if (o + 3 >= cap) break;
            dst[o++] = '\\';
            dst[o++] = 'r';
        } else if (c == '\t') {
            if (o + 3 >= cap) break;
            dst[o++] = '\\';
            dst[o++] = 't';
        } else if (c >= 0x20) {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
    return o;
}

const char *lila_agent_state_name(LilaAgentState s) {
    switch (s) {
        case LILA_AGENT_PLANNING:   return "planning";
        case LILA_AGENT_ACTING:     return "acting";
        case LILA_AGENT_OBSERVING:  return "observing";
        case LILA_AGENT_EVALUATING: return "evaluating";
        case LILA_AGENT_RECOVERING: return "recovering";
        case LILA_AGENT_REPLANNING: return "replanning";
        case LILA_AGENT_VERIFYING:  return "verifying";
        case LILA_AGENT_VERIFIED:         return "verified";
        case LILA_AGENT_PENDING_APPROVAL: return "pending_approval";
        case LILA_AGENT_BLOCKED:          return "blocked";
        case LILA_AGENT_FAILED:           return "failed";
        default:                    return "unknown";
    }
}

const char *lila_failure_kind_name(LilaFailureKind f) {
    switch (f) {
        case LILA_FAIL_NONE:                 return "none";
        case LILA_FAIL_ACTION_ERROR:         return "action_error";
        case LILA_FAIL_TRANSIENT_ENV:        return "transient_env";
        case LILA_FAIL_FOCUS_MISMATCH:       return "focus_mismatch";
        case LILA_FAIL_NO_SCREEN_CHANGE:     return "no_screen_change";
        case LILA_FAIL_UNEXPECTED_STATE:     return "unexpected_state";
        case LILA_FAIL_UNCONFIGURED_HANDLER: return "unconfigured_handler";
        case LILA_FAIL_NO_PROGRESS:          return "no_progress";
        case LILA_FAIL_BUDGET_EXHAUSTED:     return "budget_exhausted";
        case LILA_FAIL_POLICY_DENIED:        return "policy_denied";
        case LILA_FAIL_TIMEOUT:              return "timeout";
        case LILA_FAIL_INVALID_ARGS:         return "invalid_args";
        case LILA_FAIL_NOT_FOUND:            return "not_found";
        default:                             return "unknown";
    }
}

void lila_agent_task_init(
    LilaAgentTask *t,
    uint64_t task_id,
    const char *objective,
    LilaExecMode mode,
    uint64_t now_ms
) {
    if (!t) return;
    memset(t, 0, sizeof(*t));
    t->task_id = task_id ? task_id : 1u;
    safe_copy(t->objective, sizeof(t->objective), objective ? objective : "");
    t->mode = mode;
    t->state = LILA_AGENT_PLANNING;
    t->last_failure = LILA_FAIL_NONE;
    t->next_action_id = 1u;
    t->max_rounds = 24u;
    t->hard_max_rounds = 48u;
    t->max_tokens = 0u;
    t->max_recoveries = 8u;
    t->started_ms = now_ms;
    t->deadline_ms = now_ms + 180000u;
    safe_copy(t->phase_label, sizeof(t->phase_label),
              (mode == LILA_EXEC_PLANNED) ? "Thinking" : "Analyzing objective");
}

int lila_agent_task_add_step(
    LilaAgentTask *t,
    const char *desc,
    const char *expected_outcome
) {
    if (!t || !desc || !desc[0] || t->step_count >= LILA_AGENT_MAX_STEPS) return -1;
    LilaTaskStep *s = &t->steps[t->step_count];
    memset(s, 0, sizeof(*s));
    safe_copy(s->desc, sizeof(s->desc), desc);
    safe_copy(s->expected_outcome, sizeof(s->expected_outcome),
              expected_outcome ? expected_outcome : "");
    s->status = (t->step_count == 0) ? 1 : 0;
    t->step_count++;
    return 0;
}

uint64_t lila_agent_task_begin_action(
    LilaAgentTask *t,
    const char *tool,
    const char *target,
    const char *content,
    uint64_t explicit_action_id
) {
    if (!t || !tool || !tool[0]) return 0;

    uint64_t aid = explicit_action_id ? explicit_action_id : t->next_action_id++;
    if (explicit_action_id && explicit_action_id >= t->next_action_id) {
        t->next_action_id = explicit_action_id + 1u;
    }

    for (size_t i = 0; i < t->dispatched_count; ++i) {
        if (t->dispatched_ids[i] == aid) {
            return 0; /* Already dispatched: prevent duplicate execution */
        }
    }
    if (t->dispatched_count < LILA_AGENT_MAX_DISPATCHED) {
        t->dispatched_ids[t->dispatched_count++] = aid;
    } else {
        memmove(&t->dispatched_ids[0], &t->dispatched_ids[1],
                sizeof(uint64_t) * (LILA_AGENT_MAX_DISPATCHED - 1));
        t->dispatched_ids[LILA_AGENT_MAX_DISPATCHED - 1] = aid;
    }

    if (strcmp(t->last_action.tool, tool) == 0 &&
        strncmp(t->last_action.target, target ? target : "", sizeof(t->last_action.target) - 1) == 0 &&
        strncmp(t->last_action.content, content ? content : "", sizeof(t->last_action.content) - 1) == 0) {
        t->repeated_action_streak++;
    } else {
        t->repeated_action_streak = 0;
    }
    /* Cycle detection: hash (tool,target,content) into a small ring. A digest
       that recurs after an intervening different action is a cycle, not just
       an adjacent repeat. */
    {
        uint64_t dh = 14695981039346656037ULL;
        const char *parts[3] = { tool, target ? target : "", content ? content : "" };
        for (int pi = 0; pi < 3; ++pi) {
            for (const unsigned char *q = (const unsigned char *)parts[pi]; *q; ++q) {
                dh ^= (uint64_t)(*q);
                dh *= 1099511628211ULL;
            }
            dh ^= 0x1fULL;
            dh *= 1099511628211ULL;
        }
        int seen = 0;
        for (unsigned i = 0; i < t->digest_count; ++i) {
            if (t->action_digests[i] == dh) { seen = 1; break; }
        }
        if (seen) {
            /* A recurrence is a cycle only after a different action intervened;
               adjacent identical repeats are handled by repeated_action_streak. */
            int adjacent_repeat = (strcmp(t->last_action.tool, tool) == 0 &&
                strncmp(t->last_action.target, target ? target : "", sizeof(t->last_action.target) - 1) == 0 &&
                strncmp(t->last_action.content, content ? content : "", sizeof(t->last_action.content) - 1) == 0);
            if (!adjacent_repeat) {
                t->cycle_detected = 1;
                t->repeated_action_streak += 3u;
            }
        } else {
            t->action_digests[t->digest_pos] = dh;
            t->digest_pos = (t->digest_pos + 1u) % 8u;
            if (t->digest_count < 8u) t->digest_count++;
        }
    }

    memset(&t->last_action, 0, sizeof(t->last_action));
    t->last_action.action_id = aid;
    safe_copy(t->last_action.tool, sizeof(t->last_action.tool), tool);
    safe_copy(t->last_action.target, sizeof(t->last_action.target), target ? target : "");
    safe_copy(t->last_action.content, sizeof(t->last_action.content), content ? content : "");
    t->last_action.dispatched = 1;
    if (t->mode == LILA_EXEC_PLANNED && t->current_step < t->step_count &&
        t->steps[t->current_step].status == 1) {
        t->steps[t->current_step].actions_dispatched++;
        if (strcmp(tool, "device_act") == 0 ||
            strcmp(tool, "host_control") == 0 ||
            strcmp(tool, "host_open") == 0) {
            t->steps[t->current_step].requires_ui_frame = 1;
        }
    }
    /* Any new action invalidates evidence gathered for the previous action. */
    t->last_obs_fresh = 0;
    t->post_act_frame_seen = 0;
    t->verified_after_last_act = 0;
    t->completion_verified = 0;
    t->independent_evidence = 0;
    t->state = LILA_AGENT_ACTING;

    if (strcmp(tool, "host_control") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Controlling window");
    } else if (strcmp(tool, "host_open") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Opening application");
    } else if (strcmp(tool, "device_act") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Interacting with screen");
    } else if (strcmp(tool, "ui_tree") == 0 || strcmp(tool, "screen_observe") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Observing screen state");
    } else if (strcmp(tool, "web_search") == 0 || strcmp(tool, "web_fetch") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Searching web");
    } else if (strcmp(tool, "sandbox_run") == 0 || strcmp(tool, "sandbox_write") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Testing in sandbox");
    } else if (strcmp(tool, "subagent_spawn") == 0 || strcmp(tool, "subagent_wait") == 0) {
        safe_copy(t->phase_label, sizeof(t->phase_label), "Coordinating subagents");
    } else {
        snprintf(t->phase_label, sizeof(t->phase_label), "Running %.80s", tool);
    }
    return aid;
}

int lila_agent_task_verify_step(
    LilaAgentTask *t, size_t step_index, int passed, const char *evidence
) {
    if (!t || step_index >= t->step_count || step_index != t->current_step) return -1;
    LilaTaskStep *step = &t->steps[step_index];
    if (step->status != 1 || !step->desc[0] || !step->expected_outcome[0] ||
        step->actions_dispatched == 0) return -1;
    if (!evidence || strlen(evidence) < 8 || !t->last_obs.ok ||
        !t->last_obs_fresh || !t->last_obs.evidence[0]) return -1;

    /* A desktop dispatch acknowledgement is not an outcome. Require a fresh
       observation newer than the most recent action before semantic verification. */
    if (step->requires_ui_frame &&
        !(t->post_act_frame_seen && t->last_frame_ms > t->last_action_ms)) {
        t->state = LILA_AGENT_VERIFYING;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Fresh post-action evidence required");
        return -2;
    }
    if (passed && t->require_independent_evidence && !t->independent_evidence && !step->requires_ui_frame) {
        t->state = LILA_AGENT_VERIFYING;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label),
                  "Independent evidence required before marking step verified");
        return -3;
    }
    /* Declared postcondition: a step's expected_outcome may carry a literal
       "postcondition:<substring>" token; the fresh observation evidence must
       contain that substring for the model's PASS claim to be accepted. */
    if (passed) {
        const char *pc = strstr(step->expected_outcome, "postcondition:");
        if (pc) {
            pc += 14;
            char want[96] = {0};
            size_t wl = 0;
            while (pc[wl] && pc[wl] != ' ' && pc[wl] != '\n' && pc[wl] != '\r' && pc[wl] != '\t' &&
                   pc[wl] != ';' && pc[wl] != ',' && wl + 1 < sizeof(want)) {
                want[wl] = pc[wl];
                wl++;
            }
            want[wl] = '\0';
            const char *hay = t->last_obs.evidence[0] ? t->last_obs.evidence : evidence;
            if (want[0] && (!hay || strstr(hay, want) == NULL)) {
                t->state = LILA_AGENT_VERIFYING;
                t->completion_verified = 0;
                snprintf(t->phase_label, sizeof(t->phase_label),
                         "Postcondition not observed in fresh evidence: %.60s", want);
                return -4;
            }
        }
    }
    if (!passed) {
        step->retries++;
        t->last_failure = LILA_FAIL_UNEXPECTED_STATE;
        t->state = LILA_AGENT_RECOVERING;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Expected outcome not observed — recovering");
        return 0;
    }
    safe_copy(step->verification_evidence, sizeof(step->verification_evidence), evidence);
    step->status = 2;
    t->independent_evidence = 0;
    t->last_failure = LILA_FAIL_NONE;
    t->no_progress_streak = 0;
    t->cycle_detected = 0;
    t->repeated_action_streak = 0;
    t->current_step++;
    if (t->max_rounds > 0 && t->round + 4u >= t->max_rounds &&
        t->max_rounds + 8u <= t->hard_max_rounds) {
        t->max_rounds += 8u;
        t->round_extensions++;
    }
    if (t->current_step < t->step_count) {
        t->steps[t->current_step].status = 1;
        t->state = LILA_AGENT_PLANNING;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Next planned step ready");
    } else {
        t->state = LILA_AGENT_EVALUATING;
        safe_copy(t->phase_label, sizeof(t->phase_label), "All planned outcomes verified");
    }
    t->completion_verified = 0;
    return 1;
}

/* Extract a JSON string field's value from a flat JSON object. */
static int json_field(const char *json, const char *key, char *out, size_t cap) {
    if (!json || !key || !out || cap == 0) return 0;
    out[0] = '\0';
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[o++] = *p++;
    }
    out[o] = '\0';
    return 1;
}

LilaFailureKind lila_agent_task_classify_failure(int ok, const char *evidence) {
    const char *ev = evidence ? evidence : "";
    if (strstr(ev, "focus_is_lila_chat") != NULL) {
        return LILA_FAIL_FOCUS_MISMATCH;
    }
    if (strstr(ev, "ShellExecuteW_failed") != NULL ||
        strstr(ev, "not_configured") != NULL ||
        strstr(ev, "no_handler") != NULL ||
        strstr(ev, "use_host_open_for_os_apps") != NULL ||
        strstr(ev, "unsupported_tool") != NULL) {
        return LILA_FAIL_UNCONFIGURED_HANDLER;
    }
    if (strstr(ev, "blocked_human_or_kill_switch") != NULL ||
        strstr(ev, "timeout_no_host_ack") != NULL ||
        strstr(ev, "daemon_unavailable") != NULL) {
        return LILA_FAIL_TRANSIENT_ENV;
    }
    if (strstr(ev, "screen_changed=false") != NULL) {
        return LILA_FAIL_NO_SCREEN_CHANGE;
    }
    if (strstr(ev, "approval_pending") != NULL || strstr(ev, "approval_required") != NULL) {
        return LILA_FAIL_POLICY_DENIED;
    }
    /* Structured error codes from the tool ABI / registry. */
    if (strstr(ev, "denied_by_policy") != NULL || strstr(ev, "denied_by_profile") != NULL ||
        strstr(ev, "role_not_permitted") != NULL || strstr(ev, "policy_denied") != NULL ||
        strstr(ev, "approval_rejected") != NULL || strstr(ev, "approval_timeout") != NULL) {
        return LILA_FAIL_POLICY_DENIED;
    }
    if (strstr(ev, "invalid_args") != NULL || strstr(ev, "missing_required") != NULL ||
        strstr(ev, "type_mismatch") != NULL) {
        return LILA_FAIL_INVALID_ARGS;
    }
    if (strstr(ev, "timed_out") != NULL || strstr(ev, "\"timed_out\":true") != NULL ||
        strstr(ev, "\"timeout\":true") != NULL) {
        return LILA_FAIL_TIMEOUT;
    }
    if (strstr(ev, "not_found") != NULL || strstr(ev, "cannot open") != NULL ||
        strstr(ev, "no such file") != NULL || strstr(ev, "file_read_error") != NULL) {
        return LILA_FAIL_NOT_FOUND;
    }
    if (!ok) {
        return LILA_FAIL_ACTION_ERROR;
    }
    return LILA_FAIL_NONE;
}

LilaFailureKind lila_agent_task_classify_result(const char *result_json, int rc) {
    const char *r = result_json ? result_json : "";
    char err[96] = {0}, status[48] = {0};
    int ok = -1;
    if (json_field(r, "error", err, sizeof(err)) && err[0]) {
        /* Map the structured error code without relying on prose. */
        if (strncmp(err, "denied", 6) == 0 || strcmp(err, "policy_denied") == 0 ||
            strcmp(err, "role_not_permitted") == 0 || strcmp(err, "approval_required") == 0 ||
            strcmp(err, "approval_rejected") == 0 || strcmp(err, "approval_timeout") == 0) {
            return LILA_FAIL_POLICY_DENIED;
        }
        if (strcmp(err, "invalid_args") == 0) return LILA_FAIL_INVALID_ARGS;
        if (strcmp(err, "unknown_tool") == 0 || strcmp(err, "no_handler") == 0 ||
            strcmp(err, "unimplemented") == 0) return LILA_FAIL_UNCONFIGURED_HANDLER;
        if (strstr(err, "timeout") != NULL || strstr(err, "timed_out") != NULL) return LILA_FAIL_TIMEOUT;
        if (strstr(err, "not_found") != NULL || strstr(err, "no_such") != NULL) return LILA_FAIL_NOT_FOUND;
        if (strstr(err, "transient") != NULL || strstr(err, "daemon_unavailable") != NULL ||
            strstr(err, "busy") != NULL) return LILA_FAIL_TRANSIENT_ENV;
        if (strcmp(err, "out_of_memory") == 0) return LILA_FAIL_TRANSIENT_ENV;
        return LILA_FAIL_ACTION_ERROR;
    }
    if (json_field(r, "status", status, sizeof(status)) && status[0]) {
        if (strcmp(status, "approval_pending") == 0) return LILA_FAIL_POLICY_DENIED;
        if (strcmp(status, "denied") == 0) return LILA_FAIL_POLICY_DENIED;
        if (strcmp(status, "failed") == 0) return LILA_FAIL_ACTION_ERROR;
        if (strcmp(status, "timed_out") == 0) return LILA_FAIL_TIMEOUT;
    }
    if (strstr(r, "\"timed_out\":true") != NULL) return LILA_FAIL_TIMEOUT;
    if (strstr(r, "\"ok\":false") != NULL) {
        /* Fall back to the legacy substring taxonomy for ok:false payloads. */
        LilaFailureKind fk = lila_agent_task_classify_failure(0, r);
        return fk == LILA_FAIL_NONE ? LILA_FAIL_ACTION_ERROR : fk;
    }
    if (strstr(r, "\"ok\":true") != NULL) {
        (void)ok;
        return LILA_FAIL_NONE;
    }
    if (rc != 0) return LILA_FAIL_ACTION_ERROR;
    return LILA_FAIL_NONE;
}

void lila_agent_task_set_budget(LilaAgentTask *t, unsigned max_rounds,
                                uint64_t max_tokens, uint64_t max_wall_ms,
                                uint64_t now_ms) {
    if (!t) return;
    if (max_rounds > 0) {
        t->max_rounds = max_rounds;
        if (t->hard_max_rounds < max_rounds + 8u) t->hard_max_rounds = max_rounds + 8u;
    }
    t->max_tokens = max_tokens;
    if (max_wall_ms > 0) t->deadline_ms = now_ms + max_wall_ms;
}

void lila_agent_task_add_tokens(LilaAgentTask *t, uint64_t tokens) {
    if (t) t->tokens_used += tokens;
}

int lila_agent_task_budget_exhausted(LilaAgentTask *t, uint64_t now_ms) {
    if (!t) return 1;
    if (t->deadline_ms > 0 && now_ms > t->deadline_ms) return 1;
    if (t->max_rounds > 0 && t->round + 1u >= t->max_rounds) return 1;
    if (t->max_tokens > 0 && t->tokens_used >= t->max_tokens) return 1;
    return 0;
}

void lila_agent_task_note_progress(LilaAgentTask *t, uint64_t now_ms) {
    if (!t) return;
    /* A verified step is real progress: clear cycle state and adaptively
       extend the round budget when it is close to spent, up to the hard cap. */
    t->cycle_detected = 0;
    t->repeated_action_streak = 0;
    t->no_progress_streak = 0;
    if (t->max_rounds > 0 && t->round + 4u >= t->max_rounds &&
        t->max_rounds + 8u <= t->hard_max_rounds) {
        t->max_rounds += 8u;
        t->round_extensions++;
    }
    if (t->deadline_ms > 0 && now_ms + 30000u > t->deadline_ms) {
        t->deadline_ms = now_ms + 120000u;
    }
}

LilaLoopDecision lila_agent_task_observe_and_evaluate(
    LilaAgentTask *t,
    const LilaAgentObservation *obs,
    uint64_t now_ms
) {
    if (!t || !obs) return LILA_DECIDE_FAIL;

    t->last_obs = *obs;
    t->last_action.ok = obs->ok;
    t->state = LILA_AGENT_EVALUATING;

    if (obs->has_pending_approval) {
        t->has_pending_approval = 1;
        t->verified_after_last_act = 0;
        t->state = LILA_AGENT_PENDING_APPROVAL;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Waiting for owner approval");
        safe_copy(t->blocked_question, sizeof(t->blocked_question),
                  "An action requires your approval before I can continue. Please approve or deny it to proceed.");
        return LILA_DECIDE_ESCALATE;
    }
    t->has_pending_approval = 0;

    LilaFailureKind fk = (obs->explicit_failure != LILA_FAIL_NONE)
        ? obs->explicit_failure
        : lila_agent_task_classify_failure(obs->ok, obs->evidence);
    t->last_failure = fk;

    if (lila_agent_task_budget_exhausted(t, now_ms)) {
        t->last_failure = LILA_FAIL_BUDGET_EXHAUSTED;
        t->state = LILA_AGENT_BLOCKED;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Execution budget reached");
        if (t->max_tokens > 0 && t->tokens_used >= t->max_tokens) {
            snprintf(t->blocked_question, sizeof(t->blocked_question),
                     "I reached the token budget (%llu used of %llu) before confirming the task succeeded. Should I keep trying or take a different approach?",
                     (unsigned long long)t->tokens_used, (unsigned long long)t->max_tokens);
        } else {
            safe_copy(t->blocked_question, sizeof(t->blocked_question),
                      "I reached the step or time limit before confirming the task succeeded. Should I keep trying or take a different approach?");
        }
        return LILA_DECIDE_ESCALATE;
    }

    if (fk == LILA_FAIL_UNCONFIGURED_HANDLER) {
        t->state = LILA_AGENT_BLOCKED;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Handler not configured");
        snprintf(t->blocked_question, sizeof(t->blocked_question),
                 "The system could not open or handle that target directly (%.120s). Would you like me to use another way?",
                 obs->evidence[0] ? obs->evidence : "unconfigured handler");
        return LILA_DECIDE_ESCALATE;
    }

    if (fk != LILA_FAIL_NONE) {
        t->retries++;
        t->recovery_attempts++;
        t->no_progress_streak++;
        t->verified_after_last_act = 0;
        if (t->mode == LILA_EXEC_PLANNED && t->current_step < t->step_count) {
            t->steps[t->current_step].retries++;
        }

        if (t->recovery_attempts >= t->max_recoveries) {
            t->last_failure = LILA_FAIL_BUDGET_EXHAUSTED;
            t->state = LILA_AGENT_BLOCKED;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Recovery budget exhausted");
            snprintf(t->blocked_question, sizeof(t->blocked_question),
                     "I tried %u recovery attempts (%s) without progress. How would you like me to proceed?",
                     t->recovery_attempts, lila_failure_kind_name(fk));
            return LILA_DECIDE_ESCALATE;
        }

        if (t->no_progress_streak >= 3u || t->repeated_action_streak >= 3u) {
            t->last_failure = LILA_FAIL_NO_PROGRESS;
            t->state = LILA_AGENT_REPLANNING;
            safe_copy(t->phase_label, sizeof(t->phase_label),
                      t->cycle_detected ? "Cycle detected — trying alternative approach"
                                        : "No progress — trying alternative approach");
            return LILA_DECIDE_REPLAN;
        }

        t->state = LILA_AGENT_RECOVERING;
        if (fk == LILA_FAIL_FOCUS_MISMATCH) {
            safe_copy(t->phase_label, sizeof(t->phase_label), "Recovering from focus mismatch");
        } else if (fk == LILA_FAIL_NO_SCREEN_CHANGE) {
            safe_copy(t->phase_label, sizeof(t->phase_label), "Screen unchanged — adjusting action");
        } else if (fk == LILA_FAIL_TRANSIENT_ENV) {
            safe_copy(t->phase_label, sizeof(t->phase_label), "Retrying after transient error");
        } else {
            safe_copy(t->phase_label, sizeof(t->phase_label), "Recovering from action error");
        }
        return LILA_DECIDE_RECOVER;
    }

    if (t->repeated_action_streak >= 3u) {
        t->recovery_attempts++;
        t->last_failure = LILA_FAIL_NO_PROGRESS;
        if (t->recovery_attempts >= t->max_recoveries) {
            t->state = LILA_AGENT_BLOCKED;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Repeated action without progress");
            safe_copy(t->blocked_question, sizeof(t->blocked_question),
                      "I noticed the same action repeating without completing the goal. Should I try a different method?");
            return LILA_DECIDE_ESCALATE;
        }
        t->state = LILA_AGENT_REPLANNING;
        safe_copy(t->phase_label, sizeof(t->phase_label),
                  t->cycle_detected ? "Cycle detected — trying alternative approach"
                                    : "Replanning after repeated action");
        return LILA_DECIDE_REPLAN;
    }

    if (obs->is_os_ui) {
        if (obs->is_pure_observe) {
            int frame_fresh = (obs->frame_ms > 0 && obs->frame_ms > t->last_action_ms);
            if (!obs->ok || !frame_fresh) {
                t->last_obs_fresh = 0;
                t->verified_after_last_act = 0;
                t->state = LILA_AGENT_VERIFYING;
                safe_copy(t->phase_label, sizeof(t->phase_label),
                          "Observation missing a fresh post-action frame");
                return LILA_DECIDE_VERIFY;
            }
            t->last_obs_fresh = 1;
            t->verified_after_last_act = 1;
            t->last_frame_ms = obs->frame_ms;
            t->post_act_frame_seen = 1;
            t->no_progress_streak = 0;
            /* A fresh frame proves chronology, not a planned step's expected outcome.
               Leave planned-step advancement to an explicit outcome check. */
            t->state = LILA_AGENT_OBSERVING;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Captured fresh screen state");
            return LILA_DECIDE_ADVANCE;
        } else {
            t->any_os_ui_acted = 1;
            t->last_action_ms = now_ms;
            t->verified_after_last_act = 0;
            t->last_obs_fresh = 0;
            t->post_act_frame_seen = 0;
            t->verify_redirects = 0;
            if (obs->screen_changed) {
                t->no_progress_streak = 0;
            }
            t->state = LILA_AGENT_VERIFYING;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Verifying result on screen");
            return LILA_DECIDE_VERIFY;
        }
    }

    t->no_progress_streak = 0;
    t->last_obs_fresh = obs->ok ? 1 : 0;
    t->verified_after_last_act = obs->ok ? 1 : 0;
    /* Tool success is execution evidence, not semantic outcome proof.
       Planned steps advance only through lila_agent_task_verify_step(). */
    t->state = LILA_AGENT_EVALUATING;
    safe_copy(t->phase_label, sizeof(t->phase_label), "Evaluating tool output");
    return LILA_DECIDE_ADVANCE;
}

int lila_agent_task_can_claim_done(
    LilaAgentTask *t,
    const char *proposed_reply,
    int *out_needs_verify
) {
    (void)proposed_reply;
    if (out_needs_verify) *out_needs_verify = 0;
    if (!t) return 1;

    if (t->has_pending_approval) {
        t->state = LILA_AGENT_PENDING_APPROVAL;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Waiting for owner approval");
        return 0;
    }

    if (t->last_failure != LILA_FAIL_NONE) {
        if (t->verify_redirects < 1u && t->round + 1u < t->max_rounds) {
            t->verify_redirects++;
            if (out_needs_verify) *out_needs_verify = 1;
            t->state = LILA_AGENT_RECOVERING;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Cannot finish while last step failed");
            return 0;
        }
        t->state = LILA_AGENT_FAILED;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Task failed — unrecovered error");
        return 0;
    }

    if (t->mode == LILA_EXEC_PLANNED && t->step_count > 0 &&
        t->current_step < t->step_count) {
        t->completion_verified = 0;
        if (out_needs_verify) *out_needs_verify = 1;
        t->state = LILA_AGENT_VERIFYING;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Planned steps still need explicit outcome verification");
        return 0;
    }

    int fresh_frame_ok = (t->post_act_frame_seen && t->last_frame_ms > t->last_action_ms);
    if (t->any_os_ui_acted && !t->verified_after_last_act && !fresh_frame_ok) {
        if (t->verify_redirects < 1u && (t->round + 1u < t->max_rounds)) {
            t->verify_redirects++;
            if (out_needs_verify) *out_needs_verify = 1;
            t->state = LILA_AGENT_VERIFYING;
            safe_copy(t->phase_label, sizeof(t->phase_label), "Verifying completion evidence");
            return 0;
        }
        t->state = LILA_AGENT_FAILED;
        t->completion_verified = 0;
        safe_copy(t->phase_label, sizeof(t->phase_label), "Task unverified — no fresh evidence");
        return 0;
    }

    t->completion_verified = 1;
    t->state = LILA_AGENT_VERIFIED;
    safe_copy(t->phase_label, sizeof(t->phase_label), "Task completed");
    return 1;
}

void lila_agent_task_update_perception(
    LilaAgentTask *t,
    uint64_t frame_seq,
    uint64_t frame_ms,
    uint64_t stable_ms,
    int is_animating,
    int scroll_at_end
) {
    if (!t) return;
    if (frame_seq > t->last_frame_seq) t->last_frame_seq = frame_seq;
    if (frame_ms > t->last_frame_ms) t->last_frame_ms = frame_ms;
    t->screen_stable_ms = stable_ms;
    t->screen_animating = is_animating ? 1 : 0;
    t->scroll_at_end = scroll_at_end ? 1 : 0;
}

void lila_agent_task_build_directive(
    const LilaAgentTask *t,
    LilaLoopDecision dec,
    const char *tool_results,
    char *out,
    size_t cap
) {
    if (!t || !out || cap == 0) return;

    char step_info[384] = {0};
    if (t->mode == LILA_EXEC_PLANNED && t->step_count > 0) {
        size_t cur = (t->current_step < t->step_count) ? (t->current_step + 1u) : t->step_count;
        const char *sdesc = (t->current_step < t->step_count) ? t->steps[t->current_step].desc : "Final verification";
        const char *expected = (t->current_step < t->step_count) ? t->steps[t->current_step].expected_outcome : "Every planned outcome is confirmed";
        snprintf(step_info, sizeof(step_info), " | Step %zu/%zu: %.90s | Expected: %.170s",
                 cur, t->step_count, sdesc, expected);
    }

    const char *instr = "Continue toward the objective or reply concisely if the objective is verified complete.";
    if (dec == LILA_DECIDE_RECOVER) {
        instr = "OBSERVE & RECOVER: The last action failed or did not change the screen (check fg_window and attached screenshot). Adjust your approach or target, or call ask_user if blocked.";
    } else if (dec == LILA_DECIDE_REPLAN) {
        instr = "REPLAN: Repeated attempts made no progress. Reconsider your strategy completely, try a different tool/path, or call ask_user to clarify with the user.";
    } else if (dec == LILA_DECIDE_VERIFY) {
        instr = "OBSERVE & VERIFY: Inspect the newest screenshot, UI Automation tree, foreground window and tool receipts. Compare them with the active step's exact Expected outcome. Do not infer success from a click/send acknowledgement. Call task_verify with target=<one-based step number> and content='PASS: <specific observed evidence>' only when supported; otherwise correct the action or call ask_user.";
    } else if (dec == LILA_DECIDE_ADVANCE) {
        if (t->mode == LILA_EXEC_PLANNED && t->step_count > 0 &&
            t->current_step < t->step_count && t->state == LILA_AGENT_PLANNING) {
            instr = "The previous planned outcome was verified. Execute ONLY the currently active step now. Use its Expected outcome as the target state; then observe fresh evidence before task_verify.";
        } else if (t->mode == LILA_EXEC_PLANNED && t->step_count > 0 &&
                   t->current_step >= t->step_count) {
            instr = "All planned outcomes have been explicitly verified. Do not issue more actions. Summarize the verified result and disclose any remaining uncertainty.";
        } else if (t->mode == LILA_EXEC_PLANNED && t->step_count > 0) {
            instr = "Compare recorded evidence with the active step's Expected outcome. Do not advance because a tool returned ok. Call task_verify with the one-based step number and content='PASS: <specific observed evidence>' only when supported; use 'FAIL: <reason>' otherwise. Do not execute a later action in the same batch as task_verify.";
        } else {
            instr = t->any_os_ui_acted
                ? "Tools executed. Confirm the objective is fully satisfied from the observed state, or execute the next step."
                : "The tool call(s) above have ALREADY been executed with the results shown. Do NOT call the same tool again; reply concisely to the user now (or only call a different remaining tool if still required).";
        }
    }

    char perc_info[160] = {0};
    if (t->last_frame_seq > 0) {
        snprintf(perc_info, sizeof(perc_info),
                 "\n[PERCEPTION | frame_seq=%llu | stable_ms=%llu | generating=%s | scroll_at_end=%s]",
                 (unsigned long long)t->last_frame_seq,
                 (unsigned long long)t->screen_stable_ms,
                 t->screen_animating ? "true" : "false",
                 t->scroll_at_end ? "true" : "false");
    }

    snprintf(out, cap,
             "%s[AGENT ENGINE | state=%s | phase=%s | round=%u/%u | recoveries=%u/%u%s | fg=%.64s]%s\n"
             "Objective: %.240s\n%s\n"
             "CONTINUATION POLICY: When the user explicitly requests a complete read or retrieval, "
             "treat bounded read-only scrolling and waiting for generation as authorized intermediate steps. "
             "Continue until there is a reliable end-of-content signal; do not ask for confirmation after each scroll. "
             "Do not claim completeness when the end cannot be established. Ask only when the next action changes scope, "
             "has meaningful side effects, or the state is genuinely ambiguous.",
             tool_results ? tool_results : "",
             lila_agent_state_name(t->state),
             t->phase_label,
             t->round + 1u, t->max_rounds,
             t->recovery_attempts, t->max_recoveries,
             step_info,
             t->last_obs.fg_window[0] ? t->last_obs.fg_window : "unknown",
             perc_info,
             t->objective,
             instr);
}

void lila_agent_task_to_json(const LilaAgentTask *t, char *out, size_t cap) {
    if (!out || cap < 32) return;
    if (!t) {
        snprintf(out, cap, "{\"active\":false}");
        return;
    }
    char eobj[512], eph[256], eq[512];
    json_esc(t->objective, eobj, sizeof(eobj));
    json_esc(t->phase_label, eph, sizeof(eph));
    json_esc(t->blocked_question, eq, sizeof(eq));
    snprintf(out, cap,
             "{\"active\":%s,\"task_id\":%llu,\"objective\":\"%s\",\"mode\":\"%s\","
             "\"state\":\"%s\",\"phase_label\":\"%s\",\"step\":%zu,\"step_count\":%zu,"
             "\"round\":%u,\"max_rounds\":%u,\"hard_max_rounds\":%u,\"round_extensions\":%u,"
             "\"tokens_used\":%llu,\"max_tokens\":%llu,\"cycle_detected\":%s,"
             "\"retries\":%u,\"recovery_attempts\":%u,"
             "\"completion_verified\":%s,\"last_failure\":\"%s\",\"blocked_question\":\"%s\","
             "\"frame_seq\":%llu,\"screen_stable_ms\":%llu,\"screen_animating\":%s,\"scroll_at_end\":%s}",
             (t->task_id > 0) ? "true" : "false",
             (unsigned long long)t->task_id,
             eobj,
             (t->mode == LILA_EXEC_PLANNED) ? "planned" : "adaptive",
             lila_agent_state_name(t->state),
             eph,
             t->current_step,
             t->step_count,
             t->round,
             t->max_rounds,
             t->hard_max_rounds,
             t->round_extensions,
             (unsigned long long)t->tokens_used,
             (unsigned long long)t->max_tokens,
             t->cycle_detected ? "true" : "false",
             t->retries,
             t->recovery_attempts,
             t->completion_verified ? "true" : "false",
             lila_failure_kind_name(t->last_failure),
             eq,
             (unsigned long long)t->last_frame_seq,
             (unsigned long long)t->screen_stable_ms,
             t->screen_animating ? "true" : "false",
             t->scroll_at_end ? "true" : "false");
}
