/*
 * lila_skills.h — Pure-C11 Skill Book & Dynamic Sandbox Skill Engine
 *
 * Allows Lila to author a new reusable skill script, verify it inside the
 * C11 sandbox (`lila_sandbox_exec`), and register it for reuse if safe.
 */

#ifndef LILA_SKILLS_H
#define LILA_SKILLS_H

#include <stddef.h>
#include "../lila_sandbox/lila_sandbox.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int  active;
    char name[48];
    char lang[16];        /* "python" or "sh" */
    char path[512];
    char host_path[512];
    char description[160];
    int  verified;
    int  runs;
} LilaSkill;

typedef struct {
    LilaSkill *skills;
    int        count;
    int        cap;
    char       skills_dir[512];
    char       tsv_path[512];
} LilaSkillBook;

void lila_skills_init(LilaSkillBook *sb, const char *home_dir);
void lila_skills_free(LilaSkillBook *sb);

int lila_skills_author(
    LilaSkillBook *sb,
    const LilaHostIsolation *iso,
    const char *name,
    const char *lang,
    const char *description,
    const char *code,
    char *verify_out,
    size_t verify_cap
);

int lila_skills_run(
    LilaSkillBook *sb,
    const LilaHostIsolation *iso,
    const char *name,
    const char *arg_str,
    char *out,
    size_t out_cap
);

int lila_skills_remove(LilaSkillBook *sb, const char *name);

int lila_skills_get_host_path(const LilaSkillBook *sb, const char *name,
                              char *out_lang, size_t lang_cap,
                              char *out_path, size_t path_cap);

int lila_skills_list_json(const LilaSkillBook *sb, char *out, size_t cap);

/* Save a verified skill as a tool in the persistent dynamic tool catalog
 * (~/.local/share/lila/dynamic_tools.tsv) so it is registered in the model's
 * tool registry on this and every future daemon start. Returns 0 on success. */
int lila_skills_promote_to_tool(const LilaSkillBook *sb, const char *name,
                                const char *description, char *out_tool_name,
                                size_t tool_name_cap, char *err, size_t err_cap);

/* Unregister a dynamic skill tool and delete its saved script. */
int lila_skills_demote_tool(LilaSkillBook *sb, const char *name);

#ifdef __cplusplus
}
#endif

#endif /* LILA_SKILLS_H */
