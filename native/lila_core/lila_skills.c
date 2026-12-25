/*
 * lila_skills.c — Pure-C11 Skill Book & Dynamic Sandbox Skill Engine
 */

#include "lila_skills.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#  include <sys/stat.h>
#  include <unistd.h>
#endif

static void ensure_dir(const char *path) {
#ifndef _WIN32
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
    mkdir(tmp, 0700);
#else
    (void)path;
#endif
}

static int sanitize_skill_name(const char *in, char out[48]) {
    if (!in || !in[0]) return -1;
    size_t o = 0;
    for (size_t i = 0; in[i] && o + 1 < 48; ++i) {
        unsigned char c = (unsigned char)in[i];
        if (isalnum(c) || c == '_' || c == '-') {
            out[o++] = (char)tolower(c);
        }
    }
    out[o] = '\0';
    return (o > 0) ? 0 : -1;
}

static int code_has_danger(const char *code) {
    if (!code || !code[0]) return 1;
    if (strstr(code, "rm -rf /") || strstr(code, "mkfs") || strstr(code, ":(){")) {
        return 1;
    }
    return 0;
}

static int skills_ensure_cap(LilaSkillBook *sb, int needed) {
    if (!sb) return -1;
    if (needed <= sb->cap && sb->skills) return 0;
    int new_cap = sb->cap > 0 ? sb->cap : 16;
    while (new_cap < needed) {
        if (new_cap > 1048576) return -1;
        new_cap *= 2;
    }
    LilaSkill *arr = (LilaSkill *)realloc(sb->skills, (size_t)new_cap * sizeof(LilaSkill));
    if (!arr) return -1;
    memset(arr + sb->cap, 0, (size_t)(new_cap - sb->cap) * sizeof(LilaSkill));
    sb->skills = arr;
    sb->cap = new_cap;
    return 0;
}

static int str_eq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        ++a; ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static int file_matches_code(const char *path, const char *code) {
    if (!path || !path[0] || !code) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t clen = strlen(code);
    char *buf = (char *)malloc(clen + 2);
    if (!buf) { fclose(f); return 0; }
    size_t n = fread(buf, 1, clen + 1, f);
    fclose(f);
    int eq = (n == clen && memcmp(buf, code, clen) == 0);
    free(buf);
    return eq;
}

static void save_skills_tsv(const LilaSkillBook *sb) {
    if (!sb || !sb->tsv_path[0]) return;
    FILE *f = fopen(sb->tsv_path, "wb");
    if (!f) return;
    for (int i = 0; i < sb->cap; ++i) {
        const LilaSkill *s = &sb->skills[i];
        if (!s->active) continue;
        fprintf(f, "%s\t%s\t%s\t%d\t%d\t%s\n",
                s->name, s->lang, s->path, s->verified, s->runs, s->description);
    }
    fclose(f);
}

static void load_skills_tsv(LilaSkillBook *sb) {
    if (!sb || !sb->tsv_path[0]) return;
    FILE *f = fopen(sb->tsv_path, "rb");
    if (!f) return;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (!line[0]) continue;
        int slot = -1;
        for (int i = 0; i < sb->cap; ++i) {
            if (!sb->skills[i].active) { slot = i; break; }
        }
        if (slot < 0) {
            int old_cap = sb->cap;
            if (skills_ensure_cap(sb, old_cap + 1) != 0) break;
            slot = old_cap;
        }
        LilaSkill *s = &sb->skills[slot];
        memset(s, 0, sizeof(*s));
        char *p1 = strchr(line, '\t');
        char *p2 = p1 ? strchr(p1 + 1, '\t') : NULL;
        char *p3 = p2 ? strchr(p2 + 1, '\t') : NULL;
        char *p4 = p3 ? strchr(p3 + 1, '\t') : NULL;
        char *p5 = p4 ? strchr(p4 + 1, '\t') : NULL;
        if (!p1 || !p2 || !p3 || !p4 || !p5) continue;
        *p1 = *p2 = *p3 = *p4 = *p5 = '\0';
        snprintf(s->name, sizeof(s->name), "%.47s", line);
        snprintf(s->lang, sizeof(s->lang), "%.15s", p1 + 1);
        snprintf(s->path, sizeof(s->path), "%.511s", p2 + 1);
        s->verified = atoi(p3 + 1);
        s->runs = atoi(p4 + 1);
        snprintf(s->description, sizeof(s->description), "%.159s", p5 + 1);
        s->active = 1;
        sb->count++;
    }
    fclose(f);
}

void lila_skills_init(LilaSkillBook *sb, const char *home_dir) {
    if (!sb) return;
    memset(sb, 0, sizeof(*sb));
    const char *base = (home_dir && home_dir[0]) ? home_dir : "/tmp";
    snprintf(sb->skills_dir, sizeof(sb->skills_dir), "%s/.local/share/lila/skills", base);
    snprintf(sb->tsv_path, sizeof(sb->tsv_path), "%s/.local/share/lila/dynamic_skills.tsv", base);
    ensure_dir(sb->skills_dir);
    (void)skills_ensure_cap(sb, 16);
    load_skills_tsv(sb);
}

void lila_skills_free(LilaSkillBook *sb) {
    if (!sb) return;
    free(sb->skills);
    sb->skills = NULL;
    sb->count = 0;
    sb->cap = 0;
}

int lila_skills_author(
    LilaSkillBook *sb,
    const LilaHostIsolation *iso,
    const char *name,
    const char *lang,
    const char *description,
    const char *code,
    char *verify_out,
    size_t verify_cap
) {
    if (verify_out && verify_cap > 0) verify_out[0] = '\0';
    if (!sb || !code) return -1;

    char sname[48];
    if (sanitize_skill_name(name, sname) != 0) {
        if (verify_out) snprintf(verify_out, verify_cap, "invalid_skill_name");
        return -1;
    }
    if (code_has_danger(code)) {
        if (verify_out) snprintf(verify_out, verify_cap, "rejected_by_safety_scan");
        return -1;
    }

    /* Anti-spam deduplication: reuse existing skill with identical code or description */
    for (int i = 0; i < sb->cap; ++i) {
        const LilaSkill *ex = &sb->skills[i];
        if (!ex->active || !ex->verified) continue;
        if (strcmp(ex->name, sname) == 0) continue;
        if ((description && description[0] && str_eq_ci(ex->description, description)) ||
            file_matches_code(ex->path, code)) {
            if (verify_out && verify_cap > 0) {
                snprintf(verify_out, verify_cap, "reused_existing_skill:%s", ex->name);
            }
            return 0;
        }
    }

    const char *slang = (lang && strcmp(lang, "sh") == 0) ? "sh" : "python";
    const char *ext = (strcmp(slang, "sh") == 0) ? "sh" : "py";
    char spath[512];
    snprintf(spath, sizeof(spath), "%.440s/%s.%s", sb->skills_dir, sname, ext);
    ensure_dir(sb->skills_dir);

    FILE *f = fopen(spath, "wb");
    if (!f) {
        if (verify_out) snprintf(verify_out, verify_cap, "failed_to_write_skill_file");
        return -1;
    }
    fwrite(code, 1, strlen(code), f);
    fclose(f);

    /* Sandbox verification run (--self-test) */
    const char *interp = (strcmp(slang, "sh") == 0) ? "/bin/sh" : "python3";
    const char *sandbox_script = "/lila_skill_verify.py";
    const char *argv[4] = { interp, spath, "--self-test", NULL };
    LilaExecRequest req;
    memset(&req, 0, sizeof(req));
    req.argv = argv;
    req.cwd = NULL;
    req.ro_bind_source = spath;
    req.ro_bind_target = sandbox_script;
    req.timeout_ms = 8000u;
    req.max_bytes = 8192u;
    req.require_bwrap = 0;
    (void)iso;

    char out[4096] = {0};
    LilaExecResult res;
    memset(&res, 0, sizeof(res));
    int erc = lila_sandbox_exec(&req, out, sizeof(out), &res);
    if (verify_out && verify_cap > 0) {
        snprintf(verify_out, verify_cap, "%s", out[0] ? out : "(no output)");
    }
    if (erc != 0 || res.exit_code != 0 || res.timed_out) {
        remove(spath);
        return -1;
    }

    int slot = -1;
    for (int i = 0; i < sb->cap; ++i) {
        if (sb->skills[i].active && strcmp(sb->skills[i].name, sname) == 0) {
            slot = i;
            break;
        }
        if (slot < 0 && !sb->skills[i].active) slot = i;
    }
    if (slot < 0) {
        int old_cap = sb->cap;
        if (skills_ensure_cap(sb, old_cap + 1) != 0) {
            if (verify_out && verify_cap > 0) {
                snprintf(verify_out, verify_cap, "skill_book_oom");
            }
            remove(spath);
            return -2;
        }
        slot = old_cap;
    }

    LilaSkill *s = &sb->skills[slot];
    if (!s->active) sb->count++;
    memset(s, 0, sizeof(*s));
    s->active = 1;
    snprintf(s->name, sizeof(s->name), "%s", sname);
    snprintf(s->lang, sizeof(s->lang), "%s", slang);
    snprintf(s->path, sizeof(s->path), "%s", spath);
    snprintf(s->description, sizeof(s->description), "%s",
             (description && description[0]) ? description : "Dynamic sandbox-verified skill");
    s->verified = 1;
    snprintf(s->host_path, sizeof(s->host_path), "%s", spath);
#ifndef _WIN32
    struct stat pst;
    if (stat("/mnt/c/Users/Public", &pst) == 0 && S_ISDIR(pst.st_mode)) {
        mkdir("/mnt/c/Users/Public/LilaSkills", 0755);
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "/mnt/c/Users/Public/LilaSkills/%s.%s", sname, ext);
        FILE *mf = fopen(mpath, "wb");
        if (mf) {
            fwrite(code, 1, strlen(code), mf);
            fclose(mf);
            snprintf(s->host_path, sizeof(s->host_path), "C:\\Users\\Public\\LilaSkills\\%s.%s", sname, ext);
        }
    }
#endif
    save_skills_tsv(sb);
    return 0;
}

int lila_skills_run(
    LilaSkillBook *sb,
    const LilaHostIsolation *iso,
    const char *name,
    const char *arg_str,
    char *out,
    size_t out_cap
) {
    if (!sb || !name || !out || out_cap == 0) return -1;
    char sname[48];
    if (sanitize_skill_name(name, sname) != 0) return -1;

    LilaSkill *s = NULL;
    for (int i = 0; i < sb->cap; ++i) {
        if (sb->skills[i].active && strcmp(sb->skills[i].name, sname) == 0) {
            s = &sb->skills[i];
            break;
        }
    }
    if (!s || !s->verified) {
        snprintf(out, out_cap, "skill_not_found_or_unverified");
        return -1;
    }

    const char *interp = (strcmp(s->lang, "sh") == 0) ? "/bin/sh" : "python3";
    const char *sandbox_script = "/lila_skill_run.py";
    const char *argv[4] = { interp, s->path, (arg_str && arg_str[0]) ? arg_str : NULL, NULL };
    LilaExecRequest req;
    memset(&req, 0, sizeof(req));
    req.argv = argv;
    req.cwd = NULL;
    req.ro_bind_source = s->path;
    req.ro_bind_target = sandbox_script;
    req.timeout_ms = 12000u;
    req.max_bytes = out_cap;
    req.require_bwrap = 0;
    (void)iso;

    LilaExecResult res;
    memset(&res, 0, sizeof(res));
    int rc = lila_sandbox_exec(&req, out, out_cap, &res);
    if (rc == 0 && res.exit_code == 0) {
        s->runs++;
        save_skills_tsv(sb);
        return 0;
    }
    return -1;
}

int lila_skills_remove(LilaSkillBook *sb, const char *name) {
    if (!sb || !name) return -1;
    char sname[48];
    if (sanitize_skill_name(name, sname) != 0) return -1;
    for (int i = 0; i < sb->cap; ++i) {
        if (sb->skills[i].active && strcmp(sb->skills[i].name, sname) == 0) {
            if (sb->skills[i].path[0]) remove(sb->skills[i].path);
            memset(&sb->skills[i], 0, sizeof(sb->skills[i]));
            if (sb->count > 0) sb->count--;
            save_skills_tsv(sb);
            return 0;
        }
    }
    return -1;
}

int lila_skills_get_host_path(const LilaSkillBook *sb, const char *name,
                              char *out_lang, size_t lang_cap,
                              char *out_path, size_t path_cap) {
    if (!sb || !name) return -1;
    char sname[48];
    if (sanitize_skill_name(name, sname) != 0) return -1;
    for (int i = 0; i < sb->cap; ++i) {
        const LilaSkill *s = &sb->skills[i];
        if (s->active && s->verified && strcmp(s->name, sname) == 0) {
            if (out_lang && lang_cap > 0) snprintf(out_lang, lang_cap, "%s", s->lang);
            const char *hp = s->host_path[0] ? s->host_path : s->path;
            if (out_path && path_cap > 0) snprintf(out_path, path_cap, "%s", hp);
            return 0;
        }
    }
    return -1;
}

static void esc_json(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; src && src[i] && o + 2 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c >= 0x20) { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
}

int lila_skills_list_json(const LilaSkillBook *sb, char *out, size_t cap) {    if (!sb || !out || cap == 0) return -1;
    size_t o = (size_t)snprintf(
        out, cap,
        "{\"skill_book_protocol\":\"1) Check existing tools/skills first; "
        "2) If missing, author a self-testing Python/sh script via skill_author; "
        "3) Sandbox verifies exit_code==0 before registering; "
        "4) Run anytime via skill_run.\",\"count\":%d,\"skills\":[",
        sb->count
    );
    int first = 1;
    for (int i = 0; i < sb->cap && o + 256 < cap; ++i) {
        const LilaSkill *s = &sb->skills[i];
        if (!s->active) continue;
        char de[256];
        esc_json(s->description, de, sizeof(de));
        o += (size_t)snprintf(
            out + o, cap - o,
            "%s{\"name\":\"%s\",\"lang\":\"%s\",\"verified\":%s,\"runs\":%d,\"description\":\"%s\"}",
            first ? "" : ",", s->name, s->lang, s->verified ? "true" : "false", s->runs, de
        );
        first = 0;
    }
    if (o + 3 < cap) {
        out[o++] = ']';
        out[o++] = '}';
        out[o] = '\0';
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Dynamic tool catalog: promote a verified skill into a model tool   */
/* ------------------------------------------------------------------ */

static int skill_tool_name(const char *skill_name, char out[64]) {
    char sname[48];
    if (sanitize_skill_name(skill_name, sname) != 0) return -1;
    /* Hyphens are not valid in provider function names; use underscores. */
    for (char *p = sname; *p; ++p) if (*p == '-') *p = '_';
    snprintf(out, 64, "skill_%.48s", sname);
    return 0;
}

int lila_skills_promote_to_tool(const LilaSkillBook *sb, const char *name,
                                const char *description, char *out_tool_name,
                                size_t tool_name_cap, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (out_tool_name && tool_name_cap) out_tool_name[0] = '\0';
    if (!sb || !name || !name[0]) {
        if (err && err_cap) snprintf(err, err_cap, "invalid_name");
        return -1;
    }
    char sname[48];
    if (sanitize_skill_name(name, sname) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "invalid_name");
        return -1;
    }
    const LilaSkill *found = NULL;
    for (int i = 0; i < sb->cap; ++i) {
        const LilaSkill *s = &sb->skills[i];
        if (s->active && s->verified && strcmp(s->name, sname) == 0) { found = s; break; }
    }
    if (!found) {
        if (err && err_cap) snprintf(err, err_cap, "skill_not_found_or_unverified");
        return -2;
    }
    char tname[64];
    if (skill_tool_name(sname, tname) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "invalid_tool_name");
        return -1;
    }
    if (!sb->tsv_path[0]) {
        if (err && err_cap) snprintf(err, err_cap, "no_store_path");
        return -1;
    }
    char tools_path[560];
    snprintf(tools_path, sizeof(tools_path), "%s", sb->tsv_path);
    char *slash = strrchr(tools_path, '/');
    if (slash) snprintf(slash + 1, sizeof(tools_path) - (size_t)(slash + 1 - tools_path), "dynamic_tools.tsv");

    /* Load existing entries so promotion of an existing tool updates it in place. */
    char lines[128][640];
    int nlines = 0;
    FILE *rf = fopen(tools_path, "rb");
    if (rf) {
        char line[1024];
        while (fgets(line, sizeof(line), rf) && nlines < 128) {
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (!l) continue;
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            if (strcmp(line, tname) == 0) continue;
            *tab = '\t';
            snprintf(lines[nlines], sizeof(lines[nlines]), "%.600s", line);
            nlines++;
        }
        fclose(rf);
    }
    char desc[160];
    snprintf(desc, sizeof(desc), "%s", (description && description[0]) ? description : found->description);
    for (char *p = desc; *p; ++p) if (*p == '\t' || *p == '\n' || *p == '\r') *p = ' ';
    snprintf(lines[nlines], sizeof(lines[nlines]), "%s\t%s\t%s\t%.150s", tname, sname, found->lang, desc);
    nlines++;

    FILE *wf = fopen(tools_path, "wb");
    if (!wf) {
        if (err && err_cap) snprintf(err, err_cap, "failed_to_write_tool_catalog");
        return -1;
    }
    for (int i = 0; i < nlines; ++i) fprintf(wf, "%s\n", lines[i]);
    fclose(wf);
    if (out_tool_name && tool_name_cap) snprintf(out_tool_name, tool_name_cap, "%s", tname);
    return 0;
}

int lila_skills_demote_tool(LilaSkillBook *sb, const char *name) {
    if (!sb || !name || !name[0] || !sb->tsv_path[0]) return -1;
    char tname[64];
    if (name[0] && strncmp(name, "skill_", 6) == 0) {
        snprintf(tname, sizeof(tname), "%.63s", name);
    } else if (skill_tool_name(name, tname) != 0) {
        return -1;
    }
    char tools_path[560];
    snprintf(tools_path, sizeof(tools_path), "%s", sb->tsv_path);
    char *slash = strrchr(tools_path, '/');
    if (slash) snprintf(slash + 1, sizeof(tools_path) - (size_t)(slash + 1 - tools_path), "dynamic_tools.tsv");

    char lines[128][640];
    int nlines = 0, removed = 0;
    FILE *rf = fopen(tools_path, "rb");
    if (!rf) return -1;
    char line[1024];
    while (fgets(line, sizeof(line), rf) && nlines < 128) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        if (strcmp(line, tname) == 0) { removed++; continue; }
        *tab = '\t';
        snprintf(lines[nlines], sizeof(lines[nlines]), "%.600s", line);
        nlines++;
    }
    fclose(rf);
    if (!removed) return -1;
    FILE *wf = fopen(tools_path, "wb");
    if (!wf) return -1;
    for (int i = 0; i < nlines; ++i) fprintf(wf, "%s\n", lines[i]);
    fclose(wf);
    /* Also delete the saved skill script so a demoted tool cannot run. */
    (void)lila_skills_remove(sb, name[0] && strncmp(name, "skill_", 6) == 0 ? name + 6 : name);
    return 0;
}
