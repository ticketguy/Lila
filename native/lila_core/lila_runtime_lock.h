/*
 * lila_runtime_lock.h — Pure C11 Exclusive Runtime Lock (POSIX flock + Win32 Mutex)
 * Replaces `src/core/runtime_lock.py`.
 */

#ifndef LILA_RUNTIME_LOCK_H
#define LILA_RUNTIME_LOCK_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaRuntimeLock {
    int   fd;
    void *win_mutex;
    int   held;
} LilaRuntimeLock;

int  lila_runtime_lock_acquire(LilaRuntimeLock *lk, const char *lock_path);
void lila_runtime_lock_release(LilaRuntimeLock *lk);

#ifdef __cplusplus
}
#endif

#endif /* LILA_RUNTIME_LOCK_H */
