/*
 * lila_runtime_lock.c — Pure C11 Exclusive Runtime Lock
 */

#include "lila_runtime_lock.h"
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

int lila_runtime_lock_acquire(LilaRuntimeLock *lk, const char *lock_path) {
    if (!lk) return -1;
    memset(lk, 0, sizeof(*lk));
    lk->fd = -1;

#ifdef _WIN32
    (void)lock_path;
    HANDLE m = CreateMutexA(NULL, FALSE, "Local\\LilaRuntimeExclusiveLockC11");
    if (!m || GetLastError() == ERROR_ALREADY_EXISTS) {
        if (m) CloseHandle(m);
        return -1;
    }
    lk->win_mutex = (void *)m;
    lk->held = 1;
    return 0;
#else
    if (!lock_path || !lock_path[0]) return -1;
    int fd = open(lock_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        return -1;
    }
    lk->fd = fd;
    lk->held = 1;
    return 0;
#endif
}

void lila_runtime_lock_release(LilaRuntimeLock *lk) {
    if (!lk || !lk->held) return;
#ifdef _WIN32
    if (lk->win_mutex) { CloseHandle((HANDLE)lk->win_mutex); lk->win_mutex = NULL; }
#else
    if (lk->fd >= 0) { flock(lk->fd, LOCK_UN); close(lk->fd); lk->fd = -1; }
#endif
    lk->held = 0;
}
