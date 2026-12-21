// Linux timer for the comparison scripts. Match the four GNU time fields
// they consume, with sub-centisecond resolution even for short utilities.
#define _GNU_SOURCE
#include <spawn.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>

int main(int argc, char **argv) {
    FILE *out = stderr;
    if (argc > 3 && !strcmp(argv[1], "-o")) {
        out = fopen(argv[2], "we");
        if (!out) { perror(argv[2]); return 1; }
        argv += 2;
    }
    if (!argv[1]) return 1;
    struct timespec start, end;
    struct rusage usage;
    pid_t pid;
    int status;
    clock_gettime(CLOCK_MONOTONIC, &start);
    int err = posix_spawnp(&pid, argv[1], NULL, NULL, argv + 1, environ);
    if (err) { fprintf(stderr, "%s: %s\n", argv[1], strerror(err)); return 1; }
    while (wait4(pid, &status, 0, &usage) < 0) {
        if (errno != EINTR) { perror("wait4"); return 1; }
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    fprintf(out, "\nElapsed (wall clock) time (h:mm:ss or m:ss): %.9f\n",
            end.tv_sec - start.tv_sec + (end.tv_nsec - start.tv_nsec) * 1e-9);
    fprintf(out, "User time (seconds): %ld.%06ld\n", usage.ru_utime.tv_sec, usage.ru_utime.tv_usec);
    fprintf(out, "System time (seconds): %ld.%06ld\n", usage.ru_stime.tv_sec, usage.ru_stime.tv_usec);
    fprintf(out, "Maximum resident set size (kbytes): %ld\n", usage.ru_maxrss);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
