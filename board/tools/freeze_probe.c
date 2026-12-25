// Detects whole-board stops: a real-time thread sleeps 1 ms in a loop and reports every wake-up later than 20 ms.
// gcc -O2 -o freeze_probe freeze_probe.c -lpthread      ./freeze_probe <seconds>   (as root)
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char** argv) {
  struct sched_param p = {.sched_priority = 50};
  sched_setscheduler(0, SCHED_FIFO, &p);
  const double end = now() + atof(argv[1]);
  double last = now(), worst = 0;
  int n20 = 0, n100 = 0, n250 = 0;
  struct timespec ms = {0, 1000000};
  while (last < end) {
    nanosleep(&ms, NULL);
    double t = now(), gap = (t - last) * 1e3;
    if (gap > 20) n20++;
    if (gap > 100) { n100++; if (getenv("PROBE_LIST")) fprintf(stderr, "stop %.3f %.0f ms" "%c", t, gap, 10); }
    if (gap > 250) n250++;
    if (gap > worst) worst = gap;
    last = t;
  }
  printf("stops >20 ms: %d, >100 ms: %d, >250 ms: %d, longest %.0f ms\n", n20, n100, n250, worst);
}
