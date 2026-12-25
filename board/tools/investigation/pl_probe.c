// Times reads of a PL register (the AXI interrupt controller's status register, ISR at 0x80000000: reading it has no
// side effect) while the DPU runs. If such a read sometimes takes ~250 ms, the whole-board stops come from the
// PS -> PL register path, not from DDR bandwidth. Only valid while the DPU overlay is loaded.
//   gcc -O2 -o pl_probe pl_probe.c     ./pl_probe <seconds> [address]
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char** argv) {
  const unsigned long addr = argc > 2 ? strtoul(argv[2], 0, 16) : 0x80000000UL;
  int fd = open("/dev/mem", O_RDONLY | O_SYNC);
  volatile uint32_t* r = (volatile uint32_t*)mmap(0, 4096, PROT_READ, MAP_SHARED, fd, addr & ~0xFFFUL);
  if (r == MAP_FAILED) { perror("mmap"); return 1; }
  r += (addr & 0xFFF) / 4;
  cpu_set_t c; CPU_ZERO(&c); CPU_SET(2, &c); sched_setaffinity(0, sizeof c, &c);
  struct sched_param p = {.sched_priority = 40}; sched_setscheduler(0, SCHED_FIFO, &p);
  const double end = now() + atof(argv[1]);
  long n = 0, n1 = 0, n20 = 0; double worst = 0, sum = 0;
  struct timespec us = {0, 200000};
  while (now() < end) {
    double t0 = now(); (void)*r; double dt = (now() - t0) * 1e3;
    n++; sum += dt; if (dt > 1) n1++; if (dt > 20) { n20++; fprintf(stderr, "slow read %.3f %.1f ms\n", t0, dt); }
    if (dt > worst) worst = dt;
    nanosleep(&us, 0);
  }
  printf("PL reads: %ld, mean %.4f ms, >1 ms: %ld, >20 ms: %ld, longest %.1f ms\n", n, sum / n, n1, n20, worst);
}
