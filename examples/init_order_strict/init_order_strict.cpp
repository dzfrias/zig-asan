#include <cstdio>

extern int y;

void __attribute__((constructor)) ctor() { printf("%d\n", y); }

int main() {
  // ASan should have caused an exit before main runs.
  printf("PASS\n");
  return 0;
}
