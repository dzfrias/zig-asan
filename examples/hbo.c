#include <stdlib.h>

int main() {
  char *p = malloc(7);
  p[7] = 10;
  free(p);
  return 0;
}
