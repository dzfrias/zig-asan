#include <stdlib.h>

int main() {
  char *p = malloc(7);
  free(p);
  p[0] = 10;
  return 0;
}
