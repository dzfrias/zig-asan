#include <stdint.h>

int *nice(int x) {
  int a = x + 1;
  int b = x + 2;
  int *pa = &a;
  int *pb = &b;
  int result = *pa + *pb;
  return &result;
}

int main(void) {
  int *z = nice(1);
  *z = 0;
  return 0;
}
