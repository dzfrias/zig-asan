#include <stdio.h>

int nice() {
  int *x;
  {
    int a = 0;
    printf("%d\n", a);
    x = &a;
  }
  printf("%d\n", *x);
}

int main() {
  nice();
  int *x;
  {
    int a = 0;
    printf("%d\n", a);
    x = &a;
  }
  printf("%d\n", *x);
  return 0;
}
