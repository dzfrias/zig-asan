#include <setjmp.h>
#include <stdio.h>

int *addr;

/// Helper function to ensure that the compiler creates a stack frame for the
/// calling function.
__attribute__((always_inline)) void ensure_stack_frame() {
  int a;
  int b;
  int *A = (&a);
  int *B = (&b);
  *A = *B;
}

__attribute__((noinline)) void f3(jmp_buf buf) {
  ensure_stack_frame();
  int c;
  addr = &c;
  longjmp(buf, 1);
}

__attribute__((noinline)) void f2(jmp_buf buf) {
  ensure_stack_frame();
  f3(buf);
}

__attribute__((noinline)) void f1(jmp_buf buf) {
  ensure_stack_frame();
  f2(buf);
}

__attribute__((noinline)) void trigger_report() {
  ensure_stack_frame();
  printf("this should trigger a report (should not print): %d\n", *addr);
}

int main() {
  static jmp_buf buf;
  if (!setjmp(buf)) {
    f1(buf);
  } else {
    trigger_report();
  }
  return 0;
}
