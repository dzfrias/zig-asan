#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static void *ptr;

void *worker1(void *arg) {
  free(ptr);
  return NULL;
}

void *worker2(void *arg) {
  free(ptr);
  return NULL;
}

int main(void) {
  pthread_t t1, t2;

  ptr = malloc(16);
  if (!ptr) {
    return 1;
  }

  pthread_create(&t1, NULL, worker1, NULL);
  pthread_create(&t2, NULL, worker2, NULL);

  pthread_join(t1, NULL);
  pthread_join(t2, NULL);

  return 0;
}
