#include <mach-o/getsect.h>
// HACK: C translation doesn't work without this because Objective-C style
// function pointers (i.e. "(^fn)") are used when __BLOCKS__ is defined.
#undef __BLOCKS__
#include <malloc/malloc.h>
#include <pthread.h>
