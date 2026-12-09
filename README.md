# Zig AddressSanitizer

This repository holds a Zig implementation of
[AddressSanitizer](https://clang.llvm.org/docs/AddressSanitizer.html), a fast
memory error checker. As far as I know, it is the only non-LLVM implementation
of the AddressSanitizer runtime.

Currently, macOS and Linux are supported. If you're curious about how it works,
you can read my series of my blog posts covering AddressSanitizer internals
[starting here](https://dzfrias.dev/blog/asan-zig-0/)!

## Usage

Zig AddressSanitizer uses Zig 0.17.1. Here is a quick example you can run on
your machine to test the library:

```
$ git clone https://github.com/dzfrias/zig-asan
$ cd zig-asan
$ zig build
$ zig cc examples/uaf.c -o uaf -fsanitize=address -Lzig-out/lib -lasan
$ ./uaf  # should print a nice error report!
```

A variety of kinds of memory errors that Zig AddressSanitizer can catch live in
the [`examples/`](/examples) directory.

## Features

The following kinds of errors can be caught:

- Out-of-bounds accesses to heap, stack, and globals
- Use-after-free
- Use-after-return with `ASAN_OPTIONS=detect_stack_use_after_return=1`
- Use-after-scope
- Double free
- Invalid free
- [Static initialization order fiascos](https://isocpp.org/wiki/faq/ctors#static-init-order)

Here is a table of runtime options supported via the `ASAN_OPTIONS` environment
variable:

| Name                            | Default | Description                                                                                                                                                     |
| ------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `detect_stack_use_after_return` | 1       | Set to enable detection of use-after-return bugs. This can incur a performance cost.                                                                            |
| `quarantine_size_mb`            | 256     | Maximum size of quarantine before re-using old memory. In certain cases, increasing this value will increase the likelihood of detecting a use-after-free.      |
| `malloc_context_size`           | 32      | Maximum number of stack frames to print when dumping allocation origins.                                                                                        |
| `check_initialization_order`    | 1       | Set to check that dynamically initialized globals do not access uninitialized globals. This can incur a slight startup overhead.                                |
| `strict_init_order`             | 0       | Set to check that dynamically initialized globals cannot use globals from other modules at all. This option automatically implies `check_initialization_order`. |
| `use_madv_dontdump`             | 1       | Linux only. When aborting a program upon an error, set to not include [shadow memory](https://dzfrias.dev/blog/asan-zig-0/#shadow-memory) in the coredump.      |
| `serialize_errors`              | 0       | Set to serialize errors in the [ZON](https://ziglang.org/documentation/0.17.1/std/#std.zon) format instead of nicely formatting them. Useful for testing.       |

## Performance

Preliminary benchmarking shows similar or better performance than LLVM
AddressSanitizer, but I have not developed a robust set of benchmarks for a more
thorough evaluation.

Implementing features is currently taking precedence over performance work.

## License

This project falls under the [MIT License](/LICENSE.md).
