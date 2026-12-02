const std = @import("std");
const Translator = @import("translate_c").Translator;

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const translate_c = b.dependency("translate_c", .{});
    const translator: Translator = .init(translate_c, .{
        .c_source_file = if (target.result.os.tag.isDarwin())
            b.path("src/c/darwin.h")
        else if (target.result.os.tag == .linux)
            b.path("src/c/linux.h")
        else
            b.path("src/c/fallback.h"),
        .target = target,
        .optimize = optimize,
    });

    const mod = b.addModule("asan", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{
                .name = "c",
                .module = translator.mod,
            },
        },
    });

    const lib = b.addLibrary(.{
        .name = "asan",
        .root_module = mod,
        .linkage = .dynamic,
    });
    b.installArtifact(lib);

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
}
