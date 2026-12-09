/// Pure-Zig ASan runtime.
///
/// ## Design
///
/// Largely follows LLVM ASan's design. Allocation functions (`malloc`, `posix_memalign`, etc.) are
/// intercepted and call into the runtime's functions. Redzones are installed around heap allocations,
/// globals, and stack alloations (which is done by the instrumentation). 1/8 of the addressing space
/// is reserved for shadow memory (1 byte per 8 bytes of non-shadow memory), which the instrumented
/// code checks to detect if the corresponding 8 bytes of memory are poisoned or partially poisoned.
///
/// Stack UAR detection is possible with FakeStack, which maintains a bunch of stack frames that can
/// be requested by the instrumentation. Design of the FakeStack is nearly identical to LLVM ASan's
/// design because the instrumentation expects certain constructs to exist (such as the alive flag
/// pointer position, frame headers, and size classes).
///
/// Allocations are put into a quarantine queue to prevent memory re-use. It is possible to fully
/// prevent memory re-use, but to keep Zig ASan fast, we use LLVM's quarantine technique instead of
/// preventing re-use entirely.
///
/// The main Sanitizer struct is actually has a backing allocator. This has the advantage of making it
/// easy to test and experiment with, but has makes certain niceties impossible, such as knowing where
/// the allocator's allocation regions lie so we can poison that shadow memory by default (for example,
/// if using a slab allocator, the runtime could poison all of the allocated slabs even if user memory
/// isn't allocated there, which increases the chances of heap overflow detection past the redzones).
/// Everything is thread-safe, and if something is not fully lock-free it is lock-free the majority of
/// of the time
///
/// ## Runtime Options
///
/// Options can be configured via the ASAN_OPTIONS environment variable. So far implemented:
/// - detect_stack_use_after_return (default true): set to help detect stack UAR bugs
/// - quarantine_size_mb (default 256): max size of quarantine before allowing memory re-use
/// - malloc_context_size (default 32): max size of the stack trace for tracking allocation sources
/// - check_initialization_order (default true): set to check that dynamically initialized globals are
///   initialized in a defined way. Note that LLVM ASan defaults this option to false.
/// - strict_init_order (default false): set to make sure that dynamically initialized globals cannot
///   use globals from other modules at all. Stronger version of check_initialization_order.
/// - serialize_errors (default false): set to serialize errors in the ZON format.
/// - use_madv_dontdump (Linux, default true): set to use madvise with DONTDUMP advice on shadow
///   memory.
const std = @import("std");
const builtin = @import("builtin");
const c = @import("c");
const native_os = builtin.target.os.tag;
const mem = std.mem;
const heap = std.heap;
const assert = std.debug.assert;
const panic = std.debug.panic;
const panicExtra = std.debug.panicExtra;
const StackTrace = std.debug.StackTrace;

const Sanitizer = struct {
    shadow: ShadowMemory,
    io: std.Io,
    backing: mem.Allocator,
    /// Zig ASan, like LLVM ASan, uses a quarantine to prevent immediate memory re-use by the
    /// backing allocator. However, it is possible to guarantee with certain allocators that
    /// memory is never re-used. But since ASan does take perforamnce into account, I think
    /// it is better to have this quarantine design as opposed to a strict no memory re-use
    /// policy.
    global_quarantine: Quarantine,
    tsd_key: TsdKey(TsdDtorContext),
    options: Options,

    // Context for the destructor of the TSD key
    const TsdDtorContext = struct {
        sanitizer: *Sanitizer,
        local_quarantine: *FastQuarantine,
    };

    /// Per-thread quarantine to keep deallocation operations lock-free
    threadlocal var local_quarantine: FastQuarantine = .empty;
    threadlocal var fake_stack: FakeStack = .default;
    threadlocal var fake_stack_gc: bool = false;

    /// TODO: we should decouple this from the Sanitizer struct... some of these fields
    /// are not relevant to the Sanitizer and are instead relevant to the runtime.
    pub const Options = struct {
        detect_stack_uar: bool = false,
        quarantine_size: usize = if (builtin.is_test) 1 << 11 else 1 << 28,
        malloc_context_size: usize = 32,
        check_global_init_order: bool = true,
        strict_global_init_order: bool = false,
        serialize_errors: bool = false,
        // Only Linux has this madvise option
        use_madv_dontdump: if (native_os == .linux) bool else void = if (native_os == .linux) true else {},
    };

    pub fn init(
        io: std.Io,
        backing: mem.Allocator,
        shadow: ShadowMemory,
        options: Options,
    ) !Sanitizer {
        return .{
            .io = io,
            .backing = backing,
            .shadow = shadow,
            .global_quarantine = .init(options.quarantine_size),
            .tsd_key = try TsdKey(TsdDtorContext).init(tsdDtor),
            .options = options,
        };
    }

    /// Global deinitialization
    pub fn deinit(self: *Sanitizer) void {
        // Flush the local quarantine and the corresponding batches
        const needs_free = local_quarantine.flush(self.io, self.backing, &self.global_quarantine) catch return;
        self.freeBatches(needs_free);
        // Flush the global quarantine.
        if (self.global_quarantine.flush(self.io, self.backing)) |batches| {
            self.freeBatches(batches);
        } else |err| {
            // Discard this error if we can't free the batches
            _ = err catch {};
        }
        self.global_quarantine.deinit(self.backing);
        fake_stack.deinit();
        local_quarantine.allocs.clearAndFree(self.backing);
        // Check this thread's TSD key to try to deallocate the context
        if (self.tsd_key.value()) |ctx_ptr| {
            self.backing.destroy(ctx_ptr);
        }
        self.tsd_key.deinit();
    }

    pub fn allocate(self: *Sanitizer, n: usize, user_alignment: mem.Alignment, ra: usize) mem.Allocator.Error![]u8 {
        const rz_size = computeRedzoneSize(n);
        const alignment = user_alignment.max(.fromByteUnits(rz_size));
        const unaligned_size = n + rz_size * 2;
        const aligned_size = alignment.forward(unaligned_size);
        // We have to do rawAlloc here to get runtime alignment (other methods are comptime)
        // We are requesting at least 16 alignment, so we should get back something that is 16
        // aligned.
        const alloc: [*]align(16) u8 = @alignCast(self.backing.rawAlloc(aligned_size, alignment, @returnAddress()) orelse return error.OutOfMemory);
        // Align the user allocation to the requested alignment (at least 16)
        const user_start: [*]align(16) u8 = @alignCast(mem.alignPointer(alloc[rz_size..], alignment.toByteUnits()) orelse
            return error.OutOfMemory);
        assert(user_alignment.check(@intFromPtr(user_start)));

        const addr_buf = try self.backing.alloc(usize, self.options.malloc_context_size);
        const stack_trace = std.debug.captureCurrentStackTrace(.{ .first_address = ra }, addr_buf);
        // NOTE: if this allocation turns out to be expensive, we could store a thin pointer to
        // addr_buf and thread_id instead of a TraceMetadata. We could also try allocating this
        // into a heap.MemoryPool.
        const stack_trace_ptr = try self.backing.create(AllocHeader.TraceMetadata);
        stack_trace_ptr.* = .{
            .stack_trace = stack_trace,
            .thread_id = std.Thread.getCurrentId(),
        };

        const chunk_ptr: *AllocHeader = .ofUnchecked(user_start);
        chunk_ptr.* = .init(user_alignment, n, stack_trace_ptr);

        const user_allocation = user_start[0..n];
        const rz_left_size = user_start - alloc;
        const rz_left = alloc[0..rz_left_size];
        // The left redzone should already be aligned to 8 in size because the minimum alignment
        // of our allocation is 8.
        assert(rz_left.len >= rz_size and rz_left.len % 8 == 0);
        const rz_right = user_start[n..aligned_size];
        assert(rz_right.len >= rz_size);
        self.setPoisoned(rz_left, .heap_redzone_left);
        self.setUnpoisoned(user_allocation);
        // Right redzone could not be a multiple of 8, in which case it should already be set to
        // poisoned by the user allocation `setPoisonValue` call. This also makes sure we're
        // poisoning a multiple of 8.
        const rz_right_unpoisoned = rz_right[rz_right.len % 8 ..];
        // alignCast is safe here because of the above comment
        self.setPoisoned(@alignCast(rz_right_unpoisoned), .heap_redzone_right);
        return user_allocation;
    }

    pub const FreeError = error{ DoubleFree, NotAllocated };
    pub fn free(self: *Sanitizer, ptr: [*]u8) FreeError!void {
        const header = AllocHeader.of(ptr) orelse {
            @branchHint(.unlikely);
            return error.NotAllocated;
        };
        try self.quarantine(header);
    }

    pub fn calloc(self: *Sanitizer, nmemb: usize, size: usize, alignment: mem.Alignment, ra: usize) mem.Allocator.Error![]u8 {
        const buf = try self.allocate(nmemb * size, alignment, ra);
        _ = real(.memset)(buf.ptr, 0, buf.len);
        return buf;
    }

    pub const ReallocateError = FreeError || mem.Allocator.Error;
    /// Not the same as POSIX realloc
    pub fn reallocate(self: *Sanitizer, old: [*]u8, new_size: usize, alignment: mem.Alignment, ra: usize) ReallocateError![]u8 {
        assert(new_size > 0);
        const header = AllocHeader.of(old) orelse {
            @branchHint(.unlikely);
            return error.NotAllocated;
        };
        const new = try self.allocate(new_size, alignment, ra);
        const user_alloc = header.userAlloc();
        const copy_size = @min(new_size, user_alloc.len);
        // Even if this is quarantined memory, we can still copy it because an error will be
        // returned when we try to quarantine this heaer.
        _ = real(.memcpy)(new.ptr, user_alloc.ptr, copy_size);
        try self.quarantine(header);
        return new;
    }

    pub fn poisonWithByte(self: *Sanitizer, byte: u8, addr: usize, size: usize) void {
        _ = self;
        const shadow_mem_ptr: [*]u8 = @ptrFromInt(addr);
        const shadow_mem = shadow_mem_ptr[0..size];
        _ = real(.memset)(shadow_mem.ptr, byte, size);
    }

    pub const MemcpyError = error{ WriteToPoisoned, ReadFromPoisoned, RegionsOverlap };
    pub fn memcpy(self: *Sanitizer, dst: [*]u8, src: [*]const u8, size: usize) MemcpyError!void {
        if (@intFromPtr(dst) + size > @intFromPtr(src) and @intFromPtr(src) + size > @intFromPtr(dst)) {
            return error.RegionsOverlap;
        }
        if (self.memoryIsPoisoned(dst[0..size]) != null) {
            return error.WriteToPoisoned;
        }
        if (self.memoryIsPoisoned(src[0..size]) != null) {
            return error.ReadFromPoisoned;
        }
        _ = real(.memcpy)(dst, src, size);
    }

    pub const MemsetError = error{WriteToPoisoned};
    pub fn memset(self: *Sanitizer, dst: [*]u8, byte: u8, size: usize) MemsetError!void {
        if (self.memoryIsPoisoned(dst[0..size]) != null) {
            return error.WriteToPoisoned;
        }
        _ = real(.memset)(dst, byte, size);
    }

    pub const MemmoveError = error{ WriteToPoisoned, ReadFromPoisoned };
    pub fn memmove(self: *Sanitizer, dst: [*]u8, src: [*]const u8, size: usize) MemmoveError!void {
        if (self.memoryIsPoisoned(dst[0..size]) != null) {
            return error.WriteToPoisoned;
        }
        if (self.memoryIsPoisoned(src[0..size]) != null) {
            return error.ReadFromPoisoned;
        }
        _ = real(.memmove)(dst, src, size);
    }

    pub fn cstring(self: *Sanitizer, src: [*]const u8) ?[]const u8 {
        var i: usize = 0;
        while (true) : (i += 1) {
            if (self.addressIsPoisoned(@intFromPtr(&src[i]))) {
                return null;
            }
            if (src[i] == 0) {
                break;
            }
        }
        const size = i + 1;
        return src[0..size];
    }

    pub fn allocStackFrame(self: *Sanitizer, comptime class: FakeStack.SizeClass, size: usize, fa: usize) ?[*]align(8) u8 {
        if (!self.options.detect_stack_uar) {
            return null;
        }
        if (fake_stack_gc) {
            var gc_frames = fake_stack.gc(self.backing, fa) catch return null;
            defer gc_frames.deinit(self.backing);
            for (gc_frames.items) |frame| {
                self.setPoisoned(frame.data, .stack_free);
            }
            fake_stack_gc = false;
        }
        const frame = (fake_stack.allocFrame(class, fa) catch return null) orelse return null;
        self.setPoisoned(frame.data, .stack_redzone_right);
        self.setUnpoisoned(frame.data[0..size]);
        self.initTsdDtor() catch {};
        return frame.data.ptr;
    }

    const FreeStackFrameError = error{NotAllocated};
    pub fn freeStackFrame(self: *Sanitizer, comptime class: FakeStack.SizeClass, frame_ptr: [*]u8) FreeStackFrameError!void {
        if (!self.options.detect_stack_uar) {
            return;
        }
        if (@intFromPtr(frame_ptr) % 8 != 0) {
            return error.NotAllocated;
        }
        const frame: FakeFrame = .{ .data = @alignCast(frame_ptr[0..class.size()]) };
        fake_stack.freeFrame(frame);
        assert(frame.data.len % 8 == 0);
        self.setPoisoned(frame.data, .stack_free);
    }

    /// This should be called when an abrupt stack switch has happened (i.e. something like longjmp).
    /// In such a scenario, we need to unpoison:
    /// 1. The CPU stack
    /// 2. Fake stack
    /// The CPU stack needs to be unpoisoned because the compiler instruments local variables with
    /// redzones. The fake stack needs to be "garbage collected" because it has fake frames that
    /// correspond to real CPU frames, and those CPU frames are now unreachable.
    pub fn unpoisonStacks(self: *Sanitizer, fa: usize) mem.Allocator.Error!void {
        const stack_bounds = try stackBounds();
        const top = stack_bounds.bottom + stack_bounds.size;
        const bottom = mem.alignBackward(usize, fa, heap.pageSize());
        assert(top >= bottom);
        // Should be aligned because the bottom is aligned to the page size
        const bottom_ptr: [*]align(8) u8 = @ptrFromInt(bottom);
        const size = top - bottom;
        // Unpoison the entire stack, from the current frame address up to the top. This will ensure
        // that any new frame that was jumped to using longjmp will not collide with old stack redzones
        // that the instrumentation might have set.
        self.setUnpoisoned(bottom_ptr[0..size]);
        if (self.options.detect_stack_uar) {
            fake_stack_gc = true;
        }
    }

    pub fn addressIsPoisoned(self: *Sanitizer, addr: usize) bool {
        const shadow_addr = self.shadow.toShadowAddress(addr);
        const shadow_ptr: *const PoisonValue = @ptrFromInt(shadow_addr);
        const shadow_value = shadow_ptr.*;
        const value: i8 = @bitCast(@backingInt(shadow_value));
        if (value != 0) {
            const last_accessed_byte = addr % 8;
            return last_accessed_byte >= value;
        }
        return false;
    }

    pub fn memoryIsPoisoned(self: *Sanitizer, memory: []const u8) ?[*]const u8 {
        if (memory.len == 0) {
            @branchHint(.unlikely);
            return null;
        }
        const addr = @intFromPtr(memory.ptr);
        for (addr..addr + memory.len) |a| {
            if (self.addressIsPoisoned(a)) {
                return @ptrFromInt(a);
            }
        }
        return null;
    }

    pub fn setUnpoisoned(self: *Sanitizer, memory: []align(8) const u8) void {
        if (memory.len == 0) {
            return;
        }
        const remainder = memory.len % 8;
        var shadow_mem = self.shadow.shadowMemory(memory);
        // Unpoison bytes of main memory (in multiple of 8)
        _ = real(.memset)(shadow_mem.ptr, @backingInt(PoisonValue.ok), shadow_mem.len - 1);
        // Set the tail to be partially poisoned
        shadow_mem[shadow_mem.len - 1] = @fromBackingInt(@intCast(@as(u8, @intCast(remainder))));
    }

    pub fn setPoisoned(self: *Sanitizer, memory: []align(8) const u8, poison: PoisonType) void {
        const shadow_mem = self.shadow.shadowMemory(memory);
        _ = real(.memset)(shadow_mem.ptr, @backingInt(PoisonValue.poison(poison)), shadow_mem.len);
    }

    fn quarantine(self: *Sanitizer, header: *AllocHeader) FreeError!void {
        // Set the state to quarantined or early return if it's already being quarantined. This
        // needs to be done atomically so that we don't race in the case of a double free. We
        // use the acquire memory ordering to make sure the poisoning comes after this operation.
        if (header.state.cmpxchgStrong(.alive, .freed, .acquire, .monotonic)) |state| {
            return switch (state) {
                .freed => error.DoubleFree,
                .alive => unreachable,
            };
        }
        const user_alloc = header.userAlloc();
        self.setPoisoned(user_alloc, .heap_free);
        const needs_free = local_quarantine.addAlloc(self.io, self.backing, &self.global_quarantine, header) catch blk: {
            // Worse case, just free the allocation
            self.backing.free(header.fullAlloc());
            break :blk &.{};
        };
        // If we couldn't initialize it, just try again later
        self.initTsdDtor() catch {};
        self.freeBatches(needs_free);
    }

    fn freeBatches(self: *Sanitizer, batches: []const Quarantine.Batch) void {
        for (batches) |batch| {
            for (batch.allocs) |h| {
                const alloc = h.fullAlloc();
                assert(alloc.len % 8 == 0);
                self.setUnpoisoned(alloc);
                const buf_addrs_ptr: [*]usize = h.trace.stack_trace.return_addresses.ptr;
                self.backing.free(buf_addrs_ptr[0..self.options.malloc_context_size]);
                self.backing.destroy(h.trace);
                self.backing.free(alloc);
            }
            self.backing.free(batch.allocs);
        }
        self.backing.free(batches);
    }

    /// Initialize destructor for threadlocals. Can (and should) be called lazily.
    fn initTsdDtor(self: *Sanitizer) (error{TsdError} || mem.Allocator.Error)!void {
        // Initialize TSD key to call the local quarantine destructor if necessary
        if (self.tsd_key.value() == null) {
            // If we can't create a new context, just return to try again later.
            const ctx = try self.backing.create(TsdDtorContext);
            errdefer self.backing.destroy(ctx);
            try self.tsd_key.setValue(ctx);
            ctx.* = .{
                .sanitizer = self,
                .local_quarantine = &local_quarantine,
            };
        }
    }

    /// Should run when a thread is exiting.
    fn tsdDtor(ctx: *TsdDtorContext) void {
        // Flush anything we have left. local_quarantine should point to this specific thread's
        // FastQuarantine. If not we have a race condition.
        const needs_free = ctx.local_quarantine.flush(
            ctx.sanitizer.io,
            ctx.sanitizer.backing,
            &ctx.sanitizer.global_quarantine,
        ) catch &.{};
        ctx.sanitizer.freeBatches(needs_free);
        fake_stack.deinit();
        ctx.local_quarantine.allocs.clearAndFree(ctx.sanitizer.backing);
        ctx.sanitizer.tsd_key.unsetValue() catch {};
        ctx.sanitizer.backing.destroy(ctx);
    }
};

const ShadowMemory = struct {
    /// Shadow memory start address
    start_addr: usize,
    /// This field makes it easy to test the sanitizer in constrained environments (not the whole
    /// address space like default ASan). Should always be zero in non-test environments because
    /// we want our shadow memory to cover the whole address space.
    base: if (builtin.is_test) usize else void = if (builtin.is_test) 0 else {},

    /// Get the corresponding shadow memory address
    pub fn toShadowAddress(self: *const ShadowMemory, addr: usize) usize {
        const a = if (builtin.is_test) addr - self.base else addr;
        return (a >> 3) + self.start_addr;
    }

    pub fn toRealAddress(self: *const ShadowMemory, shadow_addr: usize) usize {
        const base = if (builtin.is_test) self.base else 0;
        return base + ((shadow_addr - self.start_addr) << 3);
    }

    /// Get a shadow memory slice corresponding to main memory. Rounds up to next byte if memory
    /// is not a multiple of 8.
    pub fn shadowMemory(self: *ShadowMemory, memory: []align(8) const u8) []PoisonValue {
        const addr = @intFromPtr(memory.ptr);
        const shadow_addr = self.toShadowAddress(addr);
        // Every eight bytes of main memory is one byte of shadow memory
        const range = @divCeil(memory.len, 8);
        const shadow_ptr: [*]PoisonValue = @ptrFromInt(shadow_addr);
        return shadow_ptr[0..range];
    }
};

/// AllocHeader provides metadata at the end of the left redzone of an allocation. The layout
/// looks like this:
///
/// (L L L L ..) H H (U U U U ...) (R R R R ...)
/// ^ addr=a*2^k      ^ addr=(a+1)*2^k
///
/// where L is the left redzone, H is the AllocHeader, U is the user's allocation, and R is the
/// right redzone. We can get to the AllocHeader from a pointer to the user's allocation by
/// subtracting 16. The pointer to the header should be 16 aligned, which is possible by making
/// sure that the pointer to the user's allocation is 16 aligned (k >= 4). Furthermore, we impose
/// the left redzone and the AllocHeader in between two subsequent powers of two. This makes it
/// easy to get the start of the full allocation (by rounding down to the power of two).
const AllocHeader = struct {
    /// State of the allocation
    state: std.atomic.Value(State) = .init(.alive),
    packed_data: packed struct(u8) {
        user_alignment: mem.Alignment,
        // Extra bits to get this type to u8.
        // TODO: LLVM ASan uses these two bits for leak detection. We should support LSan
        _: u2 = 0,
    },
    // We can't use a u48 for this because we need alignments to work out so that this struct is 16
    // bytes
    user_size_high: u16,
    user_size_low: u32,
    trace: *const TraceMetadata,

    const State = enum(u8) {
        alive = 0,
        freed = 1,
    };

    const TraceMetadata = struct {
        stack_trace: StackTrace,
        thread_id: std.Thread.Id,
    };

    pub fn init(user_align: mem.Alignment, size: usize, stack_trace: *const TraceMetadata) AllocHeader {
        var header: AllocHeader = .{
            .packed_data = .{ .user_alignment = user_align },
            .user_size_high = undefined,
            .user_size_low = undefined,
            .trace = stack_trace,
        };
        header.setUserAllocSize(size);
        return header;
    }

    /// Get an AllocHeader from the start of the user region of an allocation. Checks that the
    /// AllocHeader satisfies basic requirements, and returns null if it does not.
    pub fn of(ptr: [*]u8) ?*AllocHeader {
        if (!mem.isAligned(@intFromPtr(ptr - 16), 16)) {
            return null;
        }
        const header: *AllocHeader = @ptrCast(@alignCast(ptr - 16));
        // Check that the user alignment matches the user pointer
        if (!header.packed_data.user_alignment.check(@intFromPtr(ptr))) {
            return null;
        }
        // TODO: is it legal to do @backingInt on an undefined enum value?
        if (@backingInt(header.state.raw) > 1) {
            return null;
        }
        const min_alloc_header: AllocHeader = comptime .init(.@"1", 1, undefined);
        const min_size = comptime min_alloc_header.fullAllocSize();
        if (header.fullAllocSize() < min_size) {
            return null;
        }
        return header;
    }

    // Same as `of` but without checks
    pub fn ofUnchecked(ptr: [*]align(16) u8) *AllocHeader {
        return @ptrCast(ptr - 16);
    }

    pub fn fullAllocSize(self: AllocHeader) usize {
        const rz_size = computeRedzoneSize(self.userAllocSize());
        const alignment = self.packed_data.user_alignment.max(.fromByteUnits(rz_size));
        const unaligned_size = self.userAllocSize() + rz_size * 2;
        const aligned_size = alignment.forward(unaligned_size);
        return aligned_size;
    }

    pub fn fullAlloc(self: *AllocHeader) []align(16) u8 {
        const rz_size = computeRedzoneSize(self.userAllocSize());
        const alignment = self.packed_data.user_alignment.max(.fromByteUnits(rz_size));
        const bytes_ptr: [*]u8 = @ptrCast(self);
        const bytes_addr = @intFromPtr(bytes_ptr);
        // Since the AllocHeader is in between subsequent powers of two, we can find the start
        // of the allocation by getting the previous address with that alignment.
        const start: [*]align(16) u8 = @ptrFromInt(alignment.backward(bytes_addr));
        const len = self.fullAllocSize();
        return start[0..len];
    }

    pub fn userAlloc(self: *AllocHeader) []align(16) u8 {
        const bytes_ptr: [*]align(16) u8 = @ptrCast(@alignCast(self));
        const alloc_start = bytes_ptr + 16;
        return alloc_start[0..self.userAllocSize()];
    }

    pub fn userAllocSize(self: AllocHeader) usize {
        const size_low: usize = @intCast(self.user_size_low);
        const size_high: usize = @intCast(self.user_size_high);
        return size_low | (size_high << 32);
    }

    fn setUserAllocSize(self: *AllocHeader, size: usize) void {
        assert(size <= std.math.maxInt(u48));
        self.user_size_low = @intCast(size & 0xFFFFFFFF);
        self.user_size_high = @intCast(size >> 32);
        assert(self.userAllocSize() == size);
    }
};

comptime {
    assert(@sizeOf(AllocHeader) == 16);
}

/// Byte value that lives in shadow memory and indicates the status of an 8 byte block of main
/// memory.
///
/// poisonK means the first K bytes of the corresponding block are not poisoned, and the other
/// 8 - K bytes at the tail are.
const PoisonValue = enum(u8) {
    ok = 0,
    poison1 = 1,
    poison2 = 2,
    poison3 = 3,
    poison4 = 4,
    poison5 = 5,
    poison6 = 6,
    poison7 = 7,
    // Mirrors https://github.com/llvm/llvm-project/blob/162f44c11fafa1f4ce546f8ed22402e5d9bbc2aa/compiler-rt/lib/asan/asan_internal.h#L141
    // We need to mirror LLVM ASan because instrumentation sometimes depends on these values
    heap_redzone_left = 0xfa,
    heap_redzone_right = 0xff,
    heap_free = 0xfd,
    stack_redzone_left = 0xf1,
    stack_redzone_mid = 0xf2,
    stack_redzone_right = 0xf3,
    stack_free = 0xf5,
    init_order = 0xf6,
    scope_free = 0xf8,
    global_redzone = 0xf9,
    // TODO
    _,

    pub fn isPartialPoison(value: PoisonValue) bool {
        return @as(i8, @bitCast(@backingInt(value))) > 0;
    }

    pub fn isFullPoison(value: PoisonValue) bool {
        return @as(i8, @bitCast(@backingInt(value))) < 0;
    }

    pub fn poison(poison_type: PoisonType) PoisonValue {
        return @fromBackingInt(@intCast(@backingInt(poison_type)));
    }
};

/// `PoisonValue` but restricted to only full-poison fields.
const PoisonType = blk: {
    const info = @typeInfo(PoisonValue).@"enum";
    var field_names: [info.field_values.len][]const u8 = undefined;
    var field_values: [info.field_values.len]u8 = undefined;
    var i = 0;
    for (info.field_names, info.field_values) |field_name, field_value| {
        // Leading bit indicates that if is a full poison
        if ((field_value & 0x80) == 0) {
            continue;
        }
        field_names[i] = field_name;
        field_values[i] = field_value;
        i += 1;
    }
    break :blk @Enum(u8, .nonexhaustive, field_names[0..i], field_values[0..i]);
};

/// Global quarantine for allocations. Thread-safe but not lock free. Does not actually free any
/// memory.
const Quarantine = struct {
    size: usize = 0,
    queue: std.Deque(Batch) = .empty,
    mutex: std.Io.Mutex = .init,
    evict_limit: usize,

    const Batch = struct {
        allocs: []const *AllocHeader,
        size: usize,
    };

    pub fn init(evict_limit: usize) Quarantine {
        return .{ .evict_limit = evict_limit };
    }

    pub fn deinit(self: *Quarantine, gpa: mem.Allocator) void {
        if (!self.mutex.tryLock()) {
            // A thread is holding this mutex... we should just quit to avoid undefined behavior.
            // The memory will leak
            return;
        }
        self.size = 0;
        self.queue.deinit(gpa);
        self.mutex = .init;
    }

    /// Flush all remaining allocations. Caller owns all memory.
    pub fn flush(self: *Quarantine, io: std.Io, gpa: mem.Allocator) mem.Allocator.Error![]const Batch {
        self.mutex.lock(io) catch @panic("mutex lock should not be cancelled");
        defer self.mutex.unlock(io);
        var freed: std.ArrayList(Batch) = .empty;
        errdefer freed.deinit(gpa);
        while (self.queue.popFront()) |batch| {
            try freed.append(gpa, batch);
            self.size -= batch.size;
        }
        assert(self.size == 0);
        return try freed.toOwnedSlice(gpa);
    }

    /// Caller owns returned batches.
    pub fn batchReceive(
        self: *Quarantine,
        io: std.Io,
        gpa: mem.Allocator,
        batch: Batch,
    ) mem.Allocator.Error![]const Batch {
        self.mutex.lock(io) catch @panic("mutex lock should not be cancelled");
        defer self.mutex.unlock(io);
        try self.queue.pushBack(gpa, batch);
        self.size += batch.size;
        var freed: std.ArrayList(Batch) = .empty;
        errdefer freed.deinit(gpa);
        while (self.size > self.evict_limit) {
            const front = self.queue.popFront() orelse break;
            self.size -= front.size;
            try freed.append(gpa, front);
        }
        return try freed.toOwnedSlice(gpa);
    }
};

/// Local quarantine for allocations. Not thread-safe. Does not actually free any memory.
const FastQuarantine = struct {
    size: usize = 0,
    allocs: std.ArrayList(*AllocHeader) = .empty,

    pub const empty: FastQuarantine = .{};

    /// Minimum size of the thread local quarantine before flushing to the global quarantine
    const flush_limit = if (builtin.is_test) 1 << 9 else 1 << 20; // 1MB

    /// Add an allocation to the fast quarantine. Adds to global quarantine and flushes if
    /// flush_limit is reached. Returns any batches that need to be freed. Caller owns all
    /// returned memory. Does not actually free anything.
    pub fn addAlloc(
        self: *FastQuarantine,
        io: std.Io,
        gpa: mem.Allocator,
        global: *Quarantine,
        header: *AllocHeader,
    ) mem.Allocator.Error![]const Quarantine.Batch {
        try self.allocs.append(gpa, header);
        self.size += header.fullAllocSize();
        if (self.size > flush_limit) {
            return self.flush(io, gpa, global);
        }
        return &.{};
    }

    pub fn flush(
        self: *FastQuarantine,
        io: std.Io,
        gpa: mem.Allocator,
        global: *Quarantine,
    ) mem.Allocator.Error![]const Quarantine.Batch {
        const allocs = try gpa.dupe(*AllocHeader, self.allocs.items);
        errdefer gpa.free(allocs);
        const freed = try global.batchReceive(io, gpa, .{
            .allocs = allocs,
            .size = self.size,
        });
        self.allocs.clearRetainingCapacity();
        self.size = 0;
        return freed;
    }
};

const FakeFrame = struct {
    /// Should be aligned to the frame's size class
    data: []align(8) u8,

    // Magic values that the instrumented code puts in the header of the stack frame. Should be kept
    // in sync with asan_internal.h
    pub const current_frame_magic = 0x41B58AB3;
    pub const retired_frame_magic = 0x45E0360E;

    /// Header that belongs at the start of every fake frame. Marked extern because the instrumented
    /// code modifies these fields.
    pub const Header = extern struct {
        /// Value that indicates if the frame is retired. Filled in by instrumentation.
        magic: usize,
        /// Pointer stack symbol info. Filled in by instrumentation.
        descr: [*c]const u8,
        /// Pointer to program counter on stack creation. Filled in by instrumentation.
        pc: usize,
        /// Address of the native (not fake) stack frame that corresponds to this fake frame.
        /// Not filled in by instrumentation.
        real_stack: usize,
    };

    pub fn header(self: FakeFrame) *Header {
        return @ptrCast(self.data.ptr);
    }

    pub fn headerConst(self: *const FakeFrame) *const Header {
        return @ptrCast(self.data.ptr);
    }

    /// Flag that marks if a frame can be garbage collected.
    pub const Flag = enum(u8) {
        in_use = 1,
        unused = 0,

        /// Every frame should have at least one usize of space for a pointer to the corresponding
        /// flag, stored at the rightmost end of the frame.
        pub fn saved(frame: []align(8) u8) **Flag {
            // Frame should be a proper size class
            const size = frame.len;
            const saved_flag_byte_ptr: *align(8) [@sizeOf(usize)]u8 = @ptrCast(@alignCast(frame[size - @sizeOf(usize) .. size]));
            return @ptrCast(saved_flag_byte_ptr);
        }
    };
};

const FakeStack = struct {
    /// Size of every stack per size class.
    stack_size: usize,
    /// The region is composed of 12 stacks. Each stack is `stack_size` large, and corresponds to one
    /// size class. For example, the first `stack_size` bytes is dedicated to `stack_size / 64` stack
    /// frames.
    region: []align(heap.page_size_min) u8 = undefined,
    /// Flags that correspond to stack frames (one flag per frame). Tracks if the corresponding frame
    /// is in use.
    flags: []align(heap.page_size_min) FakeFrame.Flag = undefined,
    /// Tracks if `region` and `flags` have been allocated. These allocations happen lazily because
    /// stack UAR detection is not always on.
    allocated: bool = false,

    const default_stack_size = 8 * 1024 * 1024;

    pub const default: FakeStack = .{ .stack_size = default_stack_size };

    /// Size class for stack framse. Size class zero is a 64-byte stack frame, and each frame by a
    /// power of two.
    pub const SizeClass = enum(u4) {
        @"0" = 0,
        @"1" = 1,
        @"2" = 2,
        @"3" = 3,
        @"4" = 4,
        @"5" = 5,
        @"6" = 6,
        @"7" = 7,
        @"8" = 8,
        @"9" = 9,
        @"10" = 10,
        @"11" = 11,

        const min_size_log2 = 6;
        const max_size_log2 = min_size_log2 + (@typeInfo(SizeClass).@"enum".field_values.len - 1);

        /// Return size in bytes of this size class
        pub inline fn size(class: SizeClass) usize {
            return @as(usize, 1) << (@as(u6, @backingInt(class)) + min_size_log2);
        }
    };

    pub fn allocFrame(self: *FakeStack, comptime class: SizeClass, fa: usize) mem.Allocator.Error!?FakeFrame {
        assert(self.stack_size % 8 == 0);
        if (!self.allocated) {
            @branchHint(.unlikely);
            try self.allocateStacks();
        }
        const frame_size = class.size();
        comptime assert(frame_size % 8 == 0);
        // Aligned because stack_size is a multiple of 8
        const size_class_region_start = self.stack_size * @backingInt(class);
        const size_class_region: []align(8) u8 = @alignCast(self.region[size_class_region_start .. size_class_region_start + self.stack_size]);
        const flags_class_start = self.countFramesCumulative(@backingInt(class));
        const flags_class = self.flags[flags_class_start .. flags_class_start + self.stack_size / frame_size];

        // Find first unused stack frame. There could be a different scheme for finding unused frames that
        // improve UAR detection rates (for example: something based on Lemire's "random" iteration order
        // algorithm), but a left-to-right search is nice because it keeps page usage low.
        const i = mem.findScalar(FakeFrame.Flag, flags_class, .unused) orelse return null;
        flags_class[i] = .in_use;
        const frame_data: []align(8) u8 = @alignCast(size_class_region[i * frame_size .. (i * frame_size) + frame_size]);
        const flag_ptr = &flags_class[i];
        const saved_flag: **FakeFrame.Flag = .saved(frame_data);
        saved_flag.* = flag_ptr;
        var frame: FakeFrame = .{ .data = frame_data };
        const header = frame.header();
        header.real_stack = fa;
        return frame;
    }

    pub fn freeFrame(self: *FakeStack, frame: FakeFrame) void {
        assert(self.allocated);
        const saved_flag: **FakeFrame.Flag = .saved(frame.data);
        saved_flag.*.* = .unused;
    }

    pub fn deinit(self: *FakeStack) void {
        if (!self.allocated) {
            return;
        }
        heap.PageAllocator.unmap(self.region);
        heap.PageAllocator.unmap(@ptrCast(self.flags));
        self.region = undefined;
        self.flags = undefined;
        self.allocated = false;
    }

    /// Garbage collect all frames no longer in the current stack. Useful after stack-breaking
    /// control flow like longjmp. Returns all frames collected.
    pub fn gc(self: *FakeStack, gpa: mem.Allocator, fa: usize) mem.Allocator.Error!std.ArrayList(FakeFrame) {
        var frames: std.ArrayList(FakeFrame) = .empty;
        errdefer frames.deinit(gpa);
        const stack_bounds = try stackBounds();
        const top = stack_bounds.bottom + stack_bounds.size;
        // Frame address should be within stack bounds
        assert(fa >= stack_bounds.bottom and fa < top);
        const info = @typeInfo(SizeClass).@"enum";
        inline for (0..info.field_values.len) |i| {
            const class: SizeClass = @fromBackingInt(@intCast(i));
            const frame_size = class.size();
            const flags_start = self.countFramesCumulative(i);
            const flags = self.flags[flags_start .. flags_start + self.stack_size / frame_size];
            var start: usize = 0;
            while (mem.findScalarPos(FakeFrame.Flag, flags, start, .in_use)) |pos| : (start = pos + 1) {
                const region: []align(8) u8 = @alignCast(self.region[self.stack_size * i ..]);
                const frame_data: []align(8) u8 = @alignCast(region[pos * frame_size .. (pos * frame_size) + frame_size]);
                const frame: FakeFrame = .{ .data = frame_data };
                const real_stack = frame.headerConst().real_stack;
                // Garbage collect when the fake frame's address is in this thread's stack bounds and
                // the address is unreachable (FakeFrame's frame address value is below the current
                // frame address).
                if (stack_bounds.bottom < real_stack and real_stack < fa) {
                    flags[pos] = .unused;
                    try frames.append(gpa, frame);
                }
            }
        }
        return frames;
    }

    pub fn sizeClassOfFrame(self: *FakeStack, frame_ptr: [*]align(8) u8) ?SizeClass {
        const normalized = frame_ptr - self.region.ptr;
        const class = normalized / self.stack_size;
        const info = @typeInfo(SizeClass).@"enum";
        if (class >= info.field_values.len) {
            return null;
        }
        return @fromBackingInt(@intCast(class));
    }

    fn allocateStacks(self: *FakeStack) mem.Allocator.Error!void {
        const region_len = self.stack_size * @typeInfo(SizeClass).@"enum".field_values.len;
        const region = heap.PageAllocator.map(region_len, .@"1") orelse return error.OutOfMemory;
        self.region = @alignCast(region[0..region_len]);
        // Get total number of frames across all size classes; one flag per frame
        const flags_len = self.countFramesCumulative(@typeInfo(SizeClass).@"enum".field_values.len + 1);
        // We use the raw page allocator map call because page_allocator will set the page to
        // undefined. Pages should be zeroed by default, and we rely on that behavior.
        const flags = heap.PageAllocator.map(flags_len, .fromByteUnits(heap.pageSize())) orelse return error.OutOfMemory;
        self.flags = @ptrCast(@alignCast(flags[0..flags_len]));
        self.allocated = true;
    }

    /// Get total number of frames per stack from size class 0 to size class n (exclusive).
    fn countFramesCumulative(self: *const FakeStack, comptime n: comptime_int) usize {
        const a = self.stack_size / SizeClass.@"0".size();
        const x = ((1 << (n + 1)) - 2);
        // This value should be equal to a * ((1 - (1/2)^{n}) / (1 - (1/2))).
        // This is just the geometric sum formula (the number of frames per size classes decreases
        // in a log2 manner).
        return (a * x) / (1 << n);
    }
};

/// Wrapper for thread-specific data and thread destructors.
fn TsdKey(comptime Context: type) type {
    return struct {
        pthread_key: std.c.pthread_key_t,

        const Self = @This();

        /// Destructor will only be called if data is set. This initialization should happen once
        /// (not per-thread).
        pub fn init(comptime dtor: fn (ctx: *Context) void) error{TsdError}!Self {
            var pthread_key: std.c.pthread_key_t = undefined;
            const wrapper = struct {
                fn f(raw_ctx: *anyopaque) callconv(.c) void {
                    dtor(@ptrCast(@alignCast(raw_ctx)));
                }
            }.f;
            const e = std.c.pthread_key_create(&pthread_key, &wrapper);
            if (e != .SUCCESS) {
                return error.TsdError;
            }
            return .{ .pthread_key = pthread_key };
        }

        /// Only safe to call this when there are no other usages of the key alive.
        pub fn deinit(self: *Self) void {
            _ = std.c.pthread_key_delete(self.pthread_key);
        }

        pub fn value(self: Self) ?*Context {
            return @ptrCast(@alignCast(std.c.pthread_getspecific(self.pthread_key)));
        }

        /// Set thread-specific context. Should run per-thread.
        pub fn setValue(self: Self, ctx: *Context) error{TsdError}!void {
            const rc = std.c.pthread_setspecific(self.pthread_key, ctx);
            if (rc != 0) {
                return error.TsdError;
            }
        }

        pub fn unsetValue(self: Self) error{TsdError}!void {
            const rc = std.c.pthread_setspecific(self.pthread_key, null);
            if (rc != 0) {
                return error.TsdError;
            }
        }
    };
}

const StackBounds = struct {
    bottom: usize,
    size: usize,
};

fn stackBounds() mem.Allocator.Error!StackBounds {
    const global = struct {
        var cached_bottom: std.atomic.Value(usize) = .init(0);
        var cached_size: std.atomic.Value(usize) = .init(0);
    };
    var bottom = global.cached_bottom.load(.unordered);
    var size = global.cached_size.load(.unordered);
    if (bottom > 0 and size > 0) {
        return .{ .bottom = bottom, .size = size };
    }
    if (comptime native_os.isDarwin()) {
        if (size == 0) {
            size = c.pthread_get_stacksize_np(c.pthread_self());
            global.cached_size.store(size, .unordered);
        }
        if (bottom == 0) {
            const stackaddr = c.pthread_get_stackaddr_np(c.pthread_self());
            assert(stackaddr != null);
            const top = @intFromPtr(stackaddr);
            bottom = top - c.pthread_get_stacksize_np(c.pthread_self());
            assert(bottom % heap.pageSize() == 0);
            global.cached_bottom.store(bottom, .unordered);
        }
    } else if (comptime native_os == .linux) {
        var attr: c.pthread_attr_t = undefined;
        const result = c.pthread_attr_init(&attr);
        if (result == 0) {
            var stack_bottom: ?*anyopaque = undefined;
            // TODO: these might have useful error codes...
            _ = c.pthread_attr_getstack(&attr, &stack_bottom, &size);
            _ = c.pthread_attr_destroy(&attr);
            global.cached_size.store(size, .unordered);
            global.cached_bottom.store(@intFromPtr(stack_bottom), .unordered);
        } else if (result == @backingInt(std.c.E.NOMEM)) {
            // POSIX allows pthread_attr_init to return NOMEM
            return error.OutOfMemory;
        } else {
            panicExtra(@returnAddress(), "unknown pthread_attr_init error code: {}", .{result});
        }
    } else {
        @compileError("unsupported OS");
    }
    return .{ .bottom = bottom, .size = size };
}

fn computeRedzoneSize(n: usize) usize {
    return if (n <= (1 << 6) - 16)
        16
    else if (n <= (1 << 7) - 32)
        32
    else if (n <= (1 << 9) - 64)
        64
    else if (n <= (1 << 12) - 128)
        128
    else if (n <= (1 << 14) - 256)
        256
    else if (n <= (1 << 15) - 512)
        512
    else if (n <= (1 << 16) - 1024)
        1024
    else
        2048;
}

const SpinLock = enum(u8) {
    unlocked,
    locked,

    pub const init: SpinLock = .unlocked;

    pub fn lock(self: *SpinLock) void {
        while (@cmpxchgWeak(SpinLock, self, .unlocked, .locked, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    pub fn tryLock(self: *SpinLock) bool {
        return @cmpxchgStrong(SpinLock, self, .unlocked, .locked, .acquire, .monotonic) == null;
    }

    pub fn unlock(self: *SpinLock) void {
        @atomicStore(SpinLock, self, .unlocked, .release);
    }
};

// Beginning of runtime

/// Variable for checking if the runtime is initialized
var is_init: std.atomic.Value(bool) = .init(false);
/// Simple lock for initialization of the runtime. This lock is necessary before the global Io
/// instance is created, so we can't rely on the (better) std.Io.Mutex.
var init_lock: SpinLock = .init;
/// Use after calling `init`
var instance: *Sanitizer = undefined;
/// Part of the Darwin malloc zone API is force locking the allocator. This is how we do that.
var darwin_lock: SpinLock = .init;
var global_io: std.Io.Threaded = undefined;
var shadow_address: usize = undefined;
var detect_stack_uar: bool = undefined;

fn reserveShadow(start: usize, end: usize, options: *const Sanitizer.Options) ![]align(heap.page_size_min) PoisonValue {
    assert(start % heap.pageSize() == 0);
    assert((end + 1) % heap.pageSize() == 0);
    const length = end - start + 1;
    const ptr: [*]align(heap.page_size_min) u8 = @ptrFromInt(start);
    const rc = std.c.mmap(
        ptr,
        length,
        .{ .READ = true, .WRITE = true },
        .{
            .TYPE = .PRIVATE,
            .FIXED = true,
            .ANONYMOUS = true,
            .NORESERVE = true,
        },
        -1,
        0,
    );
    if (rc == std.c.MAP_FAILED) {
        return error.MapFailed;
    }
    const region_ptr: [*]align(heap.page_size_min) PoisonValue = @ptrCast(@alignCast(rc));
    const region = region_ptr[0..length];
    if (native_os == .linux and options.use_madv_dontdump) {
        // Don't dump shadow memory. This can take a very long time on Linux
        _ = std.c.madvise(region.ptr, region.len, std.c.MADV.DONTDUMP);
    }
    return region;
}

fn protectShadowGap(start: usize, end: usize, options: *const Sanitizer.Options) !void {
    const length = end - start + 1;
    const ptr: [*]align(heap.page_size_min) u8 = @ptrFromInt(start);
    const rc = std.c.mmap(
        ptr,
        length,
        .{ .READ = false, .WRITE = false },
        .{
            .TYPE = .PRIVATE,
            .FIXED = true,
            .ANONYMOUS = true,
            .NORESERVE = true,
        },
        -1,
        0,
    );
    if (rc == std.c.MAP_FAILED) {
        return error.MapFailed;
    }
    const region_ptr: [*]align(heap.page_size_min) u8 = @ptrCast(@alignCast(rc));
    const region = region_ptr[0..length];
    if (native_os == .linux and options.use_madv_dontdump) {
        // Don't dump the shadow gap. This can take a very long time on Linux
        _ = std.c.madvise(region.ptr, region.len, std.c.MADV.DONTDUMP);
    }
}

/// Thread-safe initialization of global ASan runtime
fn init(options: Sanitizer.Options) !void {
    if (is_init.load(.acquire)) {
        @branchHint(.likely);
        return;
    }
    init_lock.lock();
    defer init_lock.unlock();
    // Check again in case this is from another thread that lost the spin lock race
    if (is_init.load(.acquire)) {
        return;
    }
    if (comptime native_os.isDarwin()) {
        darwin.initMallocZone();
        // This should only happen if the user:
        // - Starts an ASan instrumented program
        // - Needs to dlopen the ASan dylib for some reason (macOS's `leaks`, etc.)
        // In short, it really shouldn't happen much. But in this specific case, we should return early
        // because we don't want to double-initialize the ASan runtime.
        if (darwin.isInitFromDlopen()) {
            return;
        }
    }
    if (comptime native_os == .linux) {
        linux.initializeInterceptors();
    }
    const allocator = heap.smp_allocator;
    // This should be our first allocation
    const shadow = try initializeShadowMemory(&options);
    // Pass failing allocator to ensure that we don't allocate here. Explicitly allowed in the docs
    global_io = .init(mem.Allocator.failing, .{});
    const sanitizer: Sanitizer = try .init(global_io.io(), allocator, shadow, options);
    instance = try allocator.create(Sanitizer);
    instance.* = sanitizer;
    shadow_address = sanitizer.shadow.start_addr;
    detect_stack_uar = sanitizer.options.detect_stack_uar;
    is_init.store(true, .release);
}

/// Thread-safe deinitialization of ASan runtime
fn deinit() void {
    assert(is_init.load(.acquire));
    init_lock.lock();
    defer init_lock.unlock();
    if (!is_init.load(.acquire)) {
        return;
    }
    instance.backing.destroy(instance);
    instance = undefined;
    is_init.store(false, .release);
}

fn asanInit() callconv(.c) void {
    // We can't use Zig's environment API because it is not global.
    const options: Sanitizer.Options = if (std.c.getenv("ASAN_OPTIONS")) |options_env|
        parseOptions(options_env) catch |e| {
            const stderr = std.debug.lockStderr(&.{}).terminal();
            switch (e) {
                error.BadBoolean => stderr.writer.writeAll("AddressSanitizer: invalid value for bool option\n") catch {},
                error.BadInteger => stderr.writer.writeAll("AddressSanitizer: invalid value for integer option\n") catch {},
                error.ExpectedEq => stderr.writer.writeAll("AddressSanitizer: expected '=' after option name\n") catch {},
            }
            std.debug.unlockStderr();
            std.process.exit(1);
        }
    else
        .{};
    init(options) catch |e| {
        const stderr = std.debug.lockStderr(&.{}).terminal();
        stderr.writer.print("AddressSanitizer: could not initialize runtime: {}", .{e}) catch {};
        std.debug.unlockStderr();
        std.process.exit(1);
    };
}

fn parseOptions(options_str: [*:0]const u8) error{ BadBoolean, BadInteger, ExpectedEq }!Sanitizer.Options {
    var parsed: Sanitizer.Options = .{};
    var it = mem.splitScalar(u8, mem.span(options_str), ',');
    while (it.next()) |option| {
        const name, const value = mem.cutScalar(u8, option, '=') orelse return error.ExpectedEq;
        if (mem.eql(u8, name, "detect_stack_use_after_return")) {
            parsed.detect_stack_uar = try parseBooleanOption(value);
        } else if (mem.eql(u8, name, "quarantine_size_mb")) {
            const size_mb = std.fmt.parseInt(usize, value, 10) catch return error.BadInteger;
            parsed.quarantine_size = size_mb * 1024 * 1024;
        } else if (mem.eql(u8, name, "malloc_context_size")) {
            const n = std.fmt.parseInt(usize, value, 10) catch return error.BadInteger;
            parsed.malloc_context_size = n;
        } else if (mem.eql(u8, name, "check_initialization_order")) {
            parsed.check_global_init_order = try parseBooleanOption(value);
        } else if (mem.eql(u8, name, "strict_init_order")) {
            parsed.strict_global_init_order = try parseBooleanOption(value);
            if (parsed.strict_global_init_order) {
                // strict_global_init_order implies check_global_init_order
                parsed.check_global_init_order = true;
            }
        } else if (mem.eql(u8, name, "serialize_errors")) {
            parsed.serialize_errors = try parseBooleanOption(value);
        } else if (native_os == .linux and mem.eql(u8, name, "use_madv_dontdump")) {
            parsed.use_madv_dontdump = try parseBooleanOption(value);
        }
    }
    return parsed;
}

fn parseBooleanOption(value: []const u8) error{BadBoolean}!bool {
    if (mem.eql(u8, value, "1") or mem.eql(u8, value, "true")) {
        return true;
    } else if (mem.eql(u8, value, "0") or mem.eql(u8, value, "false")) {
        return false;
    } else {
        return error.BadBoolean;
    }
}

// Do nothing
fn asanVersionMismatchCheck() callconv(.c) void {}

const BadAccessReason = union(enum) {
    heap_uaf: *AllocHeader,
    heap_overflow: *AllocHeader,
    stack_uar: *FakeFrame.Header,
    stack_uas: *FakeFrame.Header,
    stack_buf_overflow: *FakeFrame.Header,
    global_overflow: void,
    init_order: void,
    unknown: void,
};
fn inferBadAccessReason(addr: usize) BadAccessReason {
    const shadow_addr = instance.shadow.toShadowAddress(addr);
    const shadow_ptr: [*]PoisonValue = blk: {
        var p: [*]PoisonValue = @ptrFromInt(shadow_addr);
        // If we have a partial poison, push the poison value to the left by 1 to try to get more
        // information.
        if (p[0].isPartialPoison()) {
            p += 1;
        }
        break :blk p;
    };

    var first_bad: usize = 0;
    // Search until first bad
    while (shadow_ptr[first_bad] == .ok or shadow_ptr[first_bad].isPartialPoison()) {
        first_bad += 1;
    }
    switch (shadow_ptr[first_bad]) {
        inline .stack_free, .scope_free, .stack_redzone_left, .stack_redzone_right, .stack_redzone_mid => |p| {
            var frame_ptr: [*]usize = @ptrFromInt(mem.alignBackward(usize, addr, @sizeOf(usize)));
            // We're not necessarily looking for retired_frame_magic only, because frames that didn't
            // get a chance to be processed by the instrumentation (such as a frame that was lost
            // because of longjmp) might still have current_frame_magic in the header.
            while (frame_ptr[0] != FakeFrame.current_frame_magic and frame_ptr[0] != FakeFrame.retired_frame_magic) {
                frame_ptr -= 1;
            }
            const header_ptr: *FakeFrame.Header = @ptrCast(frame_ptr);
            return switch (p) {
                .stack_free => .{ .stack_uar = header_ptr },
                .scope_free => .{ .stack_uas = header_ptr },
                .stack_redzone_left => .{ .stack_buf_overflow = header_ptr },
                .stack_redzone_right => .{ .stack_buf_overflow = header_ptr },
                else => unreachable,
            };
        },
        .heap_redzone_left => {
            var user_alloc_shadow = shadow_ptr;
            while (user_alloc_shadow[0] == .heap_redzone_left) {
                user_alloc_shadow += 1;
            }
            const user_alloc = instance.shadow.toRealAddress(@intFromPtr(user_alloc_shadow));
            const header = AllocHeader.of(@ptrFromInt(user_alloc)) orelse return .unknown;
            return .{ .heap_overflow = header };
        },
        .heap_redzone_right => {
            var user_alloc_shadow = shadow_ptr;
            while (user_alloc_shadow[0] != .heap_redzone_left) {
                user_alloc_shadow -= 1;
            }
            user_alloc_shadow += 1;
            const user_alloc = instance.shadow.toRealAddress(@intFromPtr(user_alloc_shadow));
            const header = AllocHeader.of(@ptrFromInt(user_alloc)) orelse return .unknown;
            return .{ .heap_overflow = header };
        },
        .heap_free => {
            var user_alloc_shadow = shadow_ptr;
            while (user_alloc_shadow[0] == .heap_free) {
                user_alloc_shadow -= 1;
            }
            user_alloc_shadow += 1;
            const user_alloc = instance.shadow.toRealAddress(@intFromPtr(user_alloc_shadow));
            const header = AllocHeader.of(@ptrFromInt(user_alloc)) orelse return .unknown;
            return .{ .heap_uaf = header };
        },
        .global_redzone => return .global_overflow,
        .init_order => return .init_order,
        .ok, .poison1, .poison2, .poison3, .poison4, .poison5, .poison6, .poison7 => unreachable,
        else => return .unknown,
    }
}

const FailedOperation = enum {
    read,
    write,

    pub fn name(op: FailedOperation) [:0]const u8 {
        return switch (op) {
            .read => "read",
            .write => "write",
        };
    }
};
fn reportBadAccess(addr: usize, n: usize, op: FailedOperation, ra: usize) noreturn {
    // TODO: our exit path should use std.process.exit instead of panic.
    // Write error return traces manually
    const reason = inferBadAccessReason(addr);

    if (instance.options.serialize_errors) {
        dumpSerializedBadAccess(addr, n, op, ra, reason);
        // The serialized dump will already contain a stack trace, so we just exit.
        std.process.exit(1);
    }

    switch (reason) {
        .heap_uaf => |header| {
            {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                defer std.debug.unlockStderr();
                const user_alloc_addr = @intFromPtr(header.userAlloc().ptr);
                stderr.writer.print(
                    \\heap use after free on {s} of size {} at 0x{x}
                    \\freed allocation has size {} at 0x{x}
                    \\allocation trace in thread {}:
                    \\
                , .{ op.name(), n, addr, header.userAllocSize(), user_alloc_addr, header.trace.thread_id }) catch {};
                std.debug.writeStackTrace(&header.trace.stack_trace, stderr) catch {};
            }
            panicExtra(ra, "heap use after free detected", .{});
        },
        .heap_overflow => |header| {
            {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                defer std.debug.unlockStderr();
                const user_alloc_addr = @intFromPtr(header.userAlloc().ptr);
                const desc: AccessDescription = .fromAccess(addr, n, user_alloc_addr, header.userAllocSize());
                stderr.writer.print(
                    \\heap buffer overflow on {s} of size {} at 0x{x}
                    \\closest allocation has size {} at 0x{x}
                    \\-> overflow is located {} {s} {s} the allocation
                    \\allocation trace in thread {}:
                    \\
                , .{
                    op.name(),
                    n,
                    addr,
                    header.userAllocSize(),
                    user_alloc_addr,
                    desc.offset,
                    desc.byteUnitName(),
                    desc.pos.name(),
                    header.trace.thread_id,
                }) catch {};
                std.debug.writeStackTrace(&header.trace.stack_trace, stderr) catch {};
            }
            panicExtra(ra, "heap buffer overflow detected", .{});
        },
        inline .stack_uar, .stack_uas, .stack_buf_overflow => |header_ptr, r| {
            const kind = comptime switch (r) {
                .stack_uar => "use after return",
                .stack_uas => "use after scope",
                .stack_buf_overflow => "buffer overflow",
                else => unreachable,
            };
            {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                defer std.debug.unlockStderr();
                const frame_addr = @intFromPtr(header_ptr);
                const access_addr = addr - frame_addr;
                stderr.writer.print(
                    \\stack {s} on {s} of size {} at 0x{x}
                    \\-> access is located at offset {} in the frame
                    \\
                , .{
                    kind,
                    op.name(),
                    n,
                    addr,
                    access_addr,
                }) catch {};
                var it: StackSymbolIterator = .init(header_ptr.*);
                while (it.next()) |symbol| {
                    const descr: AccessDescription = .fromAccess(access_addr, n, symbol.offset, symbol.size);
                    stderr.writer.print(
                        "-> '{s}' [{}, {}) on line {} <== access located {} {s} {s} this symbol \n",
                        .{
                            symbol.name,
                            symbol.offset,
                            symbol.offset + symbol.size,
                            symbol.line,
                            descr.offset,
                            descr.byteUnitName(),
                            descr.pos.name(),
                        },
                    ) catch {};
                }
            }
            panicExtra(ra, "stack {s} detected", .{kind});
        },
        inline .global_overflow, .init_order => {
            const kind = switch (reason) {
                .global_overflow => "global buffer overflow",
                .init_order => "initialization order fiasco",
                else => unreachable,
            };
            // Max number of globals to print, ordered by distance from the access. Alternatives
            // were to print all globals, or print globals within a certain cutoff.
            const max_globals_to_report = 3;
            std.sort.insertion(AsanGlobal, all_globals.items, addr, struct {
                fn lt(base: usize, a: AsanGlobal, b: AsanGlobal) bool {
                    const dist1 = if (a.start >= base) a.start - base else base - (a.start + a.size);
                    const dist2 = if (b.start >= base) b.start - base else base - (b.start + b.size);
                    return dist1 < dist2;
                }
            }.lt);
            {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                defer std.debug.unlockStderr();
                stderr.writer.print("{s} on {s} of size {} at 0x{x}\n", .{ kind, op.name(), n, addr }) catch {};
                for (all_globals.items[0..@min(all_globals.items.len, max_globals_to_report)]) |global| {
                    const name: [:0]const u8 = @ptrCast(mem.span(global.name));
                    const desc: AccessDescription = .fromAccess(addr, n, global.start, global.size);
                    stderr.writer.print("-> access is {} {s} {s} global '{s}' at 0x{x}\n", .{
                        desc.offset,
                        desc.byteUnitName(),
                        desc.pos.name(),
                        name,
                        global.start,
                    }) catch {};
                }
            }
            panicExtra(ra, "{s} detected", .{kind});
        },
        .unknown => {
            panicExtra(ra,
                \\
                \\bad access on {s} of size {} at 0x{x}
                \\-> reason unknown
            , .{ op.name(), n, addr });
        },
    }
}

/// An alternative to printing a full AddressSanitizer report. This functionality is best used for
/// testing. This function does contain stack trace information, but any unknown symbols will be
/// skipped.
fn dumpSerializedBadAccess(
    addr: usize,
    n: usize,
    op: FailedOperation,
    ra: usize,
    reason: BadAccessReason,
) void {
    const ThreadIdSet = struct {
        ids: std.ArrayList(std.Thread.Id),

        const Self = @This();

        pub const empty: Self = .{ .ids = .empty };

        /// Get a thread id. This will allocate a new thread id if necessary.
        pub fn get(
            self: *Self,
            gpa: mem.Allocator,
            id: std.Thread.Id,
        ) mem.Allocator.Error!usize {
            for (self.ids.items, 0..) |existing_id, i| {
                if (existing_id == id) {
                    return i;
                }
            }
            try self.ids.append(gpa, id);
            return self.ids.items.len - 1;
        }
    };
    const AllocInfo = struct {
        thread: ?usize,
        size: usize,
        stack_trace: []const StackTraceEntry,
    };
    const StackSymbolInfo = struct {
        name: []const u8,
        offset: usize,
        size: usize,
        line: usize,
        access_description: AccessDescription,
    };
    const GlobalInfo = struct {
        name: []const u8,
        access_description: AccessDescription,
    };
    const Info = union(enum) {
        heap_use_after_free: struct {
            freed_alloc: AllocInfo,
        },
        heap_buffer_overflow: struct {
            closest_alloc: AllocInfo,
            access_description: AccessDescription,
        },
        stack_use_after_return: struct {
            access_offset: usize,
            symbols: []const StackSymbolInfo,
        },
        stack_use_after_scope: struct {
            access_offset: usize,
            symbols: []const StackSymbolInfo,
        },
        stack_buffer_overflow: struct {
            access_offset: usize,
            symbols: []const StackSymbolInfo,
        },
        global_buffer_overflow: struct {
            globals: []const GlobalInfo,
        },
        initialization_order_fiasco: struct {
            globals: []const GlobalInfo,
        },
        unknown: void,
    };
    var arena: heap.ArenaAllocator = .init(instance.backing);
    defer arena.deinit();
    const allocator = arena.allocator();
    var thread_ids: ThreadIdSet = .empty;
    const info: Info = switch (reason) {
        .heap_uaf => |header| .{ .heap_use_after_free = .{
            .freed_alloc = .{
                .thread = thread_ids.get(allocator, header.trace.thread_id) catch null,
                .size = header.userAllocSize(),
                .stack_trace = readStackTrace(allocator, header.trace.stack_trace) catch &.{},
            },
        } },
        .heap_overflow => |header| blk: {
            const user_alloc_addr = @intFromPtr(header.userAlloc().ptr);
            break :blk .{
                .heap_buffer_overflow = .{
                    .closest_alloc = .{
                        .thread = thread_ids.get(allocator, header.trace.thread_id) catch null,
                        .size = header.userAllocSize(),
                        .stack_trace = readStackTrace(allocator, header.trace.stack_trace) catch &.{},
                    },
                    .access_description = .fromAccess(addr, n, user_alloc_addr, header.userAllocSize()),
                },
            };
        },
        inline .stack_uar, .stack_uas, .stack_buf_overflow => |header_ptr, r| blk: {
            const frame_addr = @intFromPtr(header_ptr);
            const access_addr = addr - frame_addr;
            var it: StackSymbolIterator = .init(header_ptr.*);
            const tag = comptime switch (r) {
                .stack_uar => "stack_use_after_return",
                .stack_uas => "stack_use_after_scope",
                .stack_buf_overflow => "stack_buffer_overflow",
                else => unreachable,
            };
            var symbols = allocator.alloc(StackSymbolInfo, it.len) catch
                break :blk @unionInit(Info, tag, .{ .access_offset = access_addr, .symbols = &.{} });
            var i: usize = 0;
            while (it.next()) |symbol| : (i += 1) {
                symbols[i] = .{
                    .name = symbol.name,
                    .offset = symbol.offset,
                    .size = symbol.size,
                    .line = symbol.line,
                    .access_description = .fromAccess(access_addr, n, symbol.offset, symbol.size),
                };
            }
            break :blk @unionInit(Info, tag, .{
                .access_offset = access_addr,
                .symbols = symbols,
            });
        },
        inline .global_overflow, .init_order => |_, r| blk: {
            const tag = comptime switch (r) {
                .global_overflow => "global_buffer_overflow",
                .init_order => "initialization_order_fiasco",
                else => unreachable,
            };
            // Sort all globals
            std.sort.insertion(AsanGlobal, all_globals.items, addr, struct {
                fn lt(base: usize, a: AsanGlobal, b: AsanGlobal) bool {
                    const dist1 = if (a.start >= base) a.start - base else base - (a.start + a.size);
                    const dist2 = if (b.start >= base) b.start - base else base - (b.start + b.size);
                    return dist1 < dist2;
                }
            }.lt);
            const globals = allocator.alloc(GlobalInfo, all_globals.items.len) catch
                break :blk @unionInit(Info, tag, .{ .globals = &.{} });
            for (all_globals.items, 0..) |global, i| {
                globals[i] = .{
                    .name = @ptrCast(mem.span(global.name)),
                    .access_description = .fromAccess(addr, n, global.start, global.size),
                };
            }
            break :blk @unionInit(Info, tag, .{ .globals = globals });
        },
        .unknown => .unknown,
    };
    // Capture the current stack trace so we can serialize it to ZON. This is done in favor of
    // using the default panic stack trace so we can exclude unknown symbols.
    const addr_buf = allocator.alloc(usize, instance.options.malloc_context_size) catch @as([]usize, &.{});
    const stack_trace = std.debug.captureCurrentStackTrace(.{ .first_address = ra }, addr_buf);
    const bad_access = .{
        .operation = op,
        .size = n,
        .thread = thread_ids.get(allocator, std.Thread.getCurrentId()) catch null,
        .stack_trace = readStackTrace(allocator, stack_trace) catch &.{},
        .info = info,
    };
    const stderr = std.debug.lockStderr(&.{}).terminal();
    defer std.debug.unlockStderr();
    stderr.writer.writeAll("AddressSanitizer: error detected\n") catch {};
    stderr.writer.print("{f}\n", .{std.zon.fmt(bad_access, .{})}) catch {};
}

const StackTraceEntry = struct {
    file: []const u8,
    line: usize,
};
fn readStackTrace(allocator: mem.Allocator, trace: StackTrace) ![]StackTraceEntry {
    const di = try std.debug.getSelfDebugInfo();

    var trace_entries: std.ArrayList(StackTraceEntry) = try .initCapacity(allocator, 10);
    for (trace.return_addresses) |addr| {
        var buf: [1]std.debug.Symbol = undefined;
        var bfa: heap.BufferFirstAllocator = .init(@ptrCast(&buf), instance.backing);
        const symbol_allocator = bfa.allocator();
        var symbols = std.ArrayList(std.debug.Symbol).initCapacity(symbol_allocator, 1) catch unreachable;
        defer symbols.deinit(symbol_allocator);

        di.getSymbols(
            instance.io,
            symbol_allocator,
            allocator,
            addr,
            true,
            &symbols,
        ) catch |err| switch (err) {
            error.MissingDebugInfo,
            error.UnsupportedDebugInfo,
            error.InvalidDebugInfo,
            => continue,
            else => return err,
        };
        for (symbols.items) |symbol| {
            if (symbol.source_location) |*sl| {
                try trace_entries.append(
                    allocator,
                    .{ .file = sl.file_name, .line = sl.line },
                );
            }
        }
    }

    return try trace_entries.toOwnedSlice(allocator);
}

// Helper for getting the description of where the access occurred after an overflow
const AccessDescription = struct {
    offset: usize,
    pos: Position,

    pub const Position = enum {
        before,
        after,
        inside,

        pub fn name(pos: Position) [:0]const u8 {
            return switch (pos) {
                .before => "before",
                .after => "after",
                .inside => "inside",
            };
        }
    };

    pub fn byteUnitName(desc: AccessDescription) [:0]const u8 {
        return if (desc.offset == 1)
            "byte"
        else
            "bytes";
    }

    pub fn fromAccess(addr: usize, size: usize, base: usize, base_size: usize) AccessDescription {
        return if (addr >= base and addr < base + base_size and addr + size > base + base_size)
            .{ .offset = (addr + size) - (base + base_size), .pos = .after }
        else if (addr >= base and (addr + size) <= base + size)
            .{ .offset = addr - base, .pos = .inside }
        else if (addr > base)
            .{ .offset = addr - (base + base_size), .pos = .after }
        else
            .{ .offset = base - addr, .pos = .before };
    }
};

const StackSymbol = struct {
    name: []const u8,
    offset: usize,
    size: usize,
    line: usize,
};
/// Iterate through stack symbols of a frame.
const StackSymbolIterator = struct {
    it: mem.SplitIterator(u8, .scalar),
    len: usize,

    pub fn init(header: FakeFrame.Header) StackSymbolIterator {
        var it = mem.splitScalar(u8, mem.span(header.descr), ' ');
        // Skip "number of objects" description
        const len = std.fmt.parseInt(usize, it.next().?, 10) catch unreachable;
        return .{ .it = it, .len = len };
    }

    pub fn next(self: *StackSymbolIterator) ?StackSymbol {
        // The instrumentation provides a description string in the header of every stack frame
        // (regardless of stack UAR detection is on). The string is delimited by spaces. Then, every
        // stack symbol is comprised of four entries:
        // 1. The offset of the symbol in the frame
        // 2. The size of the symbol
        // 3. The size of the next entry
        // 4. "x:line" where "x" is the name of the symbol and "line" is the line number it was declared
        //    on
        const offset = std.fmt.parseInt(usize, self.it.next() orelse return null, 10) catch unreachable;
        const size = std.fmt.parseInt(usize, self.it.next().?, 10) catch unreachable;
        // Skip this piece of information. All this number would tell us is how large the next string is.
        // We actually might need this in case spaces are allowed in the symbol part of the next string.
        _ = self.it.next().?;
        const symbol, const line = mem.cutScalar(u8, self.it.next().?, ':').?;
        const line_num = std.fmt.parseInt(usize, line, 10) catch unreachable;
        return .{ .name = symbol, .offset = offset, .size = size, .line = line_num };
    }
};

fn reportFreeError(e: Sanitizer.FreeError, ptr: *anyopaque, ra: usize) noreturn {
    switch (e) {
        error.DoubleFree => {
            // Should be safe if we're in this code path
            const byte_ptr: [*]align(16) u8 = @ptrCast(@alignCast(ptr));
            const header: *AllocHeader = .ofUnchecked(byte_ptr);
            {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                defer std.debug.unlockStderr();
                stderr.writer.print(
                    \\double free of memory at 0x{x}
                    \\allocation stack trace in thread {}:
                    \\
                , .{ @intFromPtr(ptr), header.trace.thread_id }) catch {};
                std.debug.writeStackTrace(&header.trace.stack_trace, stderr) catch {};
            }
            panicExtra(ra, "double free detected", .{});
        },
        error.NotAllocated => panicExtra(
            ra,
            "attempting to free memory at 0x{x} that not allocated by the runtime",
            .{@intFromPtr(ptr)},
        ),
    }
}

fn asanReportStore1(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 1, .write, @returnAddress());
}
fn asanReportStore2(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 2, .write, @returnAddress());
}
fn asanReportStore4(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 4, .write, @returnAddress());
}
fn asanReportStore8(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 8, .write, @returnAddress());
}
fn asanReportStore16(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 16, .write, @returnAddress());
}
fn asanReportStoreN(addr: usize, n: usize) callconv(.c) noreturn {
    reportBadAccess(addr, n, .write, @returnAddress());
}

fn asanReportLoad1(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 1, .read, @returnAddress());
}
fn asanReportLoad2(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 2, .read, @returnAddress());
}
fn asanReportLoad4(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 4, .read, @returnAddress());
}
fn asanReportLoad8(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 8, .read, @returnAddress());
}
fn asanReportLoad16(addr: usize) callconv(.c) noreturn {
    reportBadAccess(addr, 16, .read, @returnAddress());
}
fn asanReportLoadN(addr: usize, n: usize) callconv(.c) noreturn {
    reportBadAccess(addr, n, .read, @returnAddress());
}

fn asanStackMalloc0(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"0", size, @frameAddress());
}
fn asanStackMalloc1(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"1", size, @frameAddress());
}
fn asanStackMalloc2(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"2", size, @frameAddress());
}
fn asanStackMalloc3(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"3", size, @frameAddress());
}
fn asanStackMalloc4(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"4", size, @frameAddress());
}
fn asanStackMalloc5(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"5", size, @frameAddress());
}
fn asanStackMalloc6(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"6", size, @frameAddress());
}
fn asanStackMalloc7(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"7", size, @frameAddress());
}
fn asanStackMalloc8(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"8", size, @frameAddress());
}
fn asanStackMalloc9(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"9", size, @frameAddress());
}
fn asanStackMalloc10(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"10", size, @frameAddress());
}
fn asanStackMalloc11(size: usize) callconv(.c) ?[*]u8 {
    return instance.allocStackFrame(.@"11", size, @frameAddress());
}
fn asanStackFree0(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"0", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree1(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"1", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree2(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"2", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree3(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"3", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree4(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"4", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree5(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"5", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree6(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"6", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree7(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"7", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree8(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"8", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree9(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"9", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree10(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"10", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}
fn asanStackFree11(addr: usize, size: usize) callconv(.c) void {
    _ = size;
    instance.freeStackFrame(.@"11", @ptrFromInt(addr)) catch @panic("stack frame not allocated");
}

fn asanHandleNoReturn() callconv(.c) void {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return;
    }
    // Unpoison the stacks. We can't do anything about an OOM in this situation so we just discard
    // the error.
    instance.unpoisonStacks(@frameAddress()) catch {};
}

fn asanSetShadow00(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x00, addr, size);
}
fn asanSetShadow01(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x01, addr, size);
}
fn asanSetShadow02(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x02, addr, size);
}
fn asanSetShadow03(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x03, addr, size);
}
fn asanSetShadow04(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x04, addr, size);
}
fn asanSetShadow05(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x05, addr, size);
}
fn asanSetShadow06(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x06, addr, size);
}
fn asanSetShadow07(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0x07, addr, size);
}
fn asanSetShadowf1(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0xf1, addr, size);
}
fn asanSetShadowf2(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0xf2, addr, size);
}
fn asanSetShadowf3(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0xf3, addr, size);
}
fn asanSetShadowf5(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0xf5, addr, size);
}
fn asanSetShadowf8(addr: usize, size: usize) callconv(.c) void {
    instance.poisonWithByte(0xf8, addr, size);
}

fn asanAddressIsPoisoned(ptr: ?*const anyopaque) callconv(.c) bool {
    return instance.addressIsPoisoned(@intFromPtr(
        ptr orelse panicExtra(@returnAddress(), "received null pointer to __asan_address_is_poisoned", .{}),
    ));
}
fn asanRegionIsPoisoned(ptr: ?*const anyopaque, size: usize) callconv(.c) ?*const anyopaque {
    const byte_ptr: [*]const u8 = @ptrCast(
        ptr orelse panicExtra(@returnAddress(), "received null pointer to __asan_region_is_poisoned", .{}),
    );
    return @ptrCast(instance.memoryIsPoisoned(byte_ptr[0..size]));
}

const AsanGlobalSourceLocation = extern struct {
    filename: [*c]const c_char,
    line_no: c_int,
    column_no: c_int,
};

/// Mirrors https://github.com/llvm/llvm-project/blob/25ae7149bc99333b4f8fdcd52bf7b8b551d1b3d0/compiler-rt/lib/asan/asan_interface_internal.h#L48
/// Provided in __asan_globals section of an instrumented image
const AsanGlobal = extern struct {
    start: usize,
    size: usize,
    size_with_redzone: usize,
    name: [*c]const c_char,
    module_name: [*c]const c_char,
    /// Non-zero if global has dynamic initializer
    has_dynamic_init: usize,
    gcc_location: ?*const AsanGlobalSourceLocation,
    odr_indicator: usize,
};

const DynamicGlobal = struct {
    inner: AsanGlobal,
    is_initialized: bool = false,
};

/// Used for checking initialization order for dynamic globals
var current_dynamic_init_module_name: [*c]const c_char = null;
/// Holds all dynamically initialized global variables. Key is module name pointer.
var dynamic_globals: std.AutoHashMapUnmanaged([*c]const c_char, std.ArrayList(DynamicGlobal)) = .empty;
var all_globals: std.ArrayList(AsanGlobal) = .empty;
/// Protects `current_dynamic_init_module_name`, `dynamic_globals`, and `all_globals`
var globals_lock: std.Io.Mutex = .init;

/// Register an array of AsanGlobal values found in some section of the instrumented binary.
/// The actual retrieval of globals is OS-specific, so see the OS-specific namespaces for how
/// this is accomplished.
fn registerAsanGlobals(globals: []const AsanGlobal) void {
    globals_lock.lock(instance.io) catch @panic("lock should not cancel");
    defer globals_lock.unlock(instance.io);
    for (globals) |global| {
        poisonGlobalRedzones(global);
        all_globals.append(instance.backing, global) catch break;
        if (global.has_dynamic_init > 0 and instance.options.check_global_init_order) {
            assert(global.module_name != null);
            const module_globals = dynamic_globals.getOrPut(
                instance.backing,
                global.module_name,
            ) catch break;
            if (!module_globals.found_existing) {
                module_globals.value_ptr.* = .empty;
            }
            module_globals.value_ptr.append(instance.backing, .{ .inner = global }) catch break;
        }
    }
    // Poison global metadata
    instance.setPoisoned(@ptrCast(@alignCast(globals)), .global_redzone);
}

fn unregisterAsanGlobals(globals: []const AsanGlobal) void {
    globals_lock.lock(instance.io) catch @panic("lock should not cancel");
    defer globals_lock.unlock(instance.io);
    for (globals) |global| {
        assert(global.start % 8 == 0);
        const global_ptr: [*]align(8) const u8 = @ptrFromInt(global.start);
        instance.setUnpoisoned(global_ptr[0..global.size_with_redzone]);
    }
    instance.setUnpoisoned(@ptrCast(@alignCast(globals)));
    dynamic_globals.deinit(instance.backing);
    all_globals.deinit(instance.backing);
}

fn asanBeforeDynamicInit(module_name: [*c]const c_char) callconv(.c) void {
    if (!instance.options.check_global_init_order) {
        return;
    }
    assert(module_name != null);
    globals_lock.lock(instance.io) catch @panic("lock should not be cancelled");
    defer globals_lock.unlock(instance.io);
    if (current_dynamic_init_module_name == module_name) {
        return;
    }
    if (current_dynamic_init_module_name == null) {
        // If this is the first module we're initializing, unpoison all of this module's globals
        // and poison the globals of every other module
        var it = dynamic_globals.iterator();
        while (it.next()) |entry| {
            if (entry.key_ptr.* == module_name) {
                for (entry.value_ptr.items) |*dyn_global| {
                    if (dyn_global.is_initialized) {
                        continue;
                    }
                    poisonGlobalRedzones(dyn_global.inner);
                    if (!instance.options.strict_global_init_order) {
                        dyn_global.is_initialized = true;
                    }
                }
            } else {
                for (entry.value_ptr.items) |dyn_global| {
                    if (dyn_global.is_initialized) {
                        continue;
                    }
                    const global_ptr: [*]align(8) const u8 = @ptrFromInt(dyn_global.inner.start);
                    instance.setPoisoned(global_ptr[0..dyn_global.inner.size_with_redzone], .init_order);
                }
            }
        }
        current_dynamic_init_module_name = module_name;
        return;
    }
    const old_module_globals = dynamic_globals.get(current_dynamic_init_module_name) orelse
        @panic("module should be registered");
    for (old_module_globals.items) |dyn_global| {
        if (dyn_global.is_initialized) {
            continue;
        }
        const global_ptr: [*]align(8) const u8 = @ptrFromInt(dyn_global.inner.start);
        instance.setPoisoned(global_ptr[0..dyn_global.inner.size_with_redzone], .init_order);
    }
    const module_globals = dynamic_globals.get(module_name) orelse @panic("module should be registered");
    for (module_globals.items) |*dyn_global| {
        if (dyn_global.is_initialized) {
            continue;
        }
        poisonGlobalRedzones(dyn_global.inner);
        if (!instance.options.strict_global_init_order) {
            dyn_global.is_initialized = true;
        }
    }
    current_dynamic_init_module_name = module_name;
}

fn asanAfterDynamicInit() callconv(.c) void {
    if (!instance.options.check_global_init_order) {
        return;
    }
    globals_lock.lock(instance.io) catch @panic("lock should not be cancelled");
    defer globals_lock.unlock(instance.io);
    var it = dynamic_globals.iterator();
    // Unpoison all dynamic globals
    while (it.next()) |entry| {
        for (entry.value_ptr.items) |dyn_global| {
            if (dyn_global.is_initialized) {
                continue;
            }
            poisonGlobalRedzones(dyn_global.inner);
        }
    }
    current_dynamic_init_module_name = null;
}

/// Poisons the redzones of the global and unpoisons its memory.
fn poisonGlobalRedzones(global: AsanGlobal) void {
    assert(global.start % 8 == 0);
    const aligned_size = mem.alignForward(usize, global.size, 8);
    const rz_ptr: [*]align(8) const u8 = @ptrFromInt(global.start + aligned_size);
    instance.setPoisoned(rz_ptr[0 .. global.size_with_redzone - aligned_size], .global_redzone);
    const global_ptr: [*]align(8) const u8 = @ptrFromInt(global.start);
    instance.setUnpoisoned(global_ptr[0..global.size]);
}

// Declare our own version of C malloc instead of using std.c. dyld will overwrite std.c.malloc
// with asan_malloc, but won't overwrite this one. Note that this means we can't use the
// heap.c_allocator or any other Zig std library API that depends on C malloc.
extern "c" fn malloc(usize) ?*anyopaque;
extern "c" fn free(?*anyopaque) void;
extern "c" fn calloc(usize, usize) ?*anyopaque;
extern "c" fn realloc(?*anyopaque, usize) ?*anyopaque;
// Not on all POSIX systems (FreeBSD specific)
extern "c" fn reallocf(?*anyopaque, usize) ?*anyopaque;
extern "c" fn valloc(usize) ?*anyopaque;
extern "c" fn aligned_alloc(usize, usize) ?*anyopaque;
extern "c" fn posix_memalign(?*(?*anyopaque), usize, usize) c_int;
extern "c" fn memcpy(dst: ?*anyopaque, src: ?*const anyopaque, size: usize) ?*anyopaque;
extern "c" fn memset(dst: ?*anyopaque, ch: c_int, size: usize) ?*anyopaque;
extern "c" fn memmove(dst: ?*anyopaque, src: ?*const anyopaque, size: usize) ?*anyopaque;
extern "c" fn strcpy(dst: ?*c_char, src: ?*const c_char) ?*c_char;
extern "c" fn strncpy(dst: ?*c_char, src: ?*const c_char, count: usize) ?*c_char;
extern "c" fn strlen(str: ?*const c_char) usize;
extern "c" fn strcmp(lhs: ?*const c_char, rhs: ?*const c_char) c_int;
extern "c" fn strdup(str: ?*const c_char) ?*c_char;
extern "c" fn strcat(s1: ?*c_char, s2: ?*const c_char) ?*c_char;

fn setErrno(e: std.c.E) void {
    std.c._errno().* = @backingInt(e);
}

fn asanMalloc(size: usize) callconv(.c) ?*anyopaque {
    // Safety check in case asan_init hasn't been called yet. For example, on macOS, dyld runs
    // some initialization code that requires malloc before __asan_init is called.
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const result = instance.allocate(size, .@"1", @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    return result.ptr;
}

fn asanCalloc(nmemb: usize, size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const result = instance.calloc(nmemb, size, .@"1", @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    return result.ptr;
}

fn asanRealloc(old: ?*anyopaque, new_size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const non_null = old orelse {
        const alloc = instance.allocate(new_size, .@"1", @returnAddress()) catch {
            setErrno(.NOMEM);
            return null;
        };
        return alloc.ptr;
    };
    if (new_size == 0) {
        instance.free(@ptrCast(non_null)) catch |e| reportFreeError(e, non_null, @returnAddress());
        return null;
    }
    const result = instance.reallocate(@ptrCast(non_null), new_size, .@"1", @returnAddress()) catch |e| switch (e) {
        error.DoubleFree, error.NotAllocated => |free_err| reportFreeError(free_err, non_null, @returnAddress()),
        error.OutOfMemory => {
            setErrno(.NOMEM);
            return null;
        },
    };
    return result.ptr;
}

fn asanReallocf(old: ?*anyopaque, new_size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const non_null = old orelse {
        const alloc = instance.allocate(new_size, .@"1", @returnAddress()) catch {
            setErrno(.NOMEM);
            return null;
        };
        return alloc.ptr;
    };
    if (new_size == 0) {
        instance.free(@ptrCast(non_null)) catch |e| reportFreeError(e, non_null, @returnAddress());
        return null;
    }
    const result = instance.reallocate(@ptrCast(non_null), new_size, .@"1", @returnAddress()) catch |e| {
        switch (e) {
            error.DoubleFree, error.NotAllocated => |free_err| reportFreeError(free_err, non_null, @returnAddress()),
            error.OutOfMemory => {
                setErrno(.NOMEM);
                instance.free(@ptrCast(non_null)) catch |err| reportFreeError(err, non_null, @returnAddress());
                return null;
            },
        }
    };
    return result.ptr;
}

fn asanValloc(size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const result = instance.allocate(size, .fromByteUnits(heap.pageSize()), @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    return result.ptr;
}

fn asanAlignedAlloc(alignment_bytes: usize, size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    if (!std.math.isPowerOfTwo(alignment_bytes)) {
        setErrno(.INVAL);
        return null;
    }
    const alignment: mem.Alignment = .fromByteUnits(alignment_bytes);
    if (!alignment.check(size)) {
        setErrno(.INVAL);
        return null;
    }
    const result = instance.allocate(size, alignment, @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    return result.ptr;
}

fn asanMemalign(alignment: usize, size: usize) callconv(.c) ?*anyopaque {
    if (!std.math.isPowerOfTwo(alignment)) {
        setErrno(.INVAL);
        return null;
    }
    const result = instance.allocate(size, .fromByteUnits(alignment), @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    return result.ptr;
}

fn asanPosixMemalign(memptr: ?*(?*anyopaque), alignment_bytes: usize, size: usize) callconv(.c) c_int {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    if (!std.math.isPowerOfTwo(alignment_bytes) or alignment_bytes < @sizeOf(usize)) {
        return @backingInt(std.c.E.INVAL);
    }
    const non_null = memptr orelse panicExtra(@returnAddress(), "passed NULL to posix_memalign", .{});
    const alloc = instance.allocate(size, .fromByteUnits(alignment_bytes), @returnAddress()) catch return @backingInt(std.c.E.NOMEM);
    non_null.* = alloc.ptr;
    return 0;
}

fn asanFree(ptr: ?*anyopaque) callconv(.c) void {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const non_null = ptr orelse return;
    instance.free(@ptrCast(non_null)) catch |e| reportFreeError(e, non_null, @returnAddress());
}

fn asanMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const dst_non_null = dst orelse panicExtra(@returnAddress(), "received null pointer for memcpy destination", .{});
    const src_non_null = src orelse panicExtra(@returnAddress(), "received null pointer for memcpy source", .{});
    instance.memcpy(@ptrCast(dst_non_null), @ptrCast(src_non_null), size) catch |e| switch (e) {
        error.WriteToPoisoned => reportBadAccess(@intFromPtr(dst_non_null), size, .write, @returnAddress()),
        error.ReadFromPoisoned => reportBadAccess(@intFromPtr(src_non_null), size, .read, @returnAddress()),
        error.RegionsOverlap => panicExtra(@returnAddress(), "memcpy regions overlap", .{}),
    };
    return dst;
}

fn asanMemset(dst: ?*anyopaque, ch: c_int, size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    if (ch > std.math.maxInt(u8)) {
        panicExtra(@returnAddress(), "cannot memset with a value not in the byte range: {}", .{ch});
    }
    const dst_non_null = dst orelse panicExtra(@returnAddress(), "received null pointer for memcpy destination", .{});
    instance.memset(@ptrCast(dst_non_null), @intCast(ch), size) catch |e| switch (e) {
        error.WriteToPoisoned => reportBadAccess(@intFromPtr(dst_non_null), size, .write, @returnAddress()),
    };
    return dst;
}

fn asanMemmove(dst: ?*anyopaque, src: ?*const anyopaque, size: usize) callconv(.c) ?*anyopaque {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const dst_non_null = dst orelse panicExtra(@returnAddress(), "received null pointer for memmove destination", .{});
    const src_non_null = src orelse panicExtra(@returnAddress(), "received null pointer for memmove source", .{});
    instance.memmove(@ptrCast(dst_non_null), @ptrCast(src_non_null), size) catch |e| switch (e) {
        error.WriteToPoisoned => reportBadAccess(@intFromPtr(dst_non_null), size, .write, @returnAddress()),
        error.ReadFromPoisoned => reportBadAccess(@intFromPtr(src_non_null), size, .write, @returnAddress()),
    };
    return dst;
}

fn asanStrcpy(dst: ?*c_char, src: ?*const c_char) callconv(.c) ?*c_char {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return real(.strcpy)(dst, src);
    }
    const dst_non_null = dst orelse panicExtra(@returnAddress(), "received null pointer for strcpy destination", .{});
    const src_non_null = src orelse panicExtra(@returnAddress(), "received null pointer for strcpy source", .{});
    const cstring = instance.cstring(@ptrCast(src_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strcpy source", .{});
    instance.memcpy(@ptrCast(dst_non_null), @ptrCast(src_non_null), cstring.len) catch |e| switch (e) {
        error.WriteToPoisoned => reportBadAccess(@intFromPtr(dst_non_null), cstring.len, .write, @returnAddress()),
        error.RegionsOverlap => panicExtra(@returnAddress(), "strcpy regions overlap", .{}),
        error.ReadFromPoisoned => unreachable,
    };
    return dst;
}

fn asanStrncpy(dst: ?*c_char, src: ?*const c_char, count: usize) callconv(.c) ?*c_char {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return real(.strncpy)(dst, src, count);
    }
    const dst_non_null = dst orelse panicExtra(@returnAddress(), "received null pointer for strncpy destination", .{});
    const src_non_null = src orelse panicExtra(@returnAddress(), "received null pointer for strncpy source", .{});
    const cstring = instance.cstring(@ptrCast(src_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strncpy source", .{});
    if (@intFromPtr(dst_non_null) + count > @intFromPtr(src_non_null) and @intFromPtr(src_non_null) + cstring.len > @intFromPtr(dst_non_null)) {
        panicExtra(@returnAddress(), "strncpy regions overlap", .{});
    }
    const dst_bytes: [*]u8 = @ptrCast(dst_non_null);
    if (instance.memoryIsPoisoned(dst_bytes[0..count]) != null) {
        reportBadAccess(@intFromPtr(dst_bytes), count, .write, @returnAddress());
    }
    return real(.strncpy)(dst, src, count);
}

fn asanStrlen(str: ?*const c_char) callconv(.c) usize {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return real(.strlen)(str);
    }
    const str_non_null = str orelse panicExtra(@returnAddress(), "received null pointer for strlen", .{});
    const cstring = instance.cstring(@ptrCast(str_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strcpy source", .{});
    return cstring.len;
}

fn asanStrcmp(lhs: ?*const c_char, rhs: ?*const c_char) callconv(.c) c_int {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return real(.strcmp)(lhs, rhs);
    }
    const lhs_non_null = lhs orelse panicExtra(@returnAddress(), "received null pointer for strcmp lhs", .{});
    const rhs_non_null = rhs orelse panicExtra(@returnAddress(), "received null pointer for strcmp rhs", .{});
    if (instance.cstring(@ptrCast(lhs_non_null)) == null) {
        panicExtra(@returnAddress(), "no null byte found for strcpy lhs", .{});
    }
    if (instance.cstring(@ptrCast(rhs_non_null)) == null) {
        panicExtra(@returnAddress(), "no null byte found for strcpy rhs", .{});
    }
    return real(.strcmp)(lhs, rhs);
}

fn asanStrdup(str: ?*const c_char) callconv(.c) ?*c_char {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        asanInit();
    }
    const str_non_null = str orelse panicExtra(@returnAddress(), "received null pointer for strdup", .{});
    const src = instance.cstring(@ptrCast(str_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strdup", .{});
    const dst = instance.allocate(src.len, .@"1", @returnAddress()) catch {
        setErrno(.NOMEM);
        return null;
    };
    _ = real(.memcpy)(dst.ptr, src.ptr, dst.len);
    return @ptrCast(dst.ptr);
}

fn asanStrcat(s1: ?*c_char, s2: ?*const c_char) callconv(.c) ?*c_char {
    if (!is_init.load(.acquire)) {
        @branchHint(.unlikely);
        return real(.strcat)(s1, s2);
    }
    const s1_non_null = s1 orelse panicExtra(@returnAddress(), "received null pointer for strcat s1", .{});
    const s2_non_null = s2 orelse panicExtra(@returnAddress(), "received null pointer for strcat s2", .{});
    const lhs = instance.cstring(@ptrCast(s1_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strcat s1", .{});
    const rhs = instance.cstring(@ptrCast(s2_non_null)) orelse panicExtra(@returnAddress(), "no null byte found for strcat s2", .{});
    if (@intFromPtr(lhs.ptr) + lhs.len > @intFromPtr(rhs.ptr) and @intFromPtr(rhs.ptr) + rhs.len > @intFromPtr(lhs.ptr)) {
        panicExtra(@returnAddress(), "strcat regions overlap", .{});
    }
    if (instance.memoryIsPoisoned(lhs.ptr[0 .. lhs.len - 1 + rhs.len]) != null) {
        reportBadAccess(@intFromPtr(lhs.ptr), lhs.len - 1 + rhs.len, .write, @returnAddress());
    }
    return real(.strcat)(s1, s2);
}

fn initializeShadowMemory(options: *const Sanitizer.Options) !ShadowMemory {
    if (comptime native_os.isDarwin()) {
        return darwin.initializeShadowMemory(options);
    } else if (comptime native_os == .linux) {
        return linux.initializeShadowMemory(options);
    } else {
        @compileError("unsupported OS");
    }
}

const InterceptedFns = struct {
    memcpy: *const fn (?*anyopaque, ?*const anyopaque, usize) callconv(.c) ?*anyopaque,
    memset: *const fn (?*anyopaque, c_int, usize) callconv(.c) ?*anyopaque,
    memmove: *const fn (?*anyopaque, ?*const anyopaque, usize) callconv(.c) ?*anyopaque,
    strcpy: *const fn (?*c_char, ?*const c_char) callconv(.c) ?*c_char,
    strncpy: *const fn (?*c_char, ?*const c_char, usize) callconv(.c) ?*c_char,
    strlen: *const fn (?*const c_char) callconv(.c) usize,
    strcat: *const fn (?*c_char, ?*const c_char) callconv(.c) ?*c_char,
    strdup: *const fn (?*const c_char) callconv(.c) ?*c_char,
    strcmp: *const fn (?*const c_char, ?*const c_char) callconv(.c) c_int,
};

const RealFn = std.meta.FieldEnum(InterceptedFns);

/// Get the "real" underlying version of an intercepted function.
fn real(comptime real_fn: RealFn) @FieldType(InterceptedFns, @tagName(real_fn)) {
    if (comptime builtin.is_test or native_os.isDarwin()) {
        // Noop on Darwin because intercepted functions are resolved at compile time
        return comptime switch (real_fn) {
            .memcpy => memcpy,
            .memset => memset,
            .memmove => memmove,
            .strcpy => strcpy,
            .strncpy => strncpy,
            .strlen => strlen,
            .strcat => strcat,
            .strdup => strdup,
            .strcmp => strcmp,
        };
    }
    if (comptime native_os == .linux) {
        return linux.real(real_fn);
    }
    @compileError("unsupported OS");
}

const linux = struct {
    comptime {
        assert(native_os == .linux);
    }

    pub fn initializeShadowMemory(options: *const Sanitizer.Options) !ShadowMemory {
        // TODO: we need to detect if ASLR is on.
        const low_shadow_start = 0x00007fff8000;
        const low_shadow_end = 0x00008fff6fff;
        const shadow_gap_start = 0x00008fff7000;
        const shadow_gap_end = 0x02008fff6fff;
        const high_shadow_start = 0x02008fff7000;
        const high_shadow_end = 0x10007fff7fff;
        // Pad low shadow region on the left by a page
        const low_shadow_start_padded = low_shadow_start;
        _ = try reserveShadow(low_shadow_start_padded, low_shadow_end, options);
        _ = try reserveShadow(high_shadow_start, high_shadow_end, options);
        try protectShadowGap(shadow_gap_start, shadow_gap_end, options);

        return .{ .start_addr = low_shadow_start };
    }

    /// On Linux, the instrumentation provides the start and end of the __asan_globals section
    /// in the ELF.
    pub fn asanRegisterElfGlobals(flag: *usize, maybe_start: ?*anyopaque, maybe_end: ?*anyopaque) callconv(.c) void {
        if (flag.* == 1 or maybe_start == maybe_end) {
            return;
        }
        const start = @as(?[*]AsanGlobal, @ptrCast(@alignCast(maybe_start))) orelse return;
        const end = @as(?[*]AsanGlobal, @ptrCast(@alignCast(maybe_end))) orelse return;
        const size = end - start;
        const globals = start[0..size];
        registerAsanGlobals(globals);
        flag.* = 1;
    }

    pub fn asanUnregisterElfGlobals(flag: *usize, maybe_start: ?*anyopaque, maybe_end: ?*anyopaque) callconv(.c) void {
        if (flag.* == 0 or maybe_start == maybe_end) {
            return;
        }
        const start = @as(?[*]AsanGlobal, @ptrCast(@alignCast(maybe_start))) orelse return;
        const end = @as(?[*]AsanGlobal, @ptrCast(@alignCast(maybe_end))) orelse return;
        const size = end - start;
        const globals = start[0..size];
        unregisterAsanGlobals(globals);
        flag.* = 0;
    }

    var real_fns: InterceptedFns = undefined;

    pub fn initializeInterceptors() void {
        const rtld_next: ?*anyopaque = @ptrFromInt(std.math.maxInt(usize));
        const info = @typeInfo(RealFn).@"enum";
        inline for (info.field_names) |field| {
            @field(real_fns, field) = @ptrCast(std.c.dlsym(rtld_next, field));
        }
    }

    pub fn real(comptime real_fn: RealFn) @FieldType(InterceptedFns, @tagName(real_fn)) {
        return @field(real_fns, @tagName(real_fn));
    }
};

const darwin = struct {
    comptime {
        assert(native_os.isDarwin());
    }

    /// Max virtual address for 64-bit macOS
    const max_vm = (1 << 47) - 1;

    pub fn initializeShadowMemory(options: *const Sanitizer.Options) !ShadowMemory {
        const shadow_size = max_vm >> 3;
        const alignment = heap.pageSize() << 3;
        const left_padding = heap.pageSize();

        const low_shadow_start = try findVMGap(shadow_size, alignment, left_padding);
        const low_mem_end = low_shadow_start - 1;
        const low_shadow_end = (low_mem_end >> 3) + low_shadow_start;
        const high_mem_start = ((max_vm >> 3) + low_shadow_start) + 1;
        const high_shadow_start = (high_mem_start >> 3) + low_shadow_start;
        const high_shadow_end = (max_vm >> 3) + low_shadow_start;
        const shadow_gap_start = low_shadow_end + 1;
        const shadow_gap_end = high_shadow_start - 1;

        // Pad low shadow region on the left by a page
        const low_shadow_start_padded = low_shadow_start - heap.pageSize();
        const low_shadow = try reserveShadow(low_shadow_start_padded, low_shadow_end, options);
        _ = try reserveShadow(high_shadow_start, high_shadow_end, options);
        try protectShadowGap(shadow_gap_start, shadow_gap_end, options);

        return .{ .start_addr = @intFromPtr(low_shadow.ptr) };
    }

    /// Get the address of a gap in virtual memory space of at least `size` (with a certain amount
    /// of padding) that is aligned to the specified alignment.
    fn findVMGap(size: usize, alignment: usize, left_padding: usize) !usize {
        // Most of this logic is taken from LLVM:
        // https://github.com/llvm/llvm-project/blob/6619aa70071db7d3a589fe50474e19c58dbca8f9/compiler-rt/lib/sanitizer_common/sanitizer_mac.cpp#L1244
        const max_vm_address: std.c.mach_vm_address_t = max_vm + 1;
        // Start search past the first 512 GB of address space (reserved by macOS)
        var address: std.c.mach_vm_address_t = 0x8000000000;
        var free_begin: std.c.mach_vm_address_t = 0x8000000000;
        var kr: std.c.kern_return_t = 0; // KERN_SUCCESS
        while (kr == 0) {
            var vmsize: std.c.mach_vm_size_t = 0;
            var depth: std.c.natural_t = 0;
            var vminfo: std.c.vm_region_submap_info_64 = undefined;
            // TODO: should be VM_REGION_SUBMAP_INFO_COUNT_64
            var count: std.c.mach_msg_type_number_t = @sizeOf(std.c.vm_region_submap_info_64) / @sizeOf(std.c.natural_t);
            kr = std.c.mach_vm_region_recurse(
                std.c.mach_task_self(),
                &address,
                &vmsize,
                &depth,
                @ptrCast(&vminfo),
                &count,
            );
            if (address > max_vm_address) {
                address = max_vm_address;
                // We need to break after this
                kr = -1;
            } else if (kr == 1) { // KERN_INVALID_ADDRESS
                address = max_vm_address;
            } else if (kr == 53) { // KERN_DENIED
                return error.Denied;
            } else {
                panic("unknown mach_vm_region_recurse status code: {}", .{kr});
            }

            // Check if the region we got is big enough
            if (free_begin != address) {
                const gap_start = mem.alignForward(usize, free_begin + left_padding, alignment);
                const gap_end = mem.alignBackward(usize, @min(address, max_vm_address), alignment);
                const gap_size = gap_end -| gap_start;
                if (size < gap_size) {
                    return gap_start;
                }
            }

            // Move to next region
            address += vmsize;
            free_begin = address;
        }
        return error.GapNotFound;
    }

    pub fn asanRegisterImageGlobals(flag: *usize) callconv(.c) void {
        if (flag.* == 1) {
            return;
        }
        const globals = getImageGlobals(flag) orelse return;
        registerAsanGlobals(globals);
        flag.* = 1;
    }

    pub fn asanUnregisterImageGlobals(flag: *usize) callconv(.c) void {
        if (flag.* == 0) {
            return;
        }
        const globals = getImageGlobals(flag) orelse return;
        unregisterAsanGlobals(globals);
        flag.* = 0;
    }

    /// We find globals by using dladdr to find the mach image header given an address inside
    /// the instrumented image. We use the header to read the __asan_globals section provided by
    /// the ASan instrumentation.
    fn getImageGlobals(needle: *usize) ?[]const AsanGlobal {
        var info: std.c.dl_info = undefined;
        // Find the MachO image info
        if (std.c.dladdr(needle, &info) == 0) {
            return null;
        }
        // Get the header of the image
        const mh: *c.struct_mach_header_64 = @ptrCast(@alignCast(info.fbase));
        var size: c_ulong = 0;
        // NOTE: we can't use Zig's builtin facilities for getting section data as they are only
        // local to the current ASan runtime library, not the instrumented program. We are passed
        // the correct address at runtime (it's not compile-time known anyway).
        const globals_ptr = @as(
            ?[*]AsanGlobal,
            @ptrCast(@alignCast(c.getsectiondata(mh, "__DATA", "__asan_globals", &size))),
        ) orelse return null;
        if (size % @sizeOf(AsanGlobal) != 0) {
            // Shouldn't happen but of it it does then we should just quit
            return null;
        }
        return globals_ptr[0 .. size / @sizeOf(AsanGlobal)];
    }

    // Malloc size APIs
    pub extern "c" fn malloc_size(?*const anyopaque) usize;
    pub extern "c" fn malloc_good_size(usize) usize;

    // Zone APIs
    pub extern "c" fn malloc_create_zone(c.vm_size_t, c_uint) c.malloc_zone_t;
    pub extern "c" fn malloc_set_zone_name(?*c.malloc_zone_t, [*c]const u8) void;
    pub extern "c" fn malloc_destroy_zone(c.vm_size_t, c_uint) c.malloc_zone_t;
    pub extern "c" fn malloc_default_zone() ?*c.malloc_zone_t;
    pub extern "c" fn malloc_zone_from_ptr(?*const anyopaque) ?*c.malloc_zone_t;
    pub extern "c" fn malloc_zone_malloc(?*c.malloc_zone_t, usize) ?*anyopaque;
    pub extern "c" fn malloc_zone_calloc(?*c.malloc_zone_t, usize, usize) ?*anyopaque;
    pub extern "c" fn malloc_zone_valloc(?*c.malloc_zone_t, usize) ?*anyopaque;
    pub extern "c" fn malloc_zone_realloc(?*c.malloc_zone_t, ?*anyopaque, usize) ?*anyopaque;
    pub extern "c" fn malloc_zone_memalign(?*c.malloc_zone_t, usize, usize) ?*anyopaque;
    pub extern "c" fn malloc_zone_free(?*c.malloc_zone_t, ?*anyopaque) void;
    pub extern "c" fn malloc_zone_register(?*c.malloc_zone_t) void;

    var asan_zone: c.malloc_zone_t = undefined;
    var asan_zone_introspection: c.malloc_introspection_t = undefined;

    fn asanIntrospectionEnumerator(
        task: c_uint,
        ptr: ?*anyopaque,
        type_mask: c_uint,
        zone_address: c.vm_address_t,
        reader: ?*const c.memory_reader_t,
        recorder: ?*const c.vm_range_recorder_t,
    ) callconv(.c) c.kern_return_t {
        // We have no implementation for this
        _ = task;
        _ = ptr;
        _ = type_mask;
        _ = zone_address;
        _ = reader;
        _ = recorder;
        return c.KERN_FAILURE;
    }

    fn asanZoneIntrospectionGoodSize(zone: ?*c.malloc_zone_t, size: usize) callconv(.c) usize {
        _ = zone;
        // Probably okay to just return this, according to LLVM
        return size;
    }

    fn asanZoneIntrospectionCheck(zone: ?*c.malloc_zone_t) callconv(.c) c.boolean_t {
        _ = zone;
        @panic("UNIMPLEMENTED");
    }

    fn asanZoneIntrospectionPrint(zone: ?*c.malloc_zone_t, verbose: c.boolean_t) callconv(.c) void {
        _ = zone;
        _ = verbose;
        @panic("UNIMPLEMENTED");
    }

    fn asanZoneIntrospectionLog(zone: ?*c.malloc_zone_t, ptr: ?*anyopaque) callconv(.c) void {
        _ = ptr;
        _ = zone;
    }

    fn asanZoneIntrospectionForceLock(zone: ?*c.malloc_zone_t) callconv(.c) void {
        _ = zone;
        darwin_lock.lock();
    }

    fn asanZoneIntrospectionForceUnlock(zone: ?*c.malloc_zone_t) callconv(.c) void {
        _ = zone;
        darwin_lock.unlock();
    }

    fn asanZoneIntrospectionStatistics(zone: ?*c.malloc_zone_t, stats: ?*c.malloc_statistics_t) callconv(.c) void {
        _ = zone;
        _ = stats;
    }

    fn asanZoneIntrospectionZoneLocked(zone: ?*c.malloc_zone_t) callconv(.c) c.boolean_t {
        _ = zone;
        return 0;
    }

    pub fn asanMallocZoneSize(zone: ?*c.malloc_zone_t, ptr: ?*const anyopaque) callconv(.c) usize {
        _ = zone;
        return asanMallocSize(ptr);
    }

    pub fn asanMallocZoneMalloc(zone: ?*c.malloc_zone_t, n: usize) callconv(.c) ?*anyopaque {
        _ = zone;
        // Inline to propogate return address
        return @call(.always_inline, asanMalloc, .{n});
    }

    pub fn asanMallocZoneCalloc(zone: ?*c.malloc_zone_t, nmemb: usize, n: usize) callconv(.c) ?*anyopaque {
        _ = zone;
        if (!is_init.load(.acquire)) {
            @branchHint(.unlikely);
            // NOTE: ASan uses their dlsym allocator in this case. Not sure if this is necessary
            // for Zig ASan impl
            asanInit();
        }
        const result = instance.calloc(nmemb, n, .@"1", @returnAddress()) catch {
            setErrno(.NOMEM);
            return null;
        };
        return result.ptr;
    }

    pub fn asanMallocZoneValloc(zone: ?*c.malloc_zone_t, n: usize) callconv(.c) ?*anyopaque {
        _ = zone;
        // Inline to propogate return address
        return @call(.always_inline, asanValloc, .{n});
    }

    pub fn asanMallocZoneFree(zone: ?*c.malloc_zone_t, ptr: ?*anyopaque) callconv(.c) void {
        _ = zone;
        // NOTE: ASan checks if their dlsym allocator owns `ptr` here. Not sure if this is necessary
        // for Zig ASan impl
        @call(.always_inline, asanFree, .{ptr});
    }

    pub fn asanMallocZoneRealloc(zone: ?*c.malloc_zone_t, ptr: ?*anyopaque, new_size: usize) callconv(.c) ?*anyopaque {
        _ = zone;
        return @call(.always_inline, asanRealloc, .{ ptr, new_size });
    }

    pub fn asanMallocZoneDestroy(zone: ?*c.malloc_zone_t) callconv(.c) void {
        _ = zone;
    }

    pub fn asanMallocZoneMemalign(zone: ?*c.malloc_zone_t, alignment: usize, size: usize) callconv(.c) ?*anyopaque {
        _ = zone;
        return @call(.always_inline, asanMemalign, .{ alignment, size });
    }

    pub fn asanMallocCreateZone(start_size: c.vm_size_t, zone_flags: c_uint) callconv(.c) ?*c.malloc_zone_t {
        _ = start_size;
        _ = zone_flags;
        if (!is_init.load(.acquire)) {
            @branchHint(.unlikely);
            asanInit();
        }
        const allocated_size = mem.alignForward(usize, @sizeOf(@TypeOf(asan_zone)), heap.pageSize());
        const alloc = instance.allocate(allocated_size, .fromByteUnits(heap.pageSize()), @returnAddress()) catch {
            setErrno(.NOMEM);
            return null;
        };
        const new_zone: *c.malloc_zone_t = @ptrCast(@alignCast(alloc));
        new_zone.* = asan_zone;
        new_zone.zone_name = null;
        _ = std.c.mprotect(@ptrCast(@alignCast(alloc.ptr)), allocated_size, .{ .READ = true });
        return new_zone;
    }

    pub fn asanMallocSetZoneName(zone: ?*c.malloc_zone_t, name: [*c]const u8) void {
        const non_null_zone = zone orelse panicExtra(@returnAddress(), "passed null pointer to malloc_set_zone_name", .{});
        if (non_null_zone.introspect != asan_zone.introspect) {
            malloc_set_zone_name(zone, name);
            return;
        }
        // We're going to have to free this name later
        const new_name: ?[:0]const u8 = if (name) |s|
            instance.backing.printSentinel("asan-{s}", .{mem.span(s)}, 0) catch name
        else
            null;
        malloc_set_zone_name(zone, new_name);
    }

    pub fn asanMallocDestroyZone(zone: ?*c.malloc_zone_t) void {
        if (!is_init.load(.acquire)) {
            @branchHint(.unlikely);
            asanInit();
        }
        const non_null = zone orelse panicExtra(@returnAddress(), "passed null pointer to malloc_destroy_zone", .{});
        const allocated_size = mem.alignForward(usize, @sizeOf(@TypeOf(asan_zone)), heap.pageSize());
        const alloc_ptr: [*]u8 = @ptrCast(non_null);
        _ = std.c.mprotect(@ptrCast(@alignCast(alloc_ptr)), allocated_size, .{ .READ = true, .WRITE = true });
        if (non_null.zone_name) |name| {
            const span = mem.span(name);
            // We are responsible for freeing this zone's name if it starts with "asan-"
            if (mem.startsWith(u8, span, "asan-")) {
                instance.backing.free(span);
            }
        }
        instance.free(alloc_ptr) catch |e| reportFreeError(e, alloc_ptr, @returnAddress());
    }

    pub fn asanMallocDefaultZone() callconv(.c) ?*c.malloc_zone_t {
        return &asan_zone;
    }

    pub fn asanMallocZoneFromPtr(ptr: ?*const anyopaque) callconv(.c) ?*c.malloc_zone_t {
        const sizeFn = asan_zone.size orelse @panic("asan malloc zone size function not registered");
        const size = sizeFn(&asan_zone, ptr);
        if (size > 0) {
            // Probably from the ASan runtime...
            // We should have some magic value system that we can use to verify pointer owners
            // In any case, it doesn't matter too much because all zones are going to be almost
            // identical to sanitizer_zone
            return &asan_zone;
        }
        return malloc_zone_from_ptr(ptr);
    }

    pub fn asanMallocSize(ptr: ?*const anyopaque) callconv(.c) usize {
        const non_null = ptr orelse return 0;
        const header = AllocHeader.of(@ptrCast(@constCast(non_null))) orelse {
            @branchHint(.unlikely);
            // Not a pointer from ASan
            return 0;
        };
        // This might not actually be accurate depending on the backing allocator...
        return header.fullAllocSize();
    }

    pub fn asanMallocGoodSize(size: usize) callconv(.c) usize {
        const header: AllocHeader = .init(.@"1", size, undefined);
        return header.fullAllocSize();
    }

    pub fn initMallocZone() void {
        asan_zone_introspection = mem.zeroes(c.malloc_introspection_t);
        asan_zone_introspection.enumerator = &asanIntrospectionEnumerator;
        asan_zone_introspection.good_size = &asanZoneIntrospectionGoodSize;
        asan_zone_introspection.check = &asanZoneIntrospectionCheck;
        asan_zone_introspection.print = &asanZoneIntrospectionPrint;
        asan_zone_introspection.log = &asanZoneIntrospectionLog;
        asan_zone_introspection.force_lock = &asanZoneIntrospectionForceLock;
        asan_zone_introspection.force_unlock = &asanZoneIntrospectionForceUnlock;
        asan_zone_introspection.statistics = &asanZoneIntrospectionStatistics;
        asan_zone_introspection.zone_locked = &asanZoneIntrospectionZoneLocked;

        asan_zone = mem.zeroes(c.malloc_zone_t);
        asan_zone.version = 6;
        asan_zone.zone_name = "asan";
        asan_zone.size = &asanMallocZoneSize;
        asan_zone.malloc = &asanMallocZoneMalloc;
        asan_zone.calloc = &asanMallocZoneCalloc;
        asan_zone.valloc = &asanMallocZoneValloc;
        asan_zone.free = &asanMallocZoneFree;
        asan_zone.realloc = &asanMallocZoneRealloc;
        asan_zone.destroy = &asanMallocZoneDestroy;
        asan_zone.batch_malloc = null;
        asan_zone.batch_free = null;
        asan_zone.free_definite_size = null;
        asan_zone.memalign = &asanMallocZoneMemalign;
        asan_zone.introspect = &asan_zone_introspection;

        malloc_zone_register(&asan_zone);
    }

    /// Returns true if APPLE_ASAN_INIT_FOR_DLOPEN is set to 1. This environment variable should be
    /// used when the user wants to dlopen the ASan runtime during the execution of their instrumented
    /// program.
    pub fn isInitFromDlopen() bool {
        if (std.c.getenv("APPLE_ASAN_INIT_FOR_DLOPEN")) |value| {
            const s = mem.span(value);
            if (mem.eql(u8, "1", s)) {
                return true;
            }
        }
        return false;
    }
};

fn exportSymbol(comptime ptr: *const anyopaque, comptime name: [:0]const u8) void {
    @export(ptr, .{ .name = "__asan_" ++ name, .linkage = .strong, .visibility = .default });
}

fn interceptSymbol(comptime original: *const anyopaque, comptime replacement: *const anyopaque, comptime name: [:0]const u8) void {
    assert(@inComptime());
    if (native_os.isDarwin()) {
        // Interpositions for darwin
        const Interposition = extern struct {
            replacement: *const anyopaque,
            original: *const anyopaque,
        };
        @export(
            &Interposition{ .replacement = replacement, .original = original },
            .{ .name = "__interpose_" ++ name, .linkage = .weak, .visibility = .hidden, .section = "__DATA,__interpose" },
        );
    } else {
        @export(replacement, .{ .name = name, .linkage = .weak });
    }
}

// Mirrors https://github.com/llvm/llvm-project/blob/f53db0093959cc0b7b02194789b38de7ca718373/compiler-rt/lib/asan/asan_interface.inc
comptime {
    if (!builtin.is_test) {
        exportSymbol(&asanInit, "init");
        exportSymbol(&asanVersionMismatchCheck, "version_mismatch_check_v8");
        exportSymbol(&shadow_address, "shadow_memory_dynamic_address");
        exportSymbol(&detect_stack_uar, "option_detect_stack_use_after_return");

        exportSymbol(&asanReportStore1, "report_store1");
        exportSymbol(&asanReportStore2, "report_store2");
        exportSymbol(&asanReportStore4, "report_store4");
        exportSymbol(&asanReportStore8, "report_store8");
        exportSymbol(&asanReportStore16, "report_store16");
        exportSymbol(&asanReportStoreN, "report_store_n");

        exportSymbol(&asanReportLoad1, "report_load1");
        exportSymbol(&asanReportLoad2, "report_load2");
        exportSymbol(&asanReportLoad4, "report_load4");
        exportSymbol(&asanReportLoad8, "report_load8");
        exportSymbol(&asanReportLoad16, "report_load16");
        exportSymbol(&asanReportLoadN, "report_load_n");

        exportSymbol(&asanStackMalloc0, "stack_malloc_0");
        exportSymbol(&asanStackMalloc1, "stack_malloc_1");
        exportSymbol(&asanStackMalloc2, "stack_malloc_2");
        exportSymbol(&asanStackMalloc3, "stack_malloc_3");
        exportSymbol(&asanStackMalloc4, "stack_malloc_4");
        exportSymbol(&asanStackMalloc5, "stack_malloc_5");
        exportSymbol(&asanStackMalloc6, "stack_malloc_6");
        exportSymbol(&asanStackMalloc7, "stack_malloc_7");
        exportSymbol(&asanStackMalloc8, "stack_malloc_8");
        exportSymbol(&asanStackMalloc9, "stack_malloc_9");
        exportSymbol(&asanStackMalloc10, "stack_malloc_10");
        exportSymbol(&asanStackMalloc11, "stack_malloc_11");
        exportSymbol(&asanStackFree0, "stack_free_0");
        exportSymbol(&asanStackFree1, "stack_free_1");
        exportSymbol(&asanStackFree2, "stack_free_2");
        exportSymbol(&asanStackFree3, "stack_free_3");
        exportSymbol(&asanStackFree4, "stack_free_4");
        exportSymbol(&asanStackFree5, "stack_free_5");
        exportSymbol(&asanStackFree6, "stack_free_6");
        exportSymbol(&asanStackFree7, "stack_free_7");
        exportSymbol(&asanStackFree8, "stack_free_8");
        exportSymbol(&asanStackFree9, "stack_free_9");
        exportSymbol(&asanStackFree10, "stack_free_10");
        exportSymbol(&asanStackFree11, "stack_free_11");

        exportSymbol(&asanHandleNoReturn, "handle_no_return");

        exportSymbol(&asanSetShadow00, "set_shadow_00");
        exportSymbol(&asanSetShadow01, "set_shadow_01");
        exportSymbol(&asanSetShadow02, "set_shadow_02");
        exportSymbol(&asanSetShadow03, "set_shadow_03");
        exportSymbol(&asanSetShadow04, "set_shadow_04");
        exportSymbol(&asanSetShadow05, "set_shadow_05");
        exportSymbol(&asanSetShadow06, "set_shadow_06");
        exportSymbol(&asanSetShadow07, "set_shadow_07");
        exportSymbol(&asanSetShadowf1, "set_shadow_f1");
        exportSymbol(&asanSetShadowf2, "set_shadow_f2");
        exportSymbol(&asanSetShadowf3, "set_shadow_f3");
        exportSymbol(&asanSetShadowf5, "set_shadow_f5");
        exportSymbol(&asanSetShadowf8, "set_shadow_f8");

        exportSymbol(&asanAddressIsPoisoned, "address_is_poisoned");
        exportSymbol(&asanRegionIsPoisoned, "region_is_poisoned");

        exportSymbol(&asanMemcpy, "memcpy");
        exportSymbol(&asanMemset, "memset");
        exportSymbol(&asanMemmove, "memmove");

        if (native_os.isDarwin()) {
            exportSymbol(&darwin.asanRegisterImageGlobals, "register_image_globals");
            exportSymbol(&darwin.asanUnregisterImageGlobals, "unregister_image_globals");
        } else if (native_os == .linux) {
            exportSymbol(&linux.asanRegisterElfGlobals, "register_elf_globals");
            exportSymbol(&linux.asanUnregisterElfGlobals, "unregister_elf_globals");
        }
        exportSymbol(&asanBeforeDynamicInit, "before_dynamic_init");
        exportSymbol(&asanAfterDynamicInit, "after_dynamic_init");

        interceptSymbol(&malloc, &asanMalloc, "malloc");
        interceptSymbol(&calloc, &asanCalloc, "calloc");
        interceptSymbol(&realloc, &asanRealloc, "realloc");
        interceptSymbol(&reallocf, &asanReallocf, "reallocf");
        interceptSymbol(&valloc, &asanValloc, "valloc");
        interceptSymbol(&aligned_alloc, &asanAlignedAlloc, "aligned_alloc");
        interceptSymbol(&posix_memalign, &asanPosixMemalign, "posix_memalign");
        interceptSymbol(&free, &asanFree, "free");

        if (native_os.isDarwin()) {
            // Extra Darwin APIs for extra information about the system allocator
            interceptSymbol(&darwin.malloc_size, &darwin.asanMallocSize, "malloc_size");
            interceptSymbol(&darwin.malloc_good_size, &darwin.asanMallocGoodSize, "malloc_good_size");
        }

        // TODO: on macOS, these interceptions aren't actually working. I'm pretty sure that the
        // root cause is that the original `memcpy` and other memintrinsics are actually pointing
        // to the compiler_rt's implementation of these intrinsics as opposed to the system ones.
        // This bug is reproducible by compiling a static library wihtout ASan instrumentation,
        // and linking it to a binary instrumented with ASan. If the static library uses the
        // memintrinsics in an undefined way, no error is reported. It is not possible to reproduce
        // with an instrumented binary because LLVM inserts __asan_mem* as the memintrinsics functions
        // where applicable.
        interceptSymbol(&memcpy, &asanMemcpy, "memcpy");
        interceptSymbol(&memset, &asanMemset, "memset");
        interceptSymbol(&memmove, &asanMemmove, "memmove");

        interceptSymbol(&strcpy, &asanStrcpy, "strcpy");
        interceptSymbol(&strncpy, &asanStrncpy, "strncpy");
        interceptSymbol(&strlen, &asanStrlen, "strlen");
        interceptSymbol(&strcmp, &asanStrcmp, "strcmp");
        interceptSymbol(&strdup, &asanStrdup, "strdup");
        interceptSymbol(&strcat, &asanStrcat, "strcat");

        if (native_os.isDarwin()) {
            // Darwin zone APIs
            interceptSymbol(&darwin.malloc_create_zone, &darwin.asanMallocCreateZone, "malloc_create_zone");
            interceptSymbol(&darwin.malloc_destroy_zone, &darwin.asanMallocDestroyZone, "malloc_destroy_zone");
            interceptSymbol(&darwin.malloc_default_zone, &darwin.asanMallocDefaultZone, "malloc_default_zone");
            interceptSymbol(&darwin.malloc_zone_from_ptr, &darwin.asanMallocZoneFromPtr, "malloc_zone_from_ptr");
            interceptSymbol(&darwin.malloc_zone_malloc, &darwin.asanMallocZoneMalloc, "malloc_zone_malloc");
            interceptSymbol(&darwin.malloc_zone_calloc, &darwin.asanMallocZoneCalloc, "malloc_zone_calloc");
            interceptSymbol(&darwin.malloc_zone_valloc, &darwin.asanMallocZoneValloc, "malloc_zone_valloc");
            interceptSymbol(&darwin.malloc_zone_realloc, &darwin.asanMallocZoneRealloc, "malloc_zone_realloc");
            interceptSymbol(&darwin.malloc_zone_memalign, &darwin.asanMallocZoneMemalign, "malloc_zone_memalign");
            interceptSymbol(&darwin.malloc_zone_free, &darwin.asanMallocZoneFree, "malloc_zone_free");
        }
    }
}

/// Special backing allocator for Sanitizer that uses a fixed buffer
const TestAllocator = struct {
    io: std.Io,
    /// Not a backing allocator. Used other allocations not related to the sanitizer runtime
    gpa: mem.Allocator,
    /// Backing allocator
    fba: heap.FixedBufferAllocator,
    shadow: ShadowMemory,
    /// Protects `alive_allocations` and `frees`
    mutex: std.Io.Mutex = .init,
    alive_allocations: std.AutoHashMapUnmanaged(usize, StackTrace) = .empty,
    frees: usize = 0,
    // Allocation stack trace size
    stack_trace_size: usize = default_stack_trace_size,

    const default_stack_trace_size = 6;

    pub fn init(io: std.Io, gpa: mem.Allocator, buf: []u8) TestAllocator {
        assert(buf.len % 9 == 0);
        const main_region = (buf.len / 9) * 8;
        return .{
            .io = io,
            // Fixed buffer allocator will take the first 8/9ths of the region, and the shadow
            // memory will occupy the last 1/8th.
            .fba = .init(buf[0..main_region]),
            .shadow = .{ .start_addr = @intFromPtr(&buf[main_region]), .base = @intFromPtr(buf.ptr) },
            .gpa = gpa,
        };
    }

    pub fn deinit(self: *TestAllocator) void {
        if (self.alive_allocations.size > 0) {
            const stderr = std.debug.lockStderr(&.{}).terminal();
            defer std.debug.unlockStderr();
            var it = self.alive_allocations.iterator();
            while (it.next()) |entry| {
                stderr.writer.print("leaked address 0x{x}:\n", .{entry.key_ptr.*}) catch {};
                std.debug.writeStackTrace(entry.value_ptr, stderr) catch {};
            }
        }
        self.alive_allocations.deinit(self.gpa);
    }

    pub fn allocator(self: *TestAllocator) mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = testFree,
            },
        };
    }

    fn alloc(ctx: *anyopaque, n: usize, alignment: mem.Alignment, ra: usize) ?[*]u8 {
        const self: *TestAllocator = @ptrCast(@alignCast(ctx));
        const result = self.fba.allocator().rawAlloc(n, alignment, ra);
        if (result) |ptr| {
            self.mutex.lock(self.io) catch @panic("mutex lock should not cancel");
            defer self.mutex.unlock(self.io);
            self.setAllocated(ptr, ra);
        }
        return result;
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: mem.Alignment, new_size: usize, ra: usize) bool {
        const self: *TestAllocator = @ptrCast(@alignCast(ctx));
        return self.fba.allocator().rawResize(buf, alignment, new_size, ra);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *TestAllocator = @ptrCast(@alignCast(ctx));
        const result = self.fba.allocator().rawRemap(memory, alignment, new_len, ra);
        if (result) |ptr| {
            self.mutex.lock(self.io) catch @panic("mutex lock should not cancel");
            defer self.mutex.unlock(self.io);
            self.setFreed(memory.ptr);
            self.setAllocated(ptr, ra);
        }
        return result;
    }

    fn testFree(ctx: *anyopaque, buf: []u8, alignment: mem.Alignment, ra: usize) void {
        const self: *TestAllocator = @ptrCast(@alignCast(ctx));
        self.fba.allocator().rawFree(buf, alignment, ra);
        self.mutex.lock(self.io) catch @panic("mutex lock should not cancel");
        defer self.mutex.unlock(self.io);
        self.setFreed(buf.ptr);
    }

    /// Assumes lock is held
    fn setAllocated(self: *TestAllocator, ptr: [*]u8, ra: usize) void {
        const addr_buf = self.gpa.alloc(usize, self.stack_trace_size) catch @panic("OOM");
        const stack_trace = std.debug.captureCurrentStackTrace(.{ .first_address = ra }, addr_buf);
        self.alive_allocations.put(self.gpa, @intFromPtr(ptr), stack_trace) catch @panic("OOM");
    }

    /// Assumes lock is held
    fn setFreed(self: *TestAllocator, ptr: [*]u8) void {
        if (self.alive_allocations.fetchRemove(@intFromPtr(ptr))) |kv| {
            const buf_addrs_ptr: [*]usize = kv.value.return_addresses.ptr;
            self.gpa.free(buf_addrs_ptr[0..self.stack_trace_size]);
            self.frees += 1;
        }
    }
};

test "basic allocation lifecycle" {
    var threaded_io: std.Io.Threaded = .init(mem.Allocator.failing, .{});
    const buffer = heap.page_allocator.alloc(u8, 9216) catch @panic("OOM");
    defer heap.page_allocator.free(buffer);
    // Use smp_allocator as the gpa since we explicitly do not want the leak detection of
    // std.testing.allocator. TestAllocator has its own leak detection.
    var ta: TestAllocator = .init(threaded_io.io(), heap.smp_allocator, buffer);
    defer ta.deinit();
    const allocator = ta.allocator();
    var sanitizer: Sanitizer = try .init(threaded_io.io(), allocator, ta.shadow, .{});
    defer sanitizer.deinit();
    const buf = try sanitizer.allocate(10, .@"32", @returnAddress());
    try std.testing.expectEqual(buf.len, 10);
    const buf_addr = @intFromPtr(buf.ptr);
    try std.testing.expect(mem.Alignment.@"32".check(buf_addr));
    // Left redzone (detect buffer overflow)
    try std.testing.expect(sanitizer.addressIsPoisoned(buf_addr - 10));
    // Right redzone (detect buffer overflow)
    try std.testing.expect(sanitizer.addressIsPoisoned(buf_addr + 20));
    try std.testing.expect(sanitizer.addressIsPoisoned(buf_addr + 10));
    try std.testing.expect(!sanitizer.addressIsPoisoned(buf_addr + 9));
    try std.testing.expectEqual(null, sanitizer.memoryIsPoisoned(buf));
    // Make sure memoryIsPoisoned returns correct address
    try std.testing.expectEqual(buf_addr + 10, @intFromPtr(sanitizer.memoryIsPoisoned(buf.ptr[0..11])));
    // try std.testing.expectError(error.NotAllocated, sanitizer.free(buf.ptr + 1));
    try std.testing.expectEqual(0, Sanitizer.local_quarantine.size);
    // Free to local quarantine
    try sanitizer.free(buf.ptr);
    try std.testing.expect(Sanitizer.local_quarantine.size > buf.len);
    try std.testing.expectEqual(1, Sanitizer.local_quarantine.allocs.items.len);
    // Detect UAF
    try std.testing.expectEqual(buf_addr, @intFromPtr(sanitizer.memoryIsPoisoned(buf)));
    try std.testing.expect(sanitizer.addressIsPoisoned(buf_addr + 9));
    // Attempt to free again
    try std.testing.expectError(error.DoubleFree, sanitizer.free(buf.ptr));
}

test "fake stack (not enabled)" {
    var threaded_io: std.Io.Threaded = .init(mem.Allocator.failing, .{});
    const buffer = heap.page_allocator.alloc(u8, 9216) catch @panic("OOM");
    defer heap.page_allocator.free(buffer);
    var ta: TestAllocator = .init(threaded_io.io(), heap.smp_allocator, buffer);
    defer ta.deinit();
    const allocator = ta.allocator();
    var sanitizer: Sanitizer = try .init(threaded_io.io(), allocator, ta.shadow, .{ .detect_stack_uar = false });
    defer sanitizer.deinit();
    // No fake stack
    try std.testing.expectEqual(null, sanitizer.allocStackFrame(.@"1", 10, @frameAddress()));
    // Should not fail even with bogus pointer
    try sanitizer.freeStackFrame(.@"1", @ptrFromInt(0xdeadbeef));
}

// TODO: the fake stack backing allocator is giving us memory that our fba does not cover.
//       This test itself is not well designed. Fake stack cannot be unit tested as is.
//       We need some in-test escape hatch...
// test "fake stack" {
//     var threaded_io: std.Io.Threaded = .init(mem.Allocator.failing, .{});
//     const buffer = heap.page_allocator.alloc(u8, 9216) catch @panic("OOM");
//     defer heap.page_allocator.free(buffer);
//     var ta: TestAllocator = .init(threaded_io.io(), heap.smp_allocator, buffer);
//     defer ta.deinit();
//     const allocator = ta.allocator();
//     var sanitizer: Sanitizer = try .init(threaded_io.io(), allocator, ta.shadow, .{ .detect_stack_uar = true });
//     defer sanitizer.deinit();
//     const frame = sanitizer.allocStackFrame(.@"1", 10, @frameAddress()) orelse return error.ExpectedStackFrame;
//     try std.testing.expectEqual(null, sanitizer.memoryIsPoisoned(frame[0..10]));
//     const frame_addr = @intFromPtr(frame);
//     // Right redzone
//     try std.testing.expect(sanitizer.addressIsPoisoned(frame_addr + 10));
//     try std.testing.expect(sanitizer.addressIsPoisoned(frame_addr + 30));
//     const saved_flag: **FakeFrame.Flag = .saved(frame[0..FakeStack.SizeClass.@"1".size()]);
//     // The runtime should set the flag when the frame is being used
//     try std.testing.expectEqual(.in_use, saved_flag.*.*);
//     try sanitizer.freeStackFrame(.@"1", frame);
//     // The runtime should unset the flag when the frame is freed
//     try std.testing.expectEqual(.unused, saved_flag.*.*);
//     // Stack memory is now poisoned
//     try std.testing.expectEqual(frame, sanitizer.memoryIsPoisoned(frame[0..10]));
// }

test "global quarantine" {
    var threaded_io: std.Io.Threaded = .init(mem.Allocator.failing, .{});
    const buffer = heap.page_allocator.alloc(u8, 9216) catch @panic("OOM");
    defer heap.page_allocator.free(buffer);
    var ta: TestAllocator = .init(threaded_io.io(), heap.smp_allocator, buffer);
    defer ta.deinit();
    const allocator = ta.allocator();
    var sanitizer: Sanitizer = try .init(threaded_io.io(), allocator, ta.shadow, .{});
    defer sanitizer.deinit();
    const buf1 = try sanitizer.allocate(200, .@"8", @returnAddress());
    try sanitizer.free(buf1.ptr);
    // The backing allocator should not have anything to free
    try std.testing.expectEqual(0, ta.frees);
    const buf2 = try sanitizer.allocate(500, .@"8", @returnAddress());
    try sanitizer.free(buf2.ptr);
    // At this point, the memory should have moved to the global quarantine
    try std.testing.expectEqual(0, ta.frees);
    const buf3 = try sanitizer.allocate(2000, .@"8", @returnAddress());
    try sanitizer.free(buf3.ptr);
    // Freeing a giant buffer should actually free everything. We don't specifically test for
    // 3 allocations freed because the Sanitizer is allowed to make allocations during the
    // global quarantine drain
    try std.testing.expect(ta.frees >= 3);
}

test "memintrinsics" {
    var threaded_io: std.Io.Threaded = .init(mem.Allocator.failing, .{});
    const buffer = heap.page_allocator.alloc(u8, 9216) catch @panic("OOM");
    defer heap.page_allocator.free(buffer);
    var ta: TestAllocator = .init(threaded_io.io(), heap.smp_allocator, buffer);
    defer ta.deinit();
    const allocator = ta.allocator();
    var sanitizer: Sanitizer = try .init(threaded_io.io(), allocator, ta.shadow, .{});
    defer sanitizer.deinit();
    const buf1 = try sanitizer.allocate(37, .@"8", @returnAddress());
    defer sanitizer.free(buf1.ptr) catch {};
    // Test memset
    try sanitizer.memset(buf1.ptr, 'D', 11);
    try std.testing.expectEqualSlices(u8, &@as([10]u8, @splat('D')), buf1[0..10]);
    try std.testing.expectError(error.WriteToPoisoned, sanitizer.memset(buf1.ptr, 'X', 40));
    const buf2 = try sanitizer.allocate(55, .@"8", @returnAddress());
    defer sanitizer.free(buf2.ptr) catch {};
    try sanitizer.memset(buf2.ptr, 'A', 55);
    // Test memcpy
    try std.testing.expectError(error.WriteToPoisoned, sanitizer.memcpy(buf1.ptr, buf2.ptr, 55));
    try std.testing.expectError(error.ReadFromPoisoned, sanitizer.memcpy(buf2.ptr, buf1.ptr, 55));
    try std.testing.expectError(error.RegionsOverlap, sanitizer.memcpy(buf1[5..].ptr, buf1.ptr, 10));
    try sanitizer.memcpy(buf1.ptr, buf2.ptr, 37);
    try std.testing.expectEqualSlices(u8, &@as([37]u8, @splat('A')), buf1);
    // Test memmove
    try std.testing.expectError(error.WriteToPoisoned, sanitizer.memmove(buf1.ptr, buf2.ptr, 55));
    try std.testing.expectError(error.ReadFromPoisoned, sanitizer.memmove(buf2.ptr, buf1.ptr, 55));
    buf1[0] = 'B';
    try sanitizer.memmove(buf1[1..].ptr, buf1.ptr, 5);
    try std.testing.expectEqualSlices(u8, &.{ 'B', 'B', 'A', 'A', 'A' }, buf1[0..5]);
    try std.testing.expectEqualSlices(u8, &@as([32]u8, @splat('A')), buf1[5..]);
}
