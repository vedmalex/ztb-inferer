const std = @import("std");

const BlockQ8_0 = extern struct {
    d: f16,
    qs: [32]i8,
};

fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);
    var acc2: @Vector(4, f32) = @splat(0.0);
    var acc3: @Vector(4, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        acc0 = @mulAdd(@Vector(4, f32), a[i..][0..4].*, b[i..][0..4].*, acc0);
        acc1 = @mulAdd(@Vector(4, f32), a[i + 4 ..][0..4].*, b[i + 4 ..][0..4].*, acc1);
        acc2 = @mulAdd(@Vector(4, f32), a[i + 8 ..][0..4].*, b[i + 8 ..][0..4].*, acc2);
        acc3 = @mulAdd(@Vector(4, f32), a[i + 12 ..][0..4].*, b[i + 12 ..][0..4].*, acc3);
    }
    var acc = (acc0 + acc1) + (acc2 + acc3);
    while (i + 4 <= n) : (i += 4) {
        acc = @mulAdd(@Vector(4, f32), a[i..][0..4].*, b[i..][0..4].*, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

fn matvecF32(w: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    for (0..rows) |r| {
        const off = r * cols;
        out[r] = dotF32(w[off .. off + cols], x[0..cols]);
    }
}

fn quantizeQ8_0(x: []const f32, out_blocks: []BlockQ8_0) void {
    const n_blocks = x.len / 32;
    for (0..n_blocks) |b| {
        const off = b * 32;
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const v = @abs(x[off + j]);
            if (v > amax) amax = v;
        }
        const d: f32 = amax / 127.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        out_blocks[b].d = @floatCast(d);
        for (0..32) |j| {
            const scaled = x[off + j] * id;
            const rounded = if (scaled >= 0.0) scaled + 0.5 else scaled - 0.5;
            const clamped = @min(127.0, @max(-127.0, rounded));
            out_blocks[b].qs[j] = @intFromFloat(clamped);
        }
    }
}

fn dotQ8_0(w: []const BlockQ8_0, x: []const BlockQ8_0) f32 {
    var sum: f32 = 0.0;
    for (0..w.len) |b| {
        const dw: f32 = @floatCast(w[b].d);
        const dx: f32 = @floatCast(x[b].d);
        const vw: @Vector(32, i8) = w[b].qs;
        const vx: @Vector(32, i8) = x[b].qs;
        const prod: @Vector(32, i32) = @as(@Vector(32, i32), vw) * @as(@Vector(32, i32), vx);
        const dot_i32: i32 = @reduce(.Add, prod);
        sum += (dw * dx) * @as(f32, @floatFromInt(dot_i32));
    }
    return sum;
}

fn matvecQ8_0(w: []const BlockQ8_0, x: []const BlockQ8_0, out: []f32, rows: usize, blocks_per_row: usize) void {
    for (0..rows) |r| {
        const off = r * blocks_per_row;
        out[r] = dotQ8_0(w[off .. off + blocks_per_row], x[0..blocks_per_row]);
    }
}

fn fillF32(alloc: std.mem.Allocator, n: usize, modulus: usize, scale: f32) ![]f32 {
    const v = try alloc.alloc(f32, n);
    for (0..n) |i| {
        const m: f32 = @floatFromInt(i % modulus);
        const h: f32 = @floatFromInt(modulus / 2);
        v[i] = (m - h) * scale;
    }
    return v;
}

pub fn main() !void {
    const alloc = std.heap.page_allocator;
    const rows: usize = 4096;
    const cols: usize = 1024;
    const iters: usize = 50;

    const w = try fillF32(alloc, rows * cols, 19, 0.05);
    defer alloc.free(w);
    const x = try fillF32(alloc, cols, 13, 0.1);
    defer alloc.free(x);
    const out = try alloc.alloc(f32, rows);
    defer alloc.free(out);

    var ts0: std.posix.timespec = undefined;
    var ts1: std.posix.timespec = undefined;

    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
    var chk_f32: f32 = 0.0;
    for (0..iters) |it| {
        matvecF32(w, x, out, rows, cols);
        std.mem.doNotOptimizeAway(&out[0]);
        chk_f32 += out[it % rows];
    }
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
    const dt_f32_ms: i64 = @divTrunc((@as(i64, ts1.sec) - @as(i64, ts0.sec)) * 1_000_000_000 + (@as(i64, ts1.nsec) - @as(i64, ts0.nsec)), 1_000_000);

    const blocks_per_row = cols / 32;
    const w_q8 = try alloc.alloc(BlockQ8_0, rows * blocks_per_row);
    defer alloc.free(w_q8);
    const x_q8 = try alloc.alloc(BlockQ8_0, blocks_per_row);
    defer alloc.free(x_q8);
    quantizeQ8_0(w, w_q8);
    quantizeQ8_0(x, x_q8);

    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
    var chk_q8: f32 = 0.0;
    for (0..iters) |it| {
        matvecQ8_0(w_q8, x_q8, out, rows, blocks_per_row);
        std.mem.doNotOptimizeAway(&out[0]);
        chk_q8 += out[it % rows];
    }
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
    const dt_q8_ms: i64 = @divTrunc((@as(i64, ts1.sec) - @as(i64, ts0.sec)) * 1_000_000_000 + (@as(i64, ts1.nsec) - @as(i64, ts0.nsec)), 1_000_000);

    var buf: [256]u8 = undefined;
    const msg = try std.fmt.bufPrint(&buf, "zig_bench f32_ms={d} q8_ms={d} chk_f32={d} chk_q8={d}\n", .{
        dt_f32_ms,
        dt_q8_ms,
        @as(i64, @intFromFloat(chk_f32)),
        @as(i64, @intFromFloat(chk_q8)),
    });
    _ = std.c.write(1, msg.ptr, msg.len);
}
