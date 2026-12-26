#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef uint32_t uint;
typedef uint64_t ulong;

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() = default;
    explicit bfloat16_t(float v) {
        uint32_t u;
        memcpy(&u, &v, 4);
        bits = v != v ? 0x7fc0 : uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    operator float() const {
        uint32_t u = uint32_t(bits) << 16;
        float v;
        memcpy(&v, &u, 4);
        return v;
    }
};
typedef bfloat16_t bfloat;

struct uint3 { uint x, y, z; };
struct alignas(16) uint4 {
    uint v[4];
    uint4() = default;
    explicit uint4(uint a) : v{a, a, a, a} {}
    uint operator[](uint i) const { return v[i]; }
};
struct ulong2 { ulong x, y; ulong2(ulong a, ulong b) : x(a), y(b) {} };

template <typename A> inline A clamp(A v, A lo, A hi) { return std::min(std::max(v, lo), hi); }
using std::max;
using std::min;
inline float rsqrt(float v) { return 1.0f / std::sqrt(v); }
namespace fast { inline float exp2(float v) { return std::exp2(v); } }

struct Fiber { void *stack_pointer; std::vector<char> stack; bool finished; };
struct Barrier { int size, arrived; long generation; };
struct Shared { const void *slot[32]; float number[32]; };

extern "C" void pixr_switch(void **from, void *to);
asm(R"(
.text
.hidden pixr_switch
.globl pixr_switch
pixr_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
)");

static void *scheduler;
static std::vector<Fiber> fibers;
static std::vector<Barrier> simd_gates;
static std::vector<Shared> simd_shared;
static Barrier group_gate;
static int current;
static uint3 group_at, group_count, group_size;

inline void yield_fiber() {
    pixr_switch(&fibers[current].stack_pointer, scheduler);
}
inline void pass(Barrier &gate) {
    long seen = gate.generation;
    if (++gate.arrived == gate.size) {
        gate.arrived = 0;
        ++gate.generation;
        return;
    }
    while (gate.generation == seen) yield_fiber();
}
inline int my_simd() { return current / 32; }
inline int my_lane() { return current % 32; }
inline void simd_pass() { pass(simd_gates[my_simd()]); }

namespace mem_flags { enum flag { mem_none, mem_threadgroup }; }
inline void threadgroup_barrier(mem_flags::flag) { pass(group_gate); }
inline void simdgroup_barrier(mem_flags::flag) { simd_pass(); }

inline float simd_sum(float v) {
    Shared &shared = simd_shared[my_simd()];
    shared.number[my_lane()] = v;
    simd_pass();
    float total = 0.0f;
    for (float part : shared.number) total += part;
    simd_pass();
    return total;
}
inline float simd_shuffle_xor(float v, int mask) {
    Shared &shared = simd_shared[my_simd()];
    shared.number[my_lane()] = v;
    simd_pass();
    float out = shared.number[my_lane() ^ mask];
    simd_pass();
    return out;
}

template <typename E, int R, int C> struct simdgroup_matrix {
    E held[2];
    E *thread_elements() { return held; }
};
inline int element_row(int lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
inline int element_column(int lane) { return ((lane & 8) >> 1) | ((lane & 1) << 1); }

template <typename E, int R, int C> simdgroup_matrix<E, R, C> make_filled_simdgroup_matrix(E v) {
    return {{v, v}};
}
template <typename E, int R, int C>
void simdgroup_load(simdgroup_matrix<E, R, C> &m, const E *from, ulong stride, ulong2 origin = ulong2(0, 0),
                    bool transposed = false) {
    int r = element_row(my_lane()), c = element_column(my_lane());
    for (int e = 0; e < 2; ++e) {
        m.held[e] = transposed ? from[(c + e) * stride + r] : from[r * stride + c + e];
    }
}
template <typename D, typename A, typename B>
void simdgroup_multiply_accumulate(simdgroup_matrix<D, 8, 8> &d, const simdgroup_matrix<A, 8, 8> &a,
                                   const simdgroup_matrix<B, 8, 8> &b, const simdgroup_matrix<D, 8, 8> &add) {
    Shared &shared = simd_shared[my_simd()];
    const void *pair[2] = {&a, &b};
    shared.slot[my_lane()] = pair;
    simd_pass();
    int r = element_row(my_lane()), c = element_column(my_lane());
    D out[2] = {add.held[0], add.held[1]};
    for (int k = 0; k < 8; ++k) {
        int left = ((r & 4) << 2) | ((r & 3) << 1) | ((k & 4) << 1) | ((k & 2) >> 1);
        const auto &ma = *(const simdgroup_matrix<A, 8, 8> *)((const void *const *)shared.slot[left])[0];
        for (int e = 0; e < 2; ++e) {
            int column = c + e;
            int right = ((k & 4) << 2) | ((k & 3) << 1) | ((column & 4) << 1) | ((column & 2) >> 1);
            const auto &mb = *(const simdgroup_matrix<B, 8, 8> *)((const void *const *)shared.slot[right])[1];
            out[e] = D(float(out[e]) + float(ma.held[k & 1]) * float(mb.held[column & 1]));
        }
    }
    simd_pass();
    d.held[0] = out[0];
    d.held[1] = out[1];
}

static void (*kernel_body)();
static void fiber_main() {
    kernel_body();
    fibers[current].finished = true;
    yield_fiber();
}

static void run_grid(void (*body)(), uint3 grid, uint3 group) {
    kernel_body = body;
    group_size = group;
    group_count = {(grid.x + group.x - 1) / group.x, (grid.y + group.y - 1) / group.y,
                   (grid.z + group.z - 1) / group.z};
    fibers.resize(group.x * group.y * group.z);
    for (auto &fiber : fibers) fiber.stack.resize(256 * 1024);
    for (uint z = 0; z < group_count.z; ++z)
        for (uint y = 0; y < group_count.y; ++y)
            for (uint x = 0; x < group_count.x; ++x) {
                group_at = {x, y, z};
                int count = int(fibers.size());
                simd_gates.assign((count + 31) / 32, Barrier{32, 0, 0});
                simd_shared.assign((count + 31) / 32, Shared{});
                group_gate = Barrier{count, 0, 0};
                int left = 0;
                for (int i = 0; i < count; ++i) {
                    uint tx = i % group.x, ty = i / group.x % group.y, tz = i / group.x / group.y;
                    Fiber &fiber = fibers[i];
                    fiber.finished = x * group.x + tx >= grid.x || y * group.y + ty >= grid.y || z * group.z + tz >= grid.z;
                    left += !fiber.finished;
                    void **top = (void **)((uintptr_t)(fiber.stack.data() + fiber.stack.size()) & ~uintptr_t(15));
                    top[-2] = (void *)fiber_main;
                    std::fill(top - 8, top - 2, nullptr);
                    fiber.stack_pointer = top - 8;
                }
                while (left) {
                    left = 0;
                    for (current = 0; current < count; ++current) {
                        if (fibers[current].finished) continue;
                        pixr_switch(&scheduler, fibers[current].stack_pointer);
                        left += !fibers[current].finished;
                    }
                }
            }
}

#define thread_position_in_threadgroup \
    uint3{uint(current) % group_size.x, uint(current) / group_size.x % group_size.y, \
          uint(current) / group_size.x / group_size.y}
#define threadgroup_position_in_grid group_at
#define threadgroups_per_grid group_count
#define simdgroup_index_in_threadgroup uint(current / 32)
#define thread_index_in_simdgroup uint(current % 32)
#define thread_position_in_grid \
    uint3{group_at.x * group_size.x + thread_position_in_threadgroup.x, \
          group_at.y * group_size.y + thread_position_in_threadgroup.y, \
          group_at.z * group_size.z + thread_position_in_threadgroup.z}
