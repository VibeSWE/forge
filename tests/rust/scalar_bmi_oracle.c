// Independent scalar reference for the exported Rust probes. Do not use
// BMI intrinsics here: zero, modulo-width counts and signed shifts are
// checked even when both compilers happen to select the same instruction.
#include <stdint.h>
#include <stdio.h>

#define DECL(t, w) \
    extern void enabled##w(t, t, uint32_t, t *); \
    extern void disabled##w(t, t, uint32_t, t *)
DECL(uint64_t, 64);
DECL(uint32_t, 32);
DECL(uint16_t, 16);
DECL(uint8_t, 8);
extern uint64_t bit_ops(uint64_t, uint64_t, uint32_t, uint32_t);

static uint64_t state = 0xa71364b17ULL;
static uint64_t next(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}
static uint64_t mask(unsigned w) {
    return w == 64 ? UINT64_MAX : (1ULL << w) - 1;
}
static unsigned clz(uint64_t x, unsigned w) {
    unsigned c = 0;
    for (unsigned i = w; i && !(x & (1ULL << (i - 1))); i--) c++;
    return c;
}
static unsigned ctz(uint64_t x, unsigned w) {
    unsigned c = 0;
    while (c < w && !(x & (1ULL << c))) c++;
    return c;
}
static unsigned pop(uint64_t x) {
    unsigned c = 0;
    while (x) { c++; x &= x - 1; }
    return c;
}

static void reference(uint64_t x, uint64_t y, uint32_t n, unsigned w,
                      uint64_t out[11]) {
    unsigned k = n % w, rot = 13 % w;
    uint64_t m = mask(w);
    x &= m;
    y &= m;
    out[0] = (x << k) & m;
    out[1] = x >> k;
    out[2] = (x >> k) | ((x >> (w - 1)) ? m ^ (m >> k) : 0);
    out[3] = (~x) & y;
    out[4] = x & -x;
    out[5] = x & (x - 1);
    out[6] = x & ((1ULL << k) - 1);
    out[7] = clz(x, w);
    out[8] = ctz(x, w);
    out[9] = pop(x);
    out[10] = ((x >> rot) | (x << (w - rot))) & m;
}

#define CHECK(t, w) do { \
    t x = (t)xx, y = (t)yy, enabled[11], disabled[11]; \
    uint64_t expected[11]; \
    reference(x, y, n, w, expected); \
    enabled##w(x, y, n, enabled); \
    disabled##w(x, y, n, disabled); \
    for (unsigned j = 0; j < 11; j++) { \
        if (enabled[j] != expected[j] || disabled[j] != expected[j]) { \
            fprintf(stderr, "width=%u n=%u x=%llx y=%llx op=%u " \
                    "enabled=%llx disabled=%llx expected=%llx\n", \
                    w, n, (unsigned long long)x, (unsigned long long)y, j, \
                    (unsigned long long)enabled[j], (unsigned long long)disabled[j], \
                    (unsigned long long)expected[j]); \
            return 1; \
        } \
    } \
} while (0)

int main(void) {
    const uint64_t edges[] = {0, 1, 2, 3, 255, 256, UINT32_MAX,
                              1ULL << 31, 1ULL << 63, UINT64_MAX, UINT64_MAX - 1};
    const uint32_t counts[] = {0, 1, 7, 8, 15, 16, 31, 32, 33,
                               63, 64, 65, 127, 128, 255, 256, 257, UINT32_MAX};
    const unsigned num_counts = sizeof(counts) / sizeof(counts[0]);
    const unsigned num_edges = sizeof(edges) / sizeof(edges[0]);
    for (unsigned i = 0; i < 200000; i++) {
        uint64_t xx = i < num_edges * num_counts ? edges[i / num_counts] : next();
        uint64_t yy = next();
        uint32_t n = i < num_edges * num_counts ? counts[i % num_counts] : (uint32_t)next();
        CHECK(uint64_t, 64);
        CHECK(uint32_t, 32);
        CHECK(uint16_t, 16);
        CHECK(uint8_t, 8);
        unsigned s = (unsigned)yy;
        uint64_t l = xx << (s & 63), r = yy >> (n & 63);
        uint64_t m = n < 64 ? xx & ((1ULL << n) - 1) : xx;
        uint64_t expected = l ^ r ^ (~xx & yy) ^ m ^ clz(l, 64) ^ ctz(r, 64);
        if (bit_ops(xx, yy, s, n) != expected) {
            fprintf(stderr, "bit_ops mismatch n=%u\n", n);
            return 1;
        }
    }
    puts("200000 inputs; 17,800,000 scalar results match reference");
    return 0;
}
