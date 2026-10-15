#include "hash_map.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace dynemb;
int main() {
    DynamicHashMap m(16);
    // 1. 基本插入/查询
    bool nw = false;
    assert(m.get_or_insert(5, &nw) == 0 && nw);
    assert(m.get_or_insert(5, &nw) == 0 && !nw);
    assert(m.get(5) == 0 && m.get(999) == -1);
    assert(m.get_freq(5) == 0 && m.get_freq(999) == -1);
    // 2. 大量插入触发多次 rehash（200k keys，含大 key 与负 key）
    std::mt19937_64 rng(42);
    const int N = 200000;
    for (int i = 0; i < N; ++i) {
        int64_t k = (int64_t)(rng() % 500000) - 100000;  // 高冲突
        bool is_new = false;
        int64_t idx = m.get_or_insert(k, &is_new);
        assert(idx >= 0 && idx < m.size());
        m.add_freq(k, 1);
    }
    // 3. 验证：行号稠密 0..size-1 且互异
    std::vector<int64_t> keys, idxs, freqs;
    m.items(keys, idxs, freqs);
    assert((int64_t)keys.size() == m.size());
    std::vector<char> seen(m.size(), 0);
    int64_t fsum = 0;
    for (size_t i = 0; i < idxs.size(); ++i) {
        assert(idxs[i] >= 0 && idxs[i] < m.size() && !seen[idxs[i]]);
        seen[idxs[i]] = 1; fsum += freqs[i];
    }
    assert(fsum == N);  // 频次总和 == 插入次数
    // 4. 2^63-1 边界 key
    bool b2 = false;
    int64_t big_idx = m.get_or_insert(INT64_MAX, &b2);
    assert(b2 && m.get(INT64_MAX) == big_idx);
    // 5. clear
    m.clear();
    assert(m.size() == 0 && m.get(5) == -1);
    bool b3 = false;
    assert(m.get_or_insert(5, &b3) == 0 && b3);  // 行号从 0 重新分配
    printf("ALL CPP TESTS PASSED (size paths ok)\n");
    return 0;
}
