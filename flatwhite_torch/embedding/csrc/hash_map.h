#pragma once
// 自研开放寻址哈希表：int64 key -> {int64 行号, int64 频次}。
// 线性探测 + splitmix64 哈希，纯标准 C++17，无外部依赖。
// 单线程假设：调用方保证同一时刻只有一个线程访问。

#include <cstdint>
#include <vector>

namespace dynemb {

struct Slot {
    int64_t key = 0;
    int64_t idx = -1;
    int64_t freq = 0;
    bool occupied = false;
};

class DynamicHashMap {
public:
    explicit DynamicHashMap(int64_t init_capacity = 1024);
    ~DynamicHashMap() = default;
    DynamicHashMap(const DynamicHashMap&) = delete;
    DynamicHashMap& operator=(const DynamicHashMap&) = delete;

    int64_t size() const { return size_; }
    int64_t slot_capacity() const { return static_cast<int64_t>(slots_.size()); }

    // 取行号；不存在则插入（行号按插入顺序 0,1,2,... 分配），
    // is_new 非空时输出本次是否为新插入。
    int64_t get_or_insert(int64_t key, bool* is_new);

    // 只查：不存在返回 -1，不插入。
    int64_t get(int64_t key) const;

    // 查频次：不存在返回 -1。
    int64_t get_freq(int64_t key) const;

    // 累加频次：key 不存在时忽略（调用方应先 get_or_insert）。
    void add_freq(int64_t key, int64_t delta);

    void clear();

    // 导出全部条目（顺序不定，与插入顺序无关）。
    void items(std::vector<int64_t>& keys, std::vector<int64_t>& idxs,
               std::vector<int64_t>& freqs) const;

private:
    static uint64_t hash64(uint64_t x);  // splitmix64
    void maybe_grow();
    void rehash(int64_t new_cap);
    // 命中返回 slot 下标；未命中返回 -1。
    int64_t find_slot(int64_t key) const;
    // 命中返回已有 slot 下标；未命中返回首个空 slot 下标。
    int64_t find_slot_for_insert(int64_t key);

    std::vector<Slot> slots_;
    uint64_t mask_ = 0;  // slots_.size() - 1（容量恒为 2 的幂）
    int64_t size_ = 0;
    int64_t next_idx_ = 0;
};

}  // namespace dynemb
