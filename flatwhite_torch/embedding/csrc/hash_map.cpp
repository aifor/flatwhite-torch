// DynamicHashMap 实现：线性探测开放寻址表。

#include "hash_map.h"

namespace dynemb {

namespace {
// 负载因子上限，超过则翻倍 rehash。
constexpr double kMaxLoadFactor = 0.7;

int64_t RoundUpPow2(int64_t n) {
    int64_t p = 16;
    while (p < n) p <<= 1;
    return p;
}
}  // namespace

// splitmix64：对连续整数 key 有很好的雪崩效应，避免线性探测聚集。
uint64_t DynamicHashMap::hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

DynamicHashMap::DynamicHashMap(int64_t init_capacity) {
    int64_t cap = RoundUpPow2(init_capacity < 16 ? 16 : init_capacity);
    slots_.resize(static_cast<size_t>(cap));
    mask_ = static_cast<uint64_t>(cap - 1);
}

int64_t DynamicHashMap::find_slot(int64_t key) const {
    uint64_t h = hash64(static_cast<uint64_t>(key));
    for (int64_t i = 0;; ++i) {
        int64_t s = static_cast<int64_t>((h + static_cast<uint64_t>(i)) & mask_);
        const Slot& slot = slots_[static_cast<size_t>(s)];
        if (!slot.occupied) return -1;  // 遇到空位：key 不存在
        if (slot.key == key) return s;
        // 无删除操作，不需要墓碑；线性探测不会无限循环
        //（maybe_grow 保证至少有一个空位）。
    }
}

int64_t DynamicHashMap::find_slot_for_insert(int64_t key) {
    uint64_t h = hash64(static_cast<uint64_t>(key));
    for (int64_t i = 0;; ++i) {
        int64_t s = static_cast<int64_t>((h + static_cast<uint64_t>(i)) & mask_);
        const Slot& slot = slots_[static_cast<size_t>(s)];
        if (!slot.occupied || slot.key == key) return s;
    }
}

void DynamicHashMap::maybe_grow() {
    double load = static_cast<double>(size_ + 1) /
                  static_cast<double>(slots_.size());
    if (load > kMaxLoadFactor) {
        rehash(static_cast<int64_t>(slots_.size()) * 2);
    }
}

void DynamicHashMap::rehash(int64_t new_cap) {
    std::vector<Slot> old = std::move(slots_);
    slots_.clear();
    slots_.resize(static_cast<size_t>(new_cap));
    mask_ = static_cast<uint64_t>(new_cap - 1);
    size_ = 0;
    // 行号按原 idx 保留：重插不改变已分配的行号。
    for (const Slot& slot : old) {
        if (!slot.occupied) continue;
        int64_t s = find_slot_for_insert(slot.key);
        Slot& dst = slots_[static_cast<size_t>(s)];
        dst.occupied = true;
        dst.key = slot.key;
        dst.idx = slot.idx;
        dst.freq = slot.freq;
        ++size_;
    }
}

int64_t DynamicHashMap::get_or_insert(int64_t key, bool* is_new) {
    maybe_grow();
    int64_t s = find_slot_for_insert(key);
    Slot& slot = slots_[static_cast<size_t>(s)];
    if (slot.occupied) {
        if (is_new) *is_new = false;
        return slot.idx;
    }
    slot.occupied = true;
    slot.key = key;
    slot.idx = next_idx_++;
    slot.freq = 0;
    ++size_;
    if (is_new) *is_new = true;
    return slot.idx;
}

int64_t DynamicHashMap::get(int64_t key) const {
    int64_t s = find_slot(key);
    return s < 0 ? -1 : slots_[static_cast<size_t>(s)].idx;
}

int64_t DynamicHashMap::get_freq(int64_t key) const {
    int64_t s = find_slot(key);
    return s < 0 ? -1 : slots_[static_cast<size_t>(s)].freq;
}

void DynamicHashMap::add_freq(int64_t key, int64_t delta) {
    int64_t s = find_slot(key);
    if (s >= 0) slots_[static_cast<size_t>(s)].freq += delta;
}

void DynamicHashMap::clear() {
    for (Slot& slot : slots_) {
        slot.occupied = false;
        slot.freq = 0;
    }
    size_ = 0;
    next_idx_ = 0;
}

void DynamicHashMap::items(std::vector<int64_t>& keys,
                           std::vector<int64_t>& idxs,
                           std::vector<int64_t>& freqs) const {
    keys.clear();
    idxs.clear();
    freqs.clear();
    keys.reserve(static_cast<size_t>(size_));
    idxs.reserve(static_cast<size_t>(size_));
    freqs.reserve(static_cast<size_t>(size_));
    for (const Slot& slot : slots_) {
        if (!slot.occupied) continue;
        keys.push_back(slot.key);
        idxs.push_back(slot.idx);
        freqs.push_back(slot.freq);
    }
}

}  // namespace dynemb
