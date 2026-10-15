// DynamicHashMap 的 Python 绑定（经由 torch.utils.cpp_extension）。
// 批量接口一次处理整个 key tensor，避免 Python 逐个调用开销。

#include <torch/extension.h>

#include "hash_map.h"

namespace {

namespace py = pybind11;
using dynemb::DynamicHashMap;

torch::Tensor checked_cpu_int64(torch::Tensor t, const char* name) {
    TORCH_CHECK(t.device().is_cpu(), name, " 必须在 CPU 上");
    TORCH_CHECK(t.scalar_type() == torch::kInt64, name, " 必须是 int64");
    return t.contiguous();
}

// 批量 get_or_insert：返回 (idx[int64], is_new[bool])。
// 不存在的 key 按调用顺序分配新行号。
std::tuple<torch::Tensor, torch::Tensor> get_or_insert_batch(
    DynamicHashMap& self, torch::Tensor keys) {
    torch::Tensor k = checked_cpu_int64(keys, "keys");
    const int64_t n = k.numel();
    const int64_t* kp = k.data_ptr<int64_t>();
    torch::Tensor idx = torch::empty({n}, torch::dtype(torch::kInt64));
    torch::Tensor is_new = torch::empty({n}, torch::dtype(torch::kBool));
    int64_t* ip = idx.data_ptr<int64_t>();
    bool* np = is_new.data_ptr<bool>();
    for (int64_t i = 0; i < n; ++i) {
        bool nw = false;
        ip[i] = self.get_or_insert(kp[i], &nw);
        np[i] = nw;
    }
    return {idx, is_new};
}

// 批量只查：不存在返回 -1，不插入。
torch::Tensor lookup_batch(DynamicHashMap& self, torch::Tensor keys) {
    torch::Tensor k = checked_cpu_int64(keys, "keys");
    const int64_t n = k.numel();
    const int64_t* kp = k.data_ptr<int64_t>();
    torch::Tensor idx = torch::empty({n}, torch::dtype(torch::kInt64));
    int64_t* ip = idx.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) ip[i] = self.get(kp[i]);
    return idx;
}

// 批量累加频次：keys[i] 的频次 += counts[i]（key 不存在则忽略）。
void add_freq_batch(DynamicHashMap& self, torch::Tensor keys,
                    torch::Tensor counts) {
    torch::Tensor k = checked_cpu_int64(keys, "keys");
    torch::Tensor c = checked_cpu_int64(counts, "counts");
    TORCH_CHECK(k.numel() == c.numel(), "keys 与 counts 长度不一致");
    const int64_t n = k.numel();
    const int64_t* kp = k.data_ptr<int64_t>();
    const int64_t* cp = c.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) self.add_freq(kp[i], cp[i]);
}

// 导出全部条目：[(key, idx, freq), ...]（顺序不定）。
py::list items(DynamicHashMap& self) {
    std::vector<int64_t> keys;
    std::vector<int64_t> idxs;
    std::vector<int64_t> freqs;
    self.items(keys, idxs, freqs);
    py::list out;
    for (size_t i = 0; i < keys.size(); ++i) {
        out.append(py::make_tuple(py::int_(keys[i]), py::int_(idxs[i]),
                                  py::int_(freqs[i])));
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "动态哈希 embedding 的 C++ 哈希表（开放寻址，单线程）";
    py::class_<DynamicHashMap>(m, "DynamicHashMap")
        .def(py::init<int64_t>(), py::arg("init_capacity") = 1024)
        .def("size", &DynamicHashMap::size, "已插入 key 数量")
        .def("slot_capacity", &DynamicHashMap::slot_capacity, "哈希槽位数")
        .def("get_or_insert_batch", &get_or_insert_batch,
             "批量取行号，不存在则插入；返回 (idx, is_new)")
        .def("lookup_batch", &lookup_batch, "批量只查；不存在返回 -1")
        .def("add_freq_batch", &add_freq_batch, "批量累加频次")
        .def("get_freq", &DynamicHashMap::get_freq, "查单个 key 频次，不存在返回 -1")
        .def("items", &items, "导出全部 (key, idx, freq)")
        .def("clear", &DynamicHashMap::clear, "清空");
}
