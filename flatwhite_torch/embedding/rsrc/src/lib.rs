// 动态 embedding 的 Rust 哈希表（PyO3 扩展模块 dyn_emb_rs）。
//
// 对应 C++ 版 flatwhite_torch/embedding/csrc/ 的 DynamicHashMap，
// 接口完全一致（Python 侧可无缝替换），语义：
//   key(int64) -> {行号(按插入顺序 0,1,2,...), 频次}；
//   只查未命中返回 -1；add_freq 对不存在的 key 忽略。
//
// 设计选择（见 README：C++ vs Rust 对比）：
// - 用 std::collections::HashMap（底层即 hashbrown 的 SwissTable），
//   而不是手写开放寻址：无手写 unsafe，内存安全由编译器保证；
//   SwissTable 的缓存局部性通常优于 C++ 版的线性探测。
// - 单线程假设：与 C++ 版一致。PyO3 的 #[pyclass] 在运行时做可变借用
//   检查，多线程误用会直接 panic（fail-fast），不会产生数据竞争。
// - 批量接口走 numpy 数组（零拷贝），避免 Python 逐个调用开销。

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::hash_map::Entry as MapEntry;
use std::collections::HashMap;

/// 单条映射记录：分配的行号 + 累计出现频次。
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Entry {
    idx: i64,
    freq: i64,
}

/// 核心哈希表（纯 Rust，可脱离 Python 做单元测试）。
struct InnerMap {
    map: HashMap<i64, Entry>,
    next_idx: i64,
}

impl InnerMap {
    fn new(init_capacity: i64) -> Self {
        let cap = init_capacity.max(16) as usize;
        Self {
            map: HashMap::with_capacity(cap),
            next_idx: 0,
        }
    }

    /// 取行号；不存在则插入（行号按插入顺序分配）。返回 (行号, 是否新插入)。
    /// 用 entry API：每个 key 只哈希一次（新 key 不必先查后插）。
    fn get_or_insert(&mut self, key: i64) -> (i64, bool) {
        match self.map.entry(key) {
            MapEntry::Occupied(e) => (e.get().idx, false),
            MapEntry::Vacant(e) => {
                let i = self.next_idx;
                self.next_idx += 1;
                e.insert(Entry { idx: i, freq: 0 });
                (i, true)
            }
        }
    }

    /// 只查：不存在返回 -1，不插入。
    fn get(&self, key: i64) -> i64 {
        self.map.get(&key).map(|e| e.idx).unwrap_or(-1)
    }

    /// 查频次：不存在返回 -1。
    fn get_freq(&self, key: i64) -> i64 {
        self.map.get(&key).map(|e| e.freq).unwrap_or(-1)
    }

    /// 累加频次：key 不存在时忽略（调用方应先 get_or_insert）。
    fn add_freq(&mut self, key: i64, delta: i64) {
        if let Some(e) = self.map.get_mut(&key) {
            e.freq += delta;
        }
    }

    fn size(&self) -> i64 {
        self.map.len() as i64
    }

    fn clear(&mut self) {
        self.map.clear();
        self.next_idx = 0;
    }

    /// 导出全部条目（顺序不定，与插入顺序无关）。
    fn items(&self) -> Vec<(i64, i64, i64)> {
        self.map
            .iter()
            .map(|(&k, e)| (k, e.idx, e.freq))
            .collect()
    }
}

/// PyO3 暴露的类：与 C++ 版 DynamicHashMap 同名同接口。
#[pyclass]
struct DynamicHashMap {
    inner: InnerMap,
}

#[pymethods]
impl DynamicHashMap {
    #[new]
    #[pyo3(signature = (init_capacity = 1024))]
    fn new(init_capacity: i64) -> Self {
        Self {
            inner: InnerMap::new(init_capacity),
        }
    }

    /// 已插入 key 数量。
    fn size(&self) -> i64 {
        self.inner.size()
    }

    /// 批量取行号；不存在的 key 按调用顺序分配新行。
    /// 返回 (idx[int64], is_new[bool]) 两个 numpy 数组。
    fn get_or_insert_batch<'py>(
        &mut self,
        py: Python<'py>,
        keys: PyReadonlyArray1<'py, i64>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<bool>>) {
        let ks = keys.as_slice().expect("keys 须为连续 int64 数组");
        let mut idx = Vec::with_capacity(ks.len());
        let mut is_new = Vec::with_capacity(ks.len());
        for &k in ks {
            let (i, nw) = self.inner.get_or_insert(k);
            idx.push(i);
            is_new.push(nw);
        }
        (idx.into_pyarray(py), is_new.into_pyarray(py))
    }

    /// 批量只查：不存在返回 -1，不插入。
    fn lookup_batch<'py>(
        &self,
        py: Python<'py>,
        keys: PyReadonlyArray1<'py, i64>,
    ) -> Bound<'py, PyArray1<i64>> {
        let ks = keys.as_slice().expect("keys 须为连续 int64 数组");
        let idx: Vec<i64> = ks.iter().map(|&k| self.inner.get(k)).collect();
        idx.into_pyarray(py)
    }

    /// 批量累加频次：keys[i] 的频次 += counts[i]（key 不存在则忽略）。
    fn add_freq_batch(
        &mut self,
        keys: PyReadonlyArray1<i64>,
        counts: PyReadonlyArray1<i64>,
    ) -> PyResult<()> {
        let ks = keys.as_slice().expect("keys 须为连续 int64 数组");
        let cs = counts.as_slice().expect("counts 须为连续 int64 数组");
        if ks.len() != cs.len() {
            return Err(PyValueError::new_err(format!(
                "keys 与 counts 长度不一致: {} vs {}",
                ks.len(),
                cs.len()
            )));
        }
        for (&k, &c) in ks.iter().zip(cs.iter()) {
            self.inner.add_freq(k, c);
        }
        Ok(())
    }

    /// 查单个 key 频次：不存在返回 -1。
    fn get_freq(&self, key: i64) -> i64 {
        self.inner.get_freq(key)
    }

    /// 导出全部 (key, idx, freq)。
    fn items(&self) -> Vec<(i64, i64, i64)> {
        self.inner.items()
    }

    /// 清空。
    fn clear(&mut self) {
        self.inner.clear();
    }
}

/// Python 模块定义（maturin 按此名生成 dyn_emb_rs 扩展）。
#[pymodule]
fn dyn_emb_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DynamicHashMap>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_map() -> InnerMap {
        InnerMap::new(16)
    }

    #[test]
    fn insert_lookup_idx_dense() {
        // 混合模式 key：连续小 key、大 key（>20 亿）、负 key、0
        let mut m = new_map();
        let keys = vec![7i64, 3, 7, 2_000_000_001, -5, 0, 3, 2_000_000_001];
        let mut got = Vec::new();
        for &k in &keys {
            got.push(m.get_or_insert(k));
        }
        // 行号按首次出现顺序稠密分配
        assert_eq!(
            got,
            vec![
                (0, true),
                (1, true),
                (0, false),
                (2, true),
                (3, true),
                (4, true),
                (1, false),
                (2, false),
            ]
        );
        assert_eq!(m.size(), 5);
        // 只查：命中与未命中
        assert_eq!(m.get(7), 0);
        assert_eq!(m.get(2_000_000_001), 2);
        assert_eq!(m.get(999_999_999), -1);
    }

    #[test]
    fn i64_boundary_keys() {
        // int64 边界 key 必须正常工作
        let mut m = new_map();
        for &k in &[i64::MIN, i64::MAX, -1, 0, 1] {
            let (i, nw) = m.get_or_insert(k);
            assert!(nw);
            assert_eq!(m.get(k), i);
        }
        assert_eq!(m.size(), 5);
        // 行号互异且稠密
        let mut idxs: Vec<i64> = m.items().iter().map(|&(_, i, _)| i).collect();
        idxs.sort_unstable();
        assert_eq!(idxs, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn freq_accumulate_and_missing_ignored() {
        let mut m = new_map();
        m.get_or_insert(10);
        m.get_or_insert(20);
        m.add_freq(10, 3);
        m.add_freq(10, 2);
        m.add_freq(20, 1);
        // 不存在的 key：累加被忽略，查询返回 -1
        m.add_freq(999, 100);
        assert_eq!(m.get_freq(10), 5);
        assert_eq!(m.get_freq(20), 1);
        assert_eq!(m.get_freq(999), -1);
        assert_eq!(m.size(), 2);
    }

    #[test]
    fn high_volume_no_collision_loss() {
        // 10 万连续 key：无丢失、无重复行号
        let mut m = InnerMap::new(1024);
        for k in 0..100_000i64 {
            let (i, nw) = m.get_or_insert(k);
            assert!(nw);
            assert_eq!(i, k);
        }
        assert_eq!(m.size(), 100_000);
        // 再查一遍全部命中
        for k in 0..100_000i64 {
            assert_eq!(m.get(k), k);
        }
    }

    #[test]
    fn clear_resets() {
        let mut m = new_map();
        m.get_or_insert(1);
        m.get_or_insert(2);
        m.clear();
        assert_eq!(m.size(), 0);
        assert_eq!(m.get(1), -1);
        // 清空后行号从 0 重新分配
        assert_eq!(m.get_or_insert(5), (0, true));
    }

    #[test]
    fn items_export_roundtrip() {
        let mut m = new_map();
        m.get_or_insert(42);
        m.get_or_insert(7);
        m.add_freq(42, 9);
        let mut items = m.items();
        items.sort_unstable_by_key(|&(k, _, _)| k);
        assert_eq!(items, vec![(7, 1, 0), (42, 0, 9)]);
    }
}
