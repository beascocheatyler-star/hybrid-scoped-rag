//! A snapshot is built once per index revision. Pass query data and row
//! numbers across the boundary rather than copying document vectors per query.
use crate::ranking::{Hit, Index, Query};
use pyo3::prelude::*;
use std::collections::HashMap;

type Row = (HashMap<String, usize>, usize, Vec<f64>);

#[pyclass(frozen)]
struct NativeIndex(Index);

#[pymethods]
impl NativeIndex {
    #[new]
    fn new(rows: Vec<Row>) -> Self {
        let mut index = Index::default();
        for (terms, length, vector) in rows {
            index.push(terms, length, vector);
        }
        Self(index)
    }

    #[allow(clippy::too_many_arguments)]
    fn rank(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        original: Vec<String>,
        expanded: Vec<String>,
        vector: Vec<f64>,
        meaning: Vec<(usize, f64)>,
        weights: [f64; 3],
        limits: (usize, usize, usize),
    ) -> Vec<Hit> {
        let (k, depth, limit) = limits;
        py.allow_threads(|| {
            self.0.rank(Query {
                rows: &rows,
                original: &original,
                expanded: &expanded,
                vector: &vector,
                meaning: &meaning,
                weights,
                k,
                depth,
                limit,
            })
        })
    }
}

#[pymodule]
fn hsr_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeIndex>()?;
    m.add_class::<Hit>()?;
    Ok(())
}
