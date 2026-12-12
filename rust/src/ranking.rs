//! BM25 and cosine produce independent rankings. RRF decides ordering only.
//! Keep the original query's calibrated evidence for the gate, even when
//! the retrieval query has been expanded or a component is below rank depth.
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default)]
pub struct Index {
    lengths: Vec<usize>,
    total: usize,
    vectors: Vec<Vec<f64>>,
    postings: HashMap<String, Vec<(usize, usize)>>,
}

pub struct Query<'a> {
    pub rows: &'a [usize],
    pub original: &'a [String],
    pub expanded: &'a [String],
    pub vector: &'a [f64],
    pub meaning: &'a [(usize, f64)],
    pub weights: [f64; 3],
    pub k: usize,
    pub depth: usize,
    pub limit: usize,
}

#[derive(Default, Debug, Clone, Serialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
pub struct Hit {
    pub row: usize,
    pub score: f64,
    pub normalized: f64,
    pub coverage: f64,
    pub expanded_relevance: f64,
    pub dense_score: f64,
    pub semantic_score: f64,
    pub lexical_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
    #[serde(skip)]
    pub(crate) lexical_score: f64,
}

struct Evidence {
    scores: Vec<f64>,
    ceiling: f64,
    coverage: f64,
}

impl Evidence {
    fn normalized(&self, i: usize) -> f64 {
        if self.ceiling > 0.0 {
            self.scores[i] / self.ceiling
        } else {
            0.0
        }
    }
}

impl Index {
    pub fn push(
        &mut self,
        terms: impl IntoIterator<Item = (String, usize)>,
        length: usize,
        vector: Vec<f64>,
    ) {
        let row = self.lengths.len();
        self.lengths.push(length);
        self.total += length;
        self.vectors.push(vector);
        for (term, tf) in terms {
            if tf > 0 {
                self.postings.entry(term).or_default().push((row, tf));
            }
        }
    }

    pub fn contains_in(&self, term: &str, rows: &[usize]) -> bool {
        self.postings
            .get(term)
            .is_some_and(|p| p.iter().any(|(i, _)| rows.binary_search(i).is_ok()))
    }

    fn lexical(&self, terms: &[String], selected: &[bool]) -> Evidence {
        let mut scores = vec![0.; self.lengths.len()];
        let n = self.lengths.len() as f64;
        let avg = self.total as f64 / n;
        let mut unique = HashSet::new();
        let mut present = 0;
        let mut ceiling = 0.;
        for term in terms {
            if !unique.insert(term) {
                continue;
            }
            let Some(posting) = self.postings.get(term) else {
                continue;
            };
            // As in the notebook, IDF and mean length are corpus-wide. Only
            // selected rows can contribute evidence to coverage or a hit.
            let df = posting.len() as f64;
            let idf = (1. + (n - df + 0.5) / (df + 0.5)).ln();
            ceiling += idf;
            let mut found = false;
            for &(i, tf) in posting {
                if !selected[i] {
                    continue;
                }
                found = true;
                let tf = tf as f64;
                let ratio = if avg > 0. {
                    self.lengths[i] as f64 / avg
                } else {
                    1.
                };
                scores[i] += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * ratio));
            }
            present += usize::from(found);
        }
        Evidence {
            scores,
            ceiling: ceiling * 2.5,
            coverage: present as f64 / unique.len().max(1) as f64,
        }
    }

    pub fn rank(&self, q: Query<'_>) -> Vec<Hit> {
        let n = self.lengths.len();
        if n == 0 || q.limit == 0 || q.depth == 0 || q.original.is_empty() || q.rows.is_empty() {
            return vec![];
        }
        let mut selected = vec![false; n];
        for &row in q.rows {
            if row >= n {
                return vec![];
            }
            selected[row] = true;
        }
        let gate = self.lexical(q.original, &selected);
        let expansion = (q.original != q.expanded).then(|| self.lexical(q.expanded, &selected));
        let lexical = expansion.as_ref().unwrap_or(&gate);
        let mut scores: [Vec<(usize, f64)>; 3] = Default::default();
        let mut anchor = None;
        let mut maximum = 0.;
        for (i, &allowed) in selected.iter().enumerate() {
            if !allowed {
                continue;
            }
            if q.weights[0] > 0. {
                if gate.scores[i] > maximum {
                    maximum = gate.scores[i];
                    anchor = Some(i);
                }
                if lexical.scores[i] > 0. {
                    scores[0].push((i, lexical.scores[i]));
                }
            }
            if q.weights[1] > 0. && self.vectors[i].len() == q.vector.len() {
                let sim: f64 = self.vectors[i]
                    .iter()
                    .zip(q.vector)
                    .map(|(x, y)| x * y)
                    .sum();
                if sim.is_finite() && sim > 0. {
                    scores[1].push((i, sim));
                }
            }
        }
        if q.weights[2] > 0. {
            for &(row, score) in q.meaning {
                if row < n && selected[row] && score.is_finite() && score > 0. {
                    scores[2].push((row, score));
                }
            }
        }
        let mut locations = HashMap::new();
        let mut hits: Vec<Hit> = Vec::new();
        for (channel, list) in scores.iter_mut().enumerate() {
            // Break ties before cutting to depth, using original insertion order.
            let cmp = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if list.len() > q.depth {
                list.select_nth_unstable_by(q.depth, cmp);
                list.truncate(q.depth);
            }
            list.sort_unstable_by(cmp);
            for (offset, &(row, score)) in list.iter().enumerate() {
                let at = *locations.entry(row).or_insert_with(|| {
                    hits.push(Hit {
                        row,
                        normalized: gate.normalized(row),
                        coverage: gate.coverage,
                        expanded_relevance: expansion
                            .as_ref()
                            .map_or(0., |e| (e.normalized(row) * e.coverage).sqrt()),
                        ..Hit::default()
                    });
                    hits.len() - 1
                });
                let rank = offset + 1;
                let hit = &mut hits[at];
                hit.score += q.weights[channel] / (q.k.max(1) as f64 + rank as f64);
                match channel {
                    0 => {
                        hit.lexical_score = score;
                        hit.lexical_rank = Some(rank);
                    }
                    1 => {
                        hit.dense_score = score;
                        hit.dense_rank = Some(rank);
                    }
                    _ => {
                        hit.semantic_score = score;
                        hit.semantic_rank = Some(rank);
                    }
                }
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(b.lexical_score.total_cmp(&a.lexical_score))
                .then(b.dense_score.total_cmp(&a.dense_score))
        });
        // An expansion may move the original BM25 anchor below every cutoff.
        // Recover its actual expanded lexical rank without sorting all rows.
        if let (Some(row), Some(expanded)) = (anchor, expansion.as_ref()) {
            if !locations.contains_key(&row) {
                let score = expanded.scores[row];
                let rank = 1 + expanded
                    .scores
                    .iter()
                    .enumerate()
                    .filter(|&(i, s)| *s > score || (*s == score && i < row))
                    .count();
                hits.push(Hit {
                    row,
                    normalized: gate.normalized(row),
                    coverage: gate.coverage,
                    expanded_relevance: (expanded.normalized(row) * expanded.coverage).sqrt(),
                    lexical_rank: Some(rank),
                    lexical_score: score,
                    score: q.weights[0] / (q.k.max(1) as f64 + rank as f64),
                    ..Hit::default()
                });
            }
        }
        if let Some(pos) = hits.iter().position(|h| Some(h.row) == anchor) {
            if pos >= q.limit {
                hits.swap(q.limit - 1, pos);
            }
        }
        hits.truncate(q.limit);
        hits
    }
}
