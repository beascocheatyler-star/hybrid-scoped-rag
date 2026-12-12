//! Standalone local RAG. Corpus and embeddings live in memory. No hosted
//! generation step: an answer is a contiguous, verifiable source quote.
use crate::{
    ranking::{Hit, Index, Query},
    text::{embed, spans, stem, synonyms, tokenize},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub id: String,
    pub name: String,
    pub text: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Values {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Filter {
    Values(Values),
    Operator(BTreeMap<String, Values>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    #[serde(alias = "message", alias = "query")]
    pub question: String,
    #[serde(default, alias = "source_ids")]
    pub doc_ids: Option<Vec<String>>,
    #[serde(default)]
    pub scope: BTreeMap<String, Filter>,
    #[serde(default = "default_limit")]
    pub top_k: usize,
}

fn default_limit() -> usize {
    6
}

fn normalized(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

struct Condition {
    key: String,
    values: HashSet<String>,
    negative: bool,
}
impl Condition {
    fn parse(key: &str, filter: &Filter) -> Result<Self, String> {
        let key = normalized(key);
        if key.is_empty() {
            return Err("Empty scope key".into());
        }
        let (negative, values) = match filter {
            Filter::Values(v) => (false, v),
            Filter::Operator(ops) => {
                if ops.len() != 1 {
                    return Err("Exactly one operator per field is required".into());
                }
                let (op, v) = ops.first_key_value().unwrap();
                match normalized(op).as_str() {
                    "in" | "any" | "eq" | "is" => (false, v),
                    "not_in" | "not" | "ne" => (true, v),
                    _ => return Err(format!("Unknown scope operator {op}")),
                }
            }
        };
        let raw = match values {
            Values::One(s) => std::slice::from_ref(s),
            Values::Many(v) => v.as_slice(),
        };
        let values: HashSet<_> = raw
            .iter()
            .map(|s| normalized(s))
            .filter(|s| !s.is_empty())
            .collect();
        if values.is_empty() {
            return Err(format!("No values for {key}"));
        }
        Ok(Self {
            key,
            values,
            negative,
        })
    }
    fn matches(&self, doc: &Document) -> bool {
        doc.metadata
            .get(&self.key)
            .is_some_and(|v| self.values.contains(v))
            != self.negative
    }
}

#[derive(Debug, Serialize)]
pub struct Passage<'a> {
    pub doc_id: &'a str,
    pub doc_name: &'a str,
    pub text: &'a str,
    pub start_char: usize,
    pub end_char: usize,
    #[serde(flatten)]
    pub hit: Hit,
}

#[derive(Debug, Serialize)]
pub struct Citation<'a> {
    pub doc_id: &'a str,
    pub doc_name: &'a str,
    pub quote: &'a str,
    pub start_char: usize,
    pub end_char: usize,
}

#[derive(Debug, Serialize)]
pub struct Answer<'a> {
    pub decision: &'static str,
    pub documents_in_scope: usize,
    pub relevance: f64,
    pub answer: String,
    pub citations: Vec<Citation<'a>>,
    pub hits: Vec<Passage<'a>>,
}

struct Chunk {
    doc: usize,
    start: usize,
    end: usize,
    byte_start: usize,
    byte_end: usize,
}

#[derive(Default)]
pub struct Corpus {
    docs: Vec<Document>,
    chunks: Vec<Chunk>,
    index: Index,
    forms: HashMap<String, Vec<String>>,
}

impl Corpus {
    pub fn new(mut docs: Vec<Document>) -> Result<Self, String> {
        let mut corpus = Self::default();
        let mut ids = HashSet::new();
        let mut df: HashMap<String, usize> = HashMap::new();
        for (d, doc) in docs.iter_mut().enumerate() {
            if doc.id.trim().is_empty() || doc.name.trim().is_empty() || !ids.insert(doc.id.clone())
            {
                return Err("Each document needs a unique nonempty id and a name".into());
            }
            for (key, value) in std::mem::take(&mut doc.metadata) {
                let k = normalized(&key);
                if k.is_empty() || doc.metadata.insert(k, normalized(&value)).is_some() {
                    return Err("Empty or duplicate metadata key".into());
                }
            }
            if doc.text.trim().is_empty() {
                return Err(format!("Empty document: {}", doc.name));
            }
            let offsets: Vec<_> = doc
                .text
                .char_indices()
                .map(|(i, _)| i)
                .chain([doc.text.len()])
                .collect();
            for (start, end) in spans(&doc.text) {
                let (byte_start, byte_end) = (offsets[start], offsets[end]);
                let slice = &doc.text[byte_start..byte_end];
                let tokens = tokenize(slice);
                let mut counts = HashMap::new();
                let length = tokens.len();
                for t in tokens {
                    *counts.entry(t).or_insert(0) += 1;
                }
                for t in counts.keys() {
                    *df.entry(t.clone()).or_default() += 1;
                }
                corpus.index.push(counts, length, embed(slice));
                corpus.chunks.push(Chunk {
                    doc: d,
                    start,
                    end,
                    byte_start,
                    byte_end,
                });
            }
        }
        for t in df.keys() {
            if t.is_ascii() && t.len() > 2 && !t.bytes().all(|b| b.is_ascii_digit()) {
                corpus.forms.entry(stem(t)).or_default().push(t.clone());
            }
        }
        for list in corpus.forms.values_mut() {
            list.sort_by(|a, b| df[b].cmp(&df[a]).then_with(|| a.cmp(b)));
        }
        corpus.docs = docs;
        Ok(corpus)
    }

    pub fn documents(&self) -> impl Iterator<Item = (&str, &str)> {
        self.docs.iter().map(|d| (d.id.as_str(), d.name.as_str()))
    }

    fn expand(&self, term: &str, rows: &[usize]) -> String {
        if !term.is_ascii()
            || term.len() <= 2
            || term.bytes().all(|b| b.is_ascii_digit())
            || self.index.contains_in(term, rows)
        {
            return term.to_owned();
        }
        let root = stem(term);
        for key in std::iter::once(root.as_str()).chain(synonyms(&root).iter().copied()) {
            if let Some(list) = self.forms.get(key) {
                if let Some(t) = list.iter().find(|t| self.index.contains_in(t, rows)) {
                    return t.to_owned();
                }
            }
        }
        term.to_owned()
    }

    pub fn ask(&self, request: &Request) -> Result<Answer<'_>, String> {
        let q = request.question.trim();
        if q.is_empty() || q.chars().count() > 4096 {
            return Err("Question must contain 1–4096 characters".into());
        }
        if !(1..=100).contains(&request.top_k) {
            return Err("top_k must be between 1 and 100".into());
        }
        let conditions = request
            .scope
            .iter()
            .map(|(k, v)| Condition::parse(k, v))
            .collect::<Result<Vec<_>, _>>()?;
        let ids = request
            .doc_ids
            .as_ref()
            .map(|ids| ids.iter().collect::<HashSet<_>>());
        let allowed: Vec<_> = self
            .docs
            .iter()
            .map(|d| {
                ids.as_ref().is_none_or(|s| s.contains(&d.id))
                    && conditions.iter().all(|c| c.matches(d))
            })
            .collect();
        let count = allowed.iter().filter(|&&x| x).count();
        let mut out = Answer {
            decision: "out_of_scope",
            documents_in_scope: count,
            relevance: 0.,
            answer: "I couldn't find enough evidence in the selected sources.".into(),
            citations: vec![],
            hits: vec![],
        };
        if self.docs.is_empty() {
            out.decision = "no_corpus";
            out.answer = "Load a document first.".into();
            return Ok(out);
        }
        if count == 0 {
            out.decision = "empty_scope";
            out.answer = "No sources match this selection.".into();
            return Ok(out);
        }
        let rows: Vec<_> = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(i, c)| allowed[c.doc].then_some(i))
            .collect();
        let mut terms = tokenize(q);
        let mut seen = HashSet::new();
        terms.retain(|t| seen.insert(t.clone()));
        if terms.is_empty() {
            return Ok(out);
        }
        let mut replacements = HashMap::new();
        let expanded: Vec<_> = terms
            .iter()
            .map(|s| {
                replacements
                    .entry(s)
                    .or_insert_with(|| self.expand(s, &rows))
                    .clone()
            })
            .collect();
        let hits = self.index.rank(Query {
            rows: &rows,
            original: &terms,
            expanded: &expanded,
            vector: &embed(q),
            meaning: &[],
            weights: [1., 1., 0.],
            k: 60,
            depth: (request.top_k * 4).max(20),
            limit: request.top_k,
        });
        let mut rescue = false;
        for hit in hits {
            let c = &self.chunks[hit.row];
            let d = &self.docs[c.doc];
            out.relevance = out.relevance.max((hit.normalized * hit.coverage).sqrt());
            rescue |= hit.dense_score >= 0.36 || hit.expanded_relevance >= 0.5;
            out.hits.push(Passage {
                doc_id: &d.id,
                doc_name: &d.name,
                text: &d.text[c.byte_start..c.byte_end],
                start_char: c.start,
                end_char: c.end,
                hit,
            });
        }
        if out.relevance < 0.42 && !rescue {
            return Ok(out);
        }
        let confident = out.relevance >= 0.5;
        let Some(citation) = extract(q, &expanded, &out.hits, confident) else {
            out.decision = "insufficient_evidence";
            return Ok(out);
        };
        out.decision = if confident { "in_scope" } else { "borderline" };
        out.answer = format!("{} [1]", citation.quote);
        out.citations.push(citation);
        Ok(out)
    }
}

// Keep paragraph context for exceptions and multi-sentence policies. A table
// row or a labelled field is an independent answer. Offsets always refer to
// the original source, never to its normalized or Markdown-stripped form.
fn candidates(s: &str) -> Vec<(usize, &str, &str)> {
    let mut pieces = vec![];
    let mut start = 0;
    let mut end = 0;
    let mut heading = "";
    for line in s.split_inclusive('\n') {
        end += line.len();
        let t = line.trim();
        let unit = t.is_empty()
            || t.starts_with(['#', '|', '-', '*'])
            || t.split_once(':').is_some_and(|(k, _)| k.len() < 30);
        if unit && start < end - line.len() {
            push_piece(&mut pieces, s, start, end - line.len(), heading);
            start = end - line.len();
        }
        if t.starts_with('#') {
            heading = t;
            start = end;
            continue;
        }
        if unit || end - start > 540 || end == s.len() {
            push_piece(&mut pieces, s, start, end, heading);
            start = end;
        }
    }
    pieces
}

fn push_piece<'a>(
    out: &mut Vec<(usize, &'a str, &'a str)>,
    s: &'a str,
    start: usize,
    end: usize,
    heading: &'a str,
) {
    let raw = &s[start..end];
    let quote = raw.trim();
    if quote.chars().count() >= 5 {
        out.push((start + raw.len() - raw.trim_start().len(), quote, heading));
    }
}

fn extract<'a>(
    question: &str,
    expanded: &[String],
    hits: &[Passage<'a>],
    confident: bool,
) -> Option<Citation<'a>> {
    let q = question.to_lowercase();
    let terms: HashSet<_> = expanded
        .iter()
        .filter(|t| {
            !matches!(
                t.as_str(),
                "many" | "long" | "much" | "often" | "happens" | "tell" | "please"
            )
        })
        .map(|t| stem(t))
        .collect();
    if terms.is_empty() {
        return None;
    }
    let quantitative = [
        "how many",
        "how much",
        "how long",
        "what percentage",
        "what percent",
        "how often",
    ]
    .iter()
    .any(|prefix| q.starts_with(prefix));
    let percent = ["percent", "weight", "worth"]
        .iter()
        .any(|word| q.contains(word));
    let money = ["price", "cost", "fee", "how much"]
        .iter()
        .any(|word| q.contains(word));
    let mut best = None;
    let mut high = 0.;
    for (rank, p) in hits.iter().enumerate() {
        for (byte, quote, heading) in candidates(p.text) {
            let raw = tokenize(quote);
            let words: HashSet<_> = raw.iter().map(|t| stem(t)).collect();
            let context: HashSet<_> = tokenize(heading).iter().map(|t| stem(t)).collect();
            let mut matched = 0;
            let mut score = 0.;
            for t in &terms {
                if words.contains(t) {
                    matched += 1;
                    score += 1.;
                } else if synonyms(t).iter().any(|other| words.contains(*other)) {
                    matched += 1;
                    score += 0.78;
                }
            }
            if matched == 0 {
                continue;
            }
            let header = terms.intersection(&context).count();
            let supported = terms
                .iter()
                .filter(|t| {
                    words.contains(*t)
                        || context.contains(*t)
                        || synonyms(t).iter().any(|other| words.contains(*other))
                })
                .count();
            let threshold = if confident { 0.5 } else { 0.66 };
            if (supported as f64 / terms.len() as f64) < threshold
                || (terms.len() > 1 && supported < 2)
            {
                continue;
            }
            let numeric = quote.chars().any(|c| c.is_ascii_digit())
                || [
                    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                    "twelve", "twenty", "thirty", "hundred", "half",
                ]
                .iter()
                .any(|w| words.contains(*w));
            if quantitative && !numeric {
                continue;
            }
            let value = quote.to_lowercase();
            let has_percent = quote.contains('%') || value.contains("percent");
            let has_price = quote.contains(['$', '€', '£', '¥'])
                || value.contains("free")
                || value.contains("dollars");
            if money && !quantitative && !has_price && !words.contains("cost") {
                continue;
            }
            if percent && !has_percent && !has_price && !words.contains("weight") {
                continue;
            }
            score = (score + 0.46 * header as f64) / terms.len() as f64;
            score += 0.08 / (rank + 1) as f64;
            if let Some((label, _)) = quote.split_once(':') {
                if !label.contains('.')
                    && label.len() < 65
                    && tokenize(label).iter().any(|s| terms.contains(&stem(s)))
                {
                    score += 0.33;
                }
            }
            if (q.starts_with("when") || q.starts_with("what time"))
                && (value.contains([':', '–'])
                    || ["day", "week", "month", "year", "within"]
                        .iter()
                        .any(|t| value.contains(t)))
            {
                score += 0.22;
            }
            if percent && has_percent {
                score += if quote.starts_with('|') { 0.55 } else { 0.18 };
            }
            if money && has_price {
                score += 0.58;
            }
            if numeric
                && (terms.contains("penalty")
                    || terms.contains("limit")
                    || terms.contains("deadlin"))
            {
                score += 0.15;
            }
            // Prefer the specifically requested section over a related
            // subsection, such as a product lifetime vs. processing a claim.
            if header > 0 {
                score += 0.22 * header as f64 / context.len() as f64;
            }
            if terms.contains("penalty") && (has_percent || has_price) {
                score += 0.24;
            }
            if q.starts_with("how long") && value.contains("-year") {
                score += 0.12;
            }
            if quantitative && value.contains("within") {
                score += 0.09;
            }
            if terms.len() > 1 {
                let direct = expanded.iter().filter(|t| raw.contains(t)).count();
                score += 0.13 * direct as f64 / terms.len() as f64;
            }
            if score > high {
                let start = p.start_char + p.text[..byte].chars().count();
                best = Some(Citation {
                    doc_id: p.doc_id,
                    doc_name: p.doc_name,
                    quote,
                    start_char: start,
                    end_char: start + quote.chars().count(),
                });
                high = score;
            }
        }
    }
    best
}
