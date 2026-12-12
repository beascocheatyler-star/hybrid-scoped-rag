//! Local text processing. The lexical and character channels intentionally
//! use different token streams, matching the notebook's hashing backend v2.
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

static STOP: LazyLock<HashSet<&str>> =
    LazyLock::new(|| include_str!("../lexicon/stopwords.txt").lines().collect());
static IRREGULAR: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    include_str!("../lexicon/irregular.txt")
        .lines()
        .filter_map(|s| s.split_once(' '))
        .collect()
});
static SYNONYMS: LazyLock<HashMap<&str, Vec<&str>>> = LazyLock::new(|| {
    include_str!("../lexicon/synonyms.txt")
        .lines()
        .filter_map(|s| {
            let mut words = s.split_whitespace();
            Some((words.next()?, words.collect()))
        })
        .collect()
});

pub fn synonyms(word: &str) -> &[&'static str] {
    SYNONYMS.get(word).map_or(&[], Vec::as_slice)
}

fn words(text: &str) -> Vec<String> {
    let normalized = text.nfkc().collect::<String>().to_lowercase();
    normalized
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '\'' | '_' | '-'))
        .map(|s| s.trim_start_matches(['\'', '_', '-']))
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn cjk(c: char) -> bool {
    matches!(c as u32,0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0xac00..=0xd7af)
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for word in words(text) {
        let chars: Vec<char> = word.chars().collect();
        for run in chars.chunk_by(|a, b| cjk(*a) == cjk(*b)) {
            if cjk(run[0]) {
                if run.len() == 1 {
                    tokens.push(run[0].to_string());
                } else {
                    tokens.extend(run.windows(2).map(|w| w.iter().collect::<String>()));
                }
            } else if run.len() > 1 && run.iter().any(|c| c.is_alphanumeric()) {
                let s: String = run.iter().collect();
                if !STOP.contains(s.as_str()) {
                    tokens.push(s);
                }
            }
        }
    }
    tokens
}

pub fn stem(word: &str) -> String {
    let word = word
        .strip_suffix("'s")
        .unwrap_or(word)
        .trim_matches(['\'', '-', '_']);
    if let Some(root) = IRREGULAR.get(word) {
        return root.to_string();
    }
    if !word.is_ascii() || word.len() <= 3 {
        return word.to_owned();
    }
    let mut t = word.to_owned();
    if t.ends_with("ies") && t.len() > 4 {
        t.truncate(t.len() - 3);
        t.push('y');
    } else if t.ends_with("es") && t.len() > 4 && b"sxz".contains(&t.as_bytes()[t.len() - 3]) {
        t.truncate(t.len() - 2);
    } else if t.ends_with('s') && !t.ends_with("ss") {
        t.pop();
    }
    if t.ends_with("ing") && t.len() > 5 {
        t.truncate(t.len() - 3);
    } else if t.ends_with("ed") && t.len() > 4 {
        t.truncate(t.len() - 2);
    }
    let bytes = t.as_bytes();
    let l = bytes.len();
    if l >= 2 && bytes[l - 1] == bytes[l - 2] && b"bdfglmnprt".contains(&bytes[l - 1]) {
        t.pop();
    }
    if t.ends_with('e') && t.len() > 3 {
        t.pop();
    }
    t
}

pub fn embed(text: &str) -> Vec<f64> {
    let mut v = vec![0_f64; 1024];
    let params = blake2b_simd::Params::new().hash_length(8).clone();
    let mut add = |word: &str, weight: f64| {
        let digest = params.hash(word.as_bytes());
        let value = u64::from_be_bytes(digest.as_bytes().try_into().expect("8 byte hash"));
        let index = (value % v.len() as u64) as usize;
        v[index] += if value >> 63 == 1 { weight } else { -weight };
    };
    for word in words(text) {
        add(&word, 2.);
        let padded = format!("^{word}$");
        let offsets: Vec<_> = padded
            .char_indices()
            .map(|(i, _)| i)
            .chain([padded.len()])
            .collect();
        for n in [3, 4] {
            for bounds in offsets.windows(n + 1) {
                add(&padded[bounds[0]..bounds[n]], 1.);
            }
        }
    }
    for x in &mut v {
        *x = x.abs().ln_1p().copysign(*x);
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0. {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

/// Character offsets, end exclusive, preserving the exact source slice.
pub fn spans(text: &str) -> Vec<(usize, usize)> {
    const SIZE: usize = 1200;
    const OVERLAP: usize = 200;
    let c: Vec<_> = text.chars().collect();
    let mut spans = vec![];
    let mut start = 0;
    while start < c.len() {
        while start < c.len() && c[start].is_whitespace() {
            start += 1;
        }
        if start == c.len() {
            break;
        }
        let mut end = (start + SIZE).min(c.len());
        if end < c.len() {
            let back = start + SIZE / 2..end;
            if let Some(i) = back
                .clone()
                .rev()
                .find(|&i| c[i] == '\n' && c[i - 1] == '\n')
                .or_else(|| back.rev().find(|&i| c[i].is_whitespace()))
            {
                end = i;
            }
        }
        let mut until = end;
        while until > start && c[until - 1].is_whitespace() {
            until -= 1;
        }
        if until > start && spans.last().is_none_or(|&(_, previous)| until > previous) {
            spans.push((start, until));
        }
        if end == c.len() {
            break;
        }
        start = end - OVERLAP;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multilingual() {
        assert_eq!(
            tokenize("The ｅｘａｍ 期末考试 猫 ¿Cuándo?"),
            ["exam", "期末", "末考", "考试", "猫", "cuándo"]
        );
        assert_eq!(stem("worn"), "wear");
        assert_eq!(stem("shipping"), stem("shipped"));
        assert!(synonyms(&stem("professor")).contains(&"instructor"));
    }
    #[test]
    fn embedding() {
        let a = embed("The café");
        assert_eq!(a, embed("the cafe\u{301}"));
        assert!((a.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 1e-10);
        assert!(embed("!!!").iter().all(|&x| x == 0.));
    }
    #[test]
    fn unicode_span_positions() {
        let s = "界".repeat(2350);
        assert_eq!(spans(&s), [(0, 1200), (1000, 2200), (2000, 2350)]);
        assert!(spans("\n   ").is_empty());
    }
}
