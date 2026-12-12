use hsr_native::engine::{Corpus, Request};
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn corpus() -> Corpus {
    Corpus::new(serde_json::from_value(json!([
        {"id":"a","name":"A","text":"📚 Résumé.\n\nThe final exam is on Monday in room 42.","metadata":{" Course ":"CS 1428","term":"spring"}},
        {"id":"b","name":"B","text":"The final exam is on Tuesday. Cats are welcome.","metadata":{"course":"EE 1100","term":"spring"}}
    ])).unwrap()).unwrap()
}
fn req(v: Value) -> Request {
    serde_json::from_value(v).unwrap()
}

#[test]
fn scoped_quote_is_an_exact_unicode_slice() {
    let c = corpus();
    let r=c.ask(&req(json!({"question":"When is the final exam?","scope":{"course":{"in":["cs   1428","none"]},"term":"Spring"}}))).unwrap();
    assert_eq!(r.documents_in_scope, 1);
    assert!(r.answer.contains("Monday"));
    assert_eq!(r.citations.len(), 1);
    let a = &r.citations[0];
    let s = "📚 Résumé.\n\nThe final exam is on Monday in room 42.";
    assert_eq!(
        s.chars()
            .skip(a.start_char)
            .take(a.end_char - a.start_char)
            .collect::<String>(),
        a.quote
    );
    assert!(r.hits.iter().all(|p| p.doc_id == "a"));
}

#[test]
fn selection_only_narrows() {
    let c = corpus();
    for ids in [json!([]), json!(["a"]), json!(["missing"])] {
        let r = c
            .ask(&req(
                json!({"query":"exam","doc_ids":ids,"scope":{"course":{"not_in":["cs 1428"]}}}),
            ))
            .unwrap();
        assert_eq!(r.decision, "empty_scope");
        assert!(r.hits.is_empty() && r.citations.is_empty());
    }
    let r = c
        .ask(&req(json!({"question":"exam","scope":{"unknown":"field"}})))
        .unwrap();
    assert_eq!(r.decision, "empty_scope");
}

#[test]
fn malformed_inputs_are_errors() {
    let c = corpus();
    for obj in [
        json!({"query":"   "}),
        json!({"query":"exam","top_k":0}),
        json!({"query":"exam","top_k":101}),
        json!({"query":"exam","scope":{"term":[]}}),
        json!({"query":"exam","scope":{"term":{"bad":"x"}}}),
    ] {
        assert!(c.ask(&req(obj)).is_err());
    }
    assert!(serde_json::from_value::<Request>(json!({"query":"exam","doc_id":["a"]})).is_err());
    assert!(Corpus::new(
        serde_json::from_value(
            json!([{"id":"a","name":"A","text":"x"},{"id":"a","name":"B","text":"y"}])
        )
        .unwrap()
    )
    .is_err());
}

#[test]
fn repeated_terms_do_not_raise_relevance() {
    let c = corpus();
    let once = c.ask(&req(json!({"query":"exam"}))).unwrap();
    let repeat = c.ask(&req(json!({"query":"exam exam exam exam"}))).unwrap();
    assert_eq!(once.relevance, repeat.relevance);
    assert!(repeat.relevance <= 1.);
}

#[test]
fn no_evidence_no_citation() {
    let c = corpus();
    for question in [
        "quantum chromodynamics",
        "and the of",
        "What is the favorite color of the instructor?",
    ] {
        let a = c.ask(&req(json!({"question":question}))).unwrap();
        assert!(a.citations.is_empty());
        assert_eq!(a.decision, "out_of_scope");
    }
    let blank = Corpus::new(vec![]).unwrap();
    assert_eq!(
        blank.ask(&req(json!({"query":"exam"}))).unwrap().decision,
        "no_corpus"
    );
}

#[test]
fn expansion_is_scoped() {
    let c = corpus();
    let a = c
        .ask(&req(json!({"question":"tests","doc_ids":["a"]})))
        .unwrap();
    assert_eq!(a.hits.len(), 1);
    assert_eq!(a.hits[0].hit.coverage, 0.);
    assert!(a.hits[0].hit.expanded_relevance > 0.);
    assert_eq!(a.decision, "borderline");
}

#[test]
fn cli_recovers_after_invalid_json_and_distinguishes_types_of_numbers() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_hsr"))
        .arg("--jsonl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let cases = [
        ("Who is the instructor?", "Dr. A. Reyes"),
        ("When is the final exam?", "May 11"),
        ("How much is the final exam worth?", "20%"),
        ("How many days do I have to return an item?", "45 days"),
        ("How much is overnight shipping?", "$29.95"),
        ("What is the late work penalty?", "10 percentage points"),
        ("How long is the warranty?", "2-year"),
    ];
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "bad json").unwrap();
    for (question, _) in cases {
        writeln!(input, "{}", json!({"question":question})).unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let bytes = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<Value> = bytes
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(lines.len(), cases.len() + 1);
    assert!(lines[0]["error"].is_string());
    for ((q, expected), obj) in cases.iter().zip(&lines[1..]) {
        assert!(
            obj["answer"].as_str().unwrap().contains(expected),
            "{q}: {}",
            obj["answer"]
        );
    }
}

#[test]
fn weighted_fusion_respects_scope_and_retains_anchor() {
    use hsr_native::ranking::{Index, Query};
    let mut index = Index::default();
    for (word, vector) in [
        ("exact", vec![0., 1.]),
        ("dense", vec![1., 0.]),
        ("excluded", vec![1., 0.]),
    ] {
        index.push([(word.into(), 1)], 1, vector);
    }
    let words = vec![String::from("exact")];
    let rank = |limit, weights| {
        index.rank(Query {
            rows: &[0, 1],
            original: &words,
            expanded: &words,
            vector: &[1., 0.],
            meaning: &[(2, 1.), (1, 0.75)],
            weights,
            k: 60,
            depth: 2,
            limit,
        })
    };
    let both = rank(2, [1., 1., 1.]);
    assert_eq!(both.len(), 2);
    assert_eq!(both[0].row, 1);
    assert_eq!(both[0].score, 2. / 61.);
    assert_eq!(both[0].semantic_rank, Some(1));
    assert_eq!(rank(1, [1., 1., 1.])[0].row, 0);
    assert_eq!(rank(1, [0., 1., 1.])[0].row, 1);
    assert!(rank(2, [0., 0., 0.]).is_empty());
}

#[test]
fn ties_use_insertion_order_before_cutoff() {
    use hsr_native::ranking::{Index, Query};
    let mut index = Index::default();
    for _ in 0..90 {
        index.push([("text".into(), 1)], 1, vec![1.]);
    }
    let words = vec!["other".to_string()];
    let hits = index.rank(Query {
        rows: &(0..90).collect::<Vec<_>>(),
        original: &words,
        expanded: &words,
        vector: &[1.],
        meaning: &[],
        weights: [1., 1., 0.],
        k: 60,
        depth: 3,
        limit: 3,
    });
    assert_eq!(hits.iter().map(|h| h.row).collect::<Vec<_>>(), [0, 1, 2]);
}
