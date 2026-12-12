use hsr_native::engine::{Corpus, Document, Request};
use std::{
    env, fs,
    io::{self, BufRead},
    path::Path,
    process::ExitCode,
};

const HELP: &str = "Usage: hsr [--corpus documents.json | FILE.md FILE.txt ...] [MODE]
By default, use the bundled syllabus and returns policy. Files must be UTF-8.
  --ask QUESTION     Ask one question and print JSON
  --jsonl            One JSON request and response per line
  --serve [PORT]     Local web app and JSON API on 127.0.0.1 (default 8080)
  --help             Display this help
Without a mode, ask one plain-text question per line until EOF.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hsr: {e}");
            ExitCode::FAILURE
        }
    }
}

fn sample() -> Vec<Document> {
    [
        (
            "syllabus",
            "cs1428_syllabus.md",
            include_str!("../../examples/course_ta/cs1428_syllabus.md"),
            "course",
            "cs1428",
        ),
        (
            "support",
            "returns_and_shipping.md",
            include_str!("../../examples/customer_care/returns_and_shipping.md"),
            "dept",
            "support",
        ),
    ]
    .into_iter()
    .map(|(id, name, text, k, v)| Document {
        id: id.into(),
        name: name.into(),
        text: text.into(),
        metadata: [(k.into(), v.into())].into(),
    })
    .collect()
}

fn plain(question: &str) -> Request {
    Request {
        question: question.to_owned(),
        doc_ids: None,
        scope: Default::default(),
        top_k: 6,
    }
}

enum Mode {
    Ask(String),
    Json,
    Interactive,
    Serve(u16),
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1).peekable();
    let mut docs = None;
    let mut files = vec![];
    let mut mode = None;
    while let Some(arg) = args.next() {
        let option = match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--corpus" => {
                if docs.is_some() {
                    return Err("Only one --corpus may be supplied".into());
                }
                let path = args.next().ok_or("Missing corpus path")?;
                let bytes = fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
                docs = Some(
                    serde_json::from_slice::<Vec<Document>>(&bytes)
                        .map_err(|e| format!("{path}: {e}"))?,
                );
                continue;
            }
            "--ask" => Mode::Ask(args.next().ok_or("Missing question")?),
            "--jsonl" => Mode::Json,
            "--serve" => {
                let port = if args
                    .peek()
                    .is_some_and(|a| a.bytes().all(|b| b.is_ascii_digit()))
                {
                    args.next().unwrap().parse().map_err(|_| "Invalid port")?
                } else {
                    8080
                };
                Mode::Serve(port)
            }
            _ if arg.starts_with('-') => return Err(format!("Unknown option {arg}\n{HELP}")),
            _ => {
                files.push(arg);
                continue;
            }
        };
        if mode.replace(option).is_some() {
            return Err("Select only one mode".into());
        }
    }
    let docs = if let Some(docs) = docs {
        if !files.is_empty() {
            return Err("Use either --corpus or file paths".into());
        }
        docs
    } else if files.is_empty() {
        sample()
    } else {
        files
            .into_iter()
            .map(|path| {
                let text = fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let name = Path::new(&path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or("Missing filename")?
                    .to_string();
                Ok(Document {
                    id: name.clone(),
                    name,
                    text,
                    metadata: Default::default(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    };
    let corpus = Corpus::new(docs)?;
    let mode = mode.unwrap_or(Mode::Interactive);
    match mode {
        Mode::Serve(port) => serve(corpus, port),
        Mode::Ask(q) => {
            let answer = corpus.ask(&plain(&q))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&answer).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::Json | Mode::Interactive => {
            let json = matches!(mode, Mode::Json);
            if !json {
                eprintln!(
                    "{} sources ready. Ask a question, or use Ctrl-D to quit.",
                    corpus.documents().count()
                );
            }
            for line in io::stdin().lock().lines() {
                let line = line.map_err(|e| e.to_string())?;
                if json {
                    let result = serde_json::from_str::<Request>(&line)
                        .map_err(|e| e.to_string())
                        .and_then(|r| corpus.ask(&r))
                        .and_then(|a| serde_json::to_string(&a).map_err(|e| e.to_string()));
                    println!(
                        "{}",
                        result.unwrap_or_else(|e| serde_json::json!({"error":e}).to_string())
                    );
                } else if !line.trim().is_empty() {
                    match corpus.ask(&plain(&line)) {
                        Ok(a) => {
                            println!("{}", a.answer);
                            for c in a.citations {
                                println!(
                                    "[1] {} · characters {}–{}",
                                    c.doc_name, c.start_char, c.end_char
                                );
                            }
                        }
                        Err(e) => eprintln!("{e}"),
                    }
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(feature = "server"))]
fn serve(_: Corpus, _: u16) -> Result<(), String> {
    Err("Build with the server feature to use --serve".into())
}

#[cfg(feature = "server")]
fn serve(corpus: Corpus, port: u16) -> Result<(), String> {
    use axum::{
        extract::{DefaultBodyLimit, State},
        http::StatusCode,
        response::Html,
        routing::{get, post},
        Json, Router,
    };
    use serde_json::{json, Value};
    use std::sync::Arc;
    type Shared = Arc<Corpus>;
    async fn documents(State(corpus): State<Shared>) -> Json<Value> {
        Json(json!(corpus
            .documents()
            .map(|(id, name)| json!({"id":id,"name":name}))
            .collect::<Vec<_>>()))
    }
    async fn ask(
        State(corpus): State<Shared>,
        Json(req): Json<Request>,
    ) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
        let res = tokio::task::spawn_blocking(move || corpus.ask(&req).map(|a| Json(json!(a))))
            .await
            .map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error":"Unable to finish query"})),
                )
            })?;
        res.map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error":e}))))
    }
    tokio::runtime::Runtime::new()
        .map_err(|e| e.to_string())?
        .block_on(async move {
            let router = Router::new()
                .route("/", get(|| async { Html(include_str!("../index.html")) }))
                .route("/api/documents", get(documents))
                .route("/api/chat", post(ask))
                .layer(DefaultBodyLimit::max(64 * 1024))
                .with_state(Arc::new(corpus));
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
                .await
                .map_err(|e| e.to_string())?;
            eprintln!(
                "Listening at http://{}",
                listener.local_addr().map_err(|e| e.to_string())?
            );
            axum::serve(listener, router)
                .await
                .map_err(|e| e.to_string())
        })
}
