//! Shared ranking engine for the offline Rust app and the Python notebook.
pub mod engine;
#[cfg(feature = "python")]
mod python;
pub mod ranking;
mod text;
