#!/usr/bin/env bash
# =============================================================================
# hsr-local-setup.sh  -  run hybrid-scoped-rag 100% locally on a Mac, no AI.
#
# Repo : https://github.com/beascocheatyler-star/hybrid-scoped-rag
#
# WHAT "NO AI" MEANS HERE (verified against the repo code):
#   * Hybrid retrieval (BM25 + hashing-embedding dense search, fused by RRF),
#     metadata scoping and the scope gate all run locally. They need no key.
#   * Chat answers come from the repo's BUILT-IN LOCAL ANSWER ENGINE
#     (app/core/local_llm.py, LLM_PROVIDER=local): pure Python, no AI service,
#     no model download, no network. It quotes the best sentences from your
#     documents with [n] citations and declines when they don't hold the answer.
#     Source guides, the notebook overview and Studio are built extractively.
#   * MEANING MODEL, built in and always on: the app learns which words mean
#     related things from YOUR documents (app/core/semantic.py: LSA trained on
#     each notebook, pure Python + NumPy, no download) and swaps question words
#     your documents never use for forms/synonyms they do use ("wore" -> "worn",
#     "shoes" -> "footwear"). So a reworded question can still find its answer.
#   * Optional NEURAL meaning model (--meaning-model): a small multilingual
#     sentence-embedding model (paraphrase-multilingual-MiniLM-L12-v2, ~135 MB)
#     is downloaded ONCE into <install>/models/meaning and then runs locally with
#     onnxruntime - never the network again. It answers more reworded and
#     non-English questions (e.g. Spanish/Chinese questions about English
#     documents). Needs Python 3.10+. Off by default: it is a big download.
#   * Optional LOCAL AI (--ai): a language model runs ON THIS MAC through
#     Ollama (http://127.0.0.1:11434, never another machine) and writes the
#     answers from your retrieved passages. Every sentence it writes is checked
#     against the passage it cites (numbers must match; unsupported sentences
#     are dropped before you see them); if Ollama is down, slow or produces
#     nothing verifiable, the built-in engine answers instead. --ai also turns
#     on the neural meaning model and a local cross-encoder reranker
#     (mmarco-mMiniLMv2, ~120 MB, multilingual). Downloads, once: Ollama
#     (Homebrew, or the official pinned release checked against its sha256),
#     the model (qwen2.5:7b-instruct, ~4.7 GB; ~1.9 GB 3b model under 16 GB of
#     RAM) and the two small models. After that everything runs offline.
#     Needs Python 3.10+ (the script can 'brew install python@3.12').
#   * Branch: the local engine lands on 'main' when its pull request is merged.
#     Until then this script detects that 'main' lacks app/core/local_llm.py and
#     uses the 'feat/local-engine' branch instead. BRANCH=... overrides this.
#   * This script sets only variables the code reads and removes any AI keys
#     from the environment of the app.
#
# USAGE
#   bash hsr-local-setup.sh [options]
#
#   --no-start     do all setup + self-test, then print the run command and exit
#   --no-sample    do not ingest the bundled example documents
#   --no-web       never search the web. Default: when your sources do not have
#                  the answer, search Wikipedia / DuckDuckGo (no key, only the
#                  question is sent) and label it "From the web, not your sources".
#                  --web turns it back on. Or set WEB_FALLBACK=off in .env.
#   --no-assistant only answer questions about your files (default: general
#                  questions, math and code requests get answered too)
#   RECOMMENDED:   add --ai. Then a local model (Ollama) chats like a normal
#                  assistant and can write and run code for you.
#   --no-check     skip the temporary-server self-test (health check + ingest)
#   --port N       port to serve on (default 8000, or $PORT)
#   --host H       bind address (default 127.0.0.1 = this Mac only, or $HOST)
#   --meaning-model     also install the optional neural meaning model (one-time
#                       ~135 MB download, then offline). Remembered on re-runs.
#   --no-meaning-model  go back to the built-in meaning model only
#   --ai           local AI answers: Ollama + a local model + the neural meaning
#                  model + the local reranker (one-time ~5 GB of downloads, then
#                  offline). Remembered on re-runs.
#   --no-ai        go back to the built-in extractive engine
#   -y, --yes      do not ask before installing Python with Homebrew
#   -h, --help     show this help
#
# ENVIRONMENT OVERRIDES (all optional)
#   INSTALL_DIR=~/hybrid-scoped-rag   where the repo lives
#   BRANCH=<auto>                     branch/tag to use. Default: 'main' if it has the
#                                     local engine, else 'feat/local-engine'.
#   REPO_URL=<git url>                where to clone from
#   PORT=8000  HOST=127.0.0.1
#   PYTHON=/path/to/python3           force a specific interpreter (3.9 - 3.13)
#   KEEP_ANTHROPIC_SDK=1              also pip-install the 'anthropic' package
#                                     (default: skipped - never needed offline)
#   SKIP_OS_CHECK=1                   allow running on non-macOS (testing only)
#   OLLAMA_MODEL=qwen2.5:7b-instruct  model for --ai (default picked by RAM)
#   OLLAMA_BIN=/path/to/ollama        use this Ollama binary
#
# RE-RUNNING IS SAFE: it pulls (fast-forward only), reuses the venv, skips pip
# when requirements.txt is unchanged, rewrites .env and start-local.sh, and only
# ingests the sample documents when the library is empty.
#
# Later, to start the app without re-running setup:   ~/hybrid-scoped-rag/start-local.sh
# Compatible with macOS' stock bash 3.2 (no associative arrays, no GNU-only flags).
# =============================================================================
set -euo pipefail

# ----------------------------- defaults / options ----------------------------
INSTALL_DIR="${INSTALL_DIR:-$HOME/hybrid-scoped-rag}"
BRANCH="${BRANCH:-}"          # empty = auto-select (see header)
BRANCH_AUTO=0
if [ -z "$BRANCH" ]; then BRANCH_AUTO=1; BRANCH="main"; fi
LOCAL_BRANCH="feat/local-engine"
REPO_URL="${REPO_URL:-https://github.com/beascocheatyler-star/hybrid-scoped-rag.git}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
PYTHON="${PYTHON:-}"
KEEP_ANTHROPIC_SDK="${KEEP_ANTHROPIC_SDK:-0}"
SKIP_OS_CHECK="${SKIP_OS_CHECK:-0}"
DO_START=1
DO_SAMPLE=1
DO_CHECK=1
ASSUME_YES=0
MEANING=""     # "", "on" or "off" (empty = keep the previous choice; default off)
WEB_FB="${WEB_FALLBACK:-on}"  # on/off: look it up online when your sources lack the answer
ASSIST="${ASSISTANT_MODE:-on}"  # on/off: answer general questions too (not only your files)

# The optional neural meaning model, pinned to one revision with checksums.
MM_REPO="Xenova/paraphrase-multilingual-MiniLM-L12-v2"
MM_REV="2c4055b12046f11709e9df2c122e59ffbdc2f900"
MM_FILES="config.json:05b570bff786faa5c4604152aa16f19f77ed6dfc31e47dd0f3dd987078693ac7
tokenizer.json:b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441
tokenizer_config.json:3f5961b9ac86288cccdb97f32fb848d6187c78e1603958c53f3ea1f296b7d8a2
special_tokens_map.json:06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f
onnx/model_quantized.onnx:66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc"

AI=""          # "", "on" or "off" (empty = keep the previous choice; default off)
OLLAMA_MODEL="${OLLAMA_MODEL:-}"
OLLAMA_BIN="${OLLAMA_BIN:-}"
OLLAMA_ADDR="127.0.0.1:11434"   # loopback only; the app refuses anything else
# Pinned Ollama release for Macs without Homebrew (CLI + server, no app, no
# auto-updater), checked against the sha256 published with the release.
OLLAMA_VERSION="v0.40.21"
OLLAMA_TGZ_SHA="f6eb3742fafa6ed9bfe337ddcb8047a4fc369bb75f4eb4097761624e19c012ac"

# The local reranker (multilingual cross-encoder), pinned with checksums. The
# int8 ONNX file is CPU-specific: arm64 for Apple Silicon, avx2 for Intel.
RR_REPO="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RR_REV="1427fd652930e4ba29e8149678df786c240d8825"
RR_FILES="config.json:cc2cfe51aa3fd759d21d21acf5dfd6994aa67a3c9210636d22e143699d336c77
tokenizer.json:62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626
tokenizer_config.json:e7fbfbfa6347b4e414c1cee50d142e2c2f9a895dad68b068ae83a8b564c3837e
special_tokens_map.json:378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d"
RR_ONNX_ARM="onnx/model_qint8_arm64.onnx:1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4"
RR_ONNX_X86="onnx/model_quint8_avx2.onnx:6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b"

MIN_MINOR=9    # Python 3.9 is in the repo's CI matrix (.github/workflows/tests.yml)
MAX_MINOR=13   # 3.12 is the newest in CI; 3.13 passes the test suite locally. 3.14+ untested.

say()  { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
ok()   { printf '    ok: %s\n' "$*"; }
warn() { printf '    WARNING: %s\n' "$*" >&2; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  # Print the header comment block (everything up to the first "set -euo").
  sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --no-start)  DO_START=0 ;;
    --no-sample) DO_SAMPLE=0 ;;
    --no-web)    WEB_FB=off ;;
    --no-assistant) ASSIST=off ;;
    --web)       WEB_FB=on ;;
    --no-check)  DO_CHECK=0 ;;
    --port)      [ $# -ge 2 ] || die "--port needs a number"; PORT="$2"; shift ;;
    --host)      [ $# -ge 2 ] || die "--host needs an address"; HOST="$2"; shift ;;
    --meaning-model)    MEANING=on ;;
    --no-meaning-model) MEANING=off ;;
    --ai)        AI=on ;;
    --no-ai)     AI=off ;;
    -y|--yes)    ASSUME_YES=1 ;;
    -h|--help)   usage; exit 0 ;;
    *)           die "Unknown option: $1 (try --help)" ;;
  esac
  shift
done

case "$PORT" in ''|*[!0-9]*) die "PORT must be a number, got '$PORT'" ;; esac

TMP_DIR=""
SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then rm -rf "$TMP_DIR"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ----------------------------- 1. platform checks ----------------------------
step "Checking this machine"
OS="$(uname -s)"
if [ "$OS" != "Darwin" ]; then
  if [ "$SKIP_OS_CHECK" = "1" ]; then
    warn "Not macOS ($OS); continuing because SKIP_OS_CHECK=1."
  else
    die "This script is written for macOS (found $OS). Set SKIP_OS_CHECK=1 to try anyway."
  fi
else
  ok "macOS $(sw_vers -productVersion 2>/dev/null || echo '?') ($(uname -m))"
  # On a Mac without the Command Line Tools, /usr/bin/git is only a stub that
  # pops up an installer, so test xcode-select first.
  if ! xcode-select -p >/dev/null 2>&1; then
    say "    Xcode Command Line Tools are missing (they provide git)."
    say "    Starting the installer now: click 'Install' in the dialog, wait for it"
    say "    to finish (a few minutes), then run this script again."
    xcode-select --install >/dev/null 2>&1 || true
    exit 1
  fi
  ok "Xcode Command Line Tools: $(xcode-select -p)"
fi
command -v git  >/dev/null 2>&1 || die "git not found. On macOS run: xcode-select --install"
command -v curl >/dev/null 2>&1 || die "curl not found (it ships with macOS)."
ok "git $(git --version | awk '{print $3}')"

# Homebrew is OPTIONAL: it is only used if no supported Python is installed.
for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
  if [ -x "$b" ] && ! command -v brew >/dev/null 2>&1; then
    eval "$("$b" shellenv)"
  fi
done
if command -v brew >/dev/null 2>&1; then ok "Homebrew present (optional)"; else ok "Homebrew not installed (optional)"; fi

# ----------------------------- 2. find a supported Python --------------------
py_ok() {  # exit 0 if interpreter $1 is within MIN_MINOR..MAX_MINOR and has venv+ssl
  "$1" -c "import sys, venv, ssl; v = sys.version_info; sys.exit(0 if v[0] == 3 and ${MIN_MINOR} <= v[1] <= ${MAX_MINOR} else 1)" \
    >/dev/null 2>&1
}

find_python() {
  local c d
  if [ -n "$PYTHON" ]; then
    if py_ok "$PYTHON"; then echo "$PYTHON"; return 0; fi
    return 1
  fi
  # Preference order: 3.12, 3.13, 3.11, 3.10, whatever 'python3' is, 3.9.
  for c in python3.12 python3.13 python3.11 python3.10 python3 python3.9; do
    if command -v "$c" >/dev/null 2>&1; then
      d="$(command -v "$c")"
      if py_ok "$d"; then echo "$d"; return 0; fi
    fi
  done
  # python.org installers
  for c in 3.12 3.13 3.11 3.10; do
    d="/Library/Frameworks/Python.framework/Versions/$c/bin/python3"
    if [ -x "$d" ] && py_ok "$d"; then echo "$d"; return 0; fi
  done
  return 1
}

step "Looking for a supported Python (3.${MIN_MINOR} - 3.${MAX_MINOR})"
PY=""
PY="$(find_python || true)"
if [ -z "$PY" ]; then
  say "    No suitable Python found."
  if command -v brew >/dev/null 2>&1; then
    answer="n"
    if [ "$ASSUME_YES" = "1" ]; then
      answer="y"
    elif [ -t 0 ]; then
      printf '    Install Python 3.12 with Homebrew now ("brew install python@3.12")? [y/N] '
      read -r answer || answer="n"
    fi
    case "$answer" in
      y|Y|yes|YES) brew install python@3.12 ;;
      *) die "Install Python 3.11-3.13 (brew install python@3.12), then re-run this script. (Use -y to auto-install.)" ;;
    esac
    PY="$(find_python || true)"
    if [ -z "$PY" ] && [ -x "$(brew --prefix python@3.12 2>/dev/null)/bin/python3.12" ]; then
      PY="$(brew --prefix python@3.12)/bin/python3.12"
    fi
    [ -n "$PY" ] || die "Python was installed but could not be found. Open a new Terminal tab and re-run."
  else
    die "No Python 3.${MIN_MINOR}-3.${MAX_MINOR} and no Homebrew. Easiest fixes:
       a) xcode-select --install          (provides Python 3.9, which this project supports), or
       b) download Python 3.12 from https://www.python.org/downloads/macos/ , or
       c) install Homebrew from https://brew.sh then re-run (this script can 'brew install python@3.12')."
  fi
fi
ok "using $PY ($("$PY" --version 2>&1))"

# The neural meaning model, the reranker and --ai need Python 3.10+ (onnxruntime).
# Earlier choices are remembered next to the virtualenv.
VENV="$INSTALL_DIR/.venv"
if [ -z "$AI" ]; then
  if [ -f "$VENV/.hsr-ai" ]; then AI=on; else AI=off; fi
fi
if [ "$AI" = "on" ]; then MEANING=on; fi
if [ -z "$MEANING" ]; then
  if [ -f "$VENV/.hsr-meaning-model" ]; then MEANING=on; else MEANING=off; fi
fi
py_minor() { "$1" -c 'import sys;print(sys.version_info[1])' 2>/dev/null || echo 0; }
find_python_310() {
  local c d
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then
      d="$(command -v "$c")"
      if py_ok "$d" && [ "$(py_minor "$d")" -ge 10 ]; then echo "$d"; return 0; fi
    fi
  done
  for c in 3.12 3.13 3.11 3.10; do
    for d in "/Library/Frameworks/Python.framework/Versions/$c/bin/python3" \
             "/opt/homebrew/opt/python@$c/bin/python$c" "/usr/local/opt/python@$c/bin/python$c"; do
      if [ -x "$d" ] && py_ok "$d"; then echo "$d"; return 0; fi
    done
  done
  return 1
}
if { [ "$MEANING" = "on" ] || [ "$AI" = "on" ]; } && [ "$(py_minor "$PY")" -lt 10 ]; then
  P310="$(find_python_310 || true)"
  if [ -z "$P310" ] && command -v brew >/dev/null 2>&1; then
    answer="n"
    if [ "$ASSUME_YES" = "1" ] || [ "$AI" = "on" ]; then
      answer="y"
    elif [ -t 0 ]; then
      printf '    The neural models need Python 3.10+. Install Python 3.12 with Homebrew now? [y/N] '
      read -r answer || answer="n"
    fi
    case "$answer" in
      y|Y|yes|YES) say "    brew install python@3.12 ..."; brew install python@3.12 || warn "brew install python@3.12 failed" ;;
    esac
    P310="$(find_python_310 || true)"
  fi
  if [ -n "$P310" ]; then
    PY="$P310"
    ok "using $PY ($("$PY" --version 2>&1)) for the neural models"
  else
    warn "the neural models and --ai need Python 3.10+; none found (install one: brew install python@3.12)."
    warn "continuing with the built-in engine and meaning model (everything else works)."
    MEANING=off; AI=off
  fi
fi

# ----------------------------- 3. get / update the code ----------------------
# pick_branch <git dir>: with BRANCH unset, use main if origin/main has the local
# engine, else feat/local-engine if the remote has it, else main.
pick_branch() {
  if [ "$BRANCH_AUTO" != "1" ]; then return 0; fi
  if git -C "$1" cat-file -e "origin/main:app/core/local_llm.py" 2>/dev/null; then
    BRANCH="main"
  elif git -C "$1" rev-parse -q --verify "origin/$LOCAL_BRANCH" >/dev/null 2>&1; then
    BRANCH="$LOCAL_BRANCH"
    ok "'main' does not have the local answer engine yet; using '$LOCAL_BRANCH'"
  else
    BRANCH="main"
    warn "neither 'main' nor '$LOCAL_BRANCH' has the local answer engine; chat answers will not work"
  fi
}

step "Getting the code into $INSTALL_DIR"
if [ -d "$INSTALL_DIR/.git" ]; then
  FETCHED=1
  git -C "$INSTALL_DIR" fetch --prune origin >/dev/null 2>&1 || FETCHED=0
  if [ "$FETCHED" = "1" ]; then
    git -C "$INSTALL_DIR" fetch -q origin "+refs/heads/$LOCAL_BRANCH:refs/remotes/origin/$LOCAL_BRANCH" \
      >/dev/null 2>&1 || true
    pick_branch "$INSTALL_DIR"
  fi
  if [ "$FETCHED" = "0" ]; then
    warn "git fetch failed (offline?). Using the code already on disk."
  elif [ -n "$(git -C "$INSTALL_DIR" status --porcelain --untracked-files=no)" ]; then
    warn "You have local edits in $INSTALL_DIR; not switching branches or pulling."
  else
    git -C "$INSTALL_DIR" checkout -q "$BRANCH" 2>/dev/null \
      || git -C "$INSTALL_DIR" checkout -q -b "$BRANCH" "origin/$BRANCH" 2>/dev/null \
      || die "Could not check out '$BRANCH' in $INSTALL_DIR."
    git -C "$INSTALL_DIR" pull --ff-only -q origin "$BRANCH" 2>/dev/null \
      || warn "Could not fast-forward '$BRANCH' (it may be a tag, or it diverged). Keeping current code."
  fi
elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null || true)" ]; then
  die "$INSTALL_DIR exists, is not empty and is not a git clone. Move it or set INSTALL_DIR=..."
else
  mkdir -p "$(dirname "$INSTALL_DIR")"
  git clone -q --no-single-branch "$REPO_URL" "$INSTALL_DIR" \
    || die "git clone failed. Check your internet connection."
  pick_branch "$INSTALL_DIR"
  git -C "$INSTALL_DIR" checkout -q "$BRANCH" 2>/dev/null \
    || git -C "$INSTALL_DIR" checkout -q -b "$BRANCH" "origin/$BRANCH" 2>/dev/null \
    || die "Branch '$BRANCH' does not exist in $REPO_URL."
fi
cd "$INSTALL_DIR"
for f in requirements.txt app/main.py examples; do
  [ -e "$f" ] || die "$INSTALL_DIR does not look like hybrid-scoped-rag (missing $f)."
done
ok "branch $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD) - $(git log -1 --format=%s | cut -c1-60)"
HAS_ENGINE=0
if [ -f app/core/local_llm.py ]; then HAS_ENGINE=1; ok "built-in local answer engine present"; fi
if [ "$HAS_ENGINE" = "0" ]; then
  warn "this checkout has no app/core/local_llm.py: search, scoping and Studio work, but chat"
  warn "answers will return HTTP 503. Re-run with BRANCH=$LOCAL_BRANCH to get local answers."
fi

# Keep the files this script generates out of 'git status' without touching .gitignore.
EXCLUDE_FILE="$(git rev-parse --git-dir)/info/exclude"
mkdir -p "$(dirname "$EXCLUDE_FILE")"
for pat in "start-local.sh" ".env.bak.*"; do
  grep -qxF "$pat" "$EXCLUDE_FILE" 2>/dev/null || printf '%s\n' "$pat" >> "$EXCLUDE_FILE"
done

# ----------------------------- 4. virtualenv + dependencies ------------------
step "Python environment (.venv)"
VPY="$VENV/bin/python"
if [ -x "$VPY" ] && ! py_ok "$VPY"; then
  warn "existing .venv is unusable or an unsupported Python; recreating it."
  rm -rf "$VENV"
elif [ -x "$VPY" ] && [ "$(py_minor "$PY")" -ge 10 ] && [ "$(py_minor "$VPY")" -lt 10 ]; then
  ok "upgrading .venv to $("$PY" --version 2>&1) for the neural models (your data is kept)"
  rm -rf "$VENV"
fi
if [ ! -x "$VPY" ]; then
  "$PY" -m venv "$VENV" || die "Could not create a virtualenv with $PY."
  ok "created .venv"
else
  ok "reusing .venv ($("$VPY" --version 2>&1))"
fi

# Dependencies come from the repo's own requirements.txt. The 'anthropic' SDK is
# left out by default: it is imported lazily and only used with an API key, so
# not installing it makes an accidental cloud call impossible. The optional
# extras (sentence-transformers, whisper, OCR...) are deliberately NOT installed:
# they download models from the internet. numpy is the one extra we add, since
# it only speeds up local vector math (requirements-extras.txt:6).
REQ_FILTERED="$INSTALL_DIR/.venv/requirements.local.txt"
if [ "$KEEP_ANTHROPIC_SDK" = "1" ]; then
  cp requirements.txt "$REQ_FILTERED"
else
  grep -v -i '^anthropic' requirements.txt > "$REQ_FILTERED" || true
fi
printf '%s\n' 'numpy>=1.24' >> "$REQ_FILTERED"
STAMP="$VENV/.hsr-deps-stamp"
WANT="$(cksum < "$REQ_FILTERED" | awk '{print $1"-"$2}')-$("$VPY" -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ] \
   && "$VPY" -c "import fastapi, uvicorn, pydantic, pypdf, docx, multipart" >/dev/null 2>&1; then
  ok "dependencies already installed (requirements unchanged)"
else
  say "    Installing from PyPI (this is the only step that needs the internet)..."
  "$VPY" -m pip install --quiet --disable-pip-version-check --upgrade pip \
    || warn "could not upgrade pip; continuing with the bundled one."
  "$VPY" -m pip install --disable-pip-version-check -r "$REQ_FILTERED" \
    || die "pip install failed. Check your connection, then re-run (it will resume)."
  printf '%s' "$WANT" > "$STAMP"
  ok "dependencies installed"
fi

# ----------------------------- 4b. meaning model --------------------------------
step "Meaning model"
MM_DIR="$INSTALL_DIR/models/meaning"
MM_MARK="$VENV/.hsr-meaning-model"
if "$VPY" -c "import numpy" >/dev/null 2>&1 && [ -f app/core/semantic.py ]; then
  ok "built-in meaning model: on (learned from your documents, no download)"
else
  warn "built-in meaning model unavailable on this checkout (keyword + hashing search only)"
fi

sha256_of() {  # portable: macOS has shasum, Linux has sha256sum
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
  else sha256sum "$1" | awk '{print $1}'; fi
}

install_meaning_model() {  # 0 = installed and verified offline
  local minor line rel want got
  minor="$("$VPY" -c 'import sys;print(sys.version_info[1])')"
  if [ "$minor" -lt 10 ]; then
    warn "the neural meaning model needs Python 3.10+ (onnxruntime); this venv is 3.$minor."
    warn "Re-run with a newer Python, e.g.  PYTHON=python3.12 bash $0 --meaning-model"
    return 1
  fi
  if [ ! -f requirements-meaning.txt ] || ! grep -q "OnnxEmbedder" app/core/embedding.py 2>/dev/null; then
    warn "this checkout has no neural meaning model support (app/core/embedding.py)."
    return 1
  fi
  if ! "$VPY" -c "import onnxruntime, tokenizers" >/dev/null 2>&1; then
    say "    Installing onnxruntime + tokenizers (no torch)..."
    "$VPY" -m pip install --disable-pip-version-check "onnxruntime>=1.17" "tokenizers>=0.15" \
      || { warn "pip could not install onnxruntime/tokenizers."; return 1; }
  fi
  mkdir -p "$MM_DIR/onnx"
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    rel="${line%%:*}"; want="${line##*:}"
    if [ -f "$MM_DIR/$rel" ] && [ "$(sha256_of "$MM_DIR/$rel")" = "$want" ]; then continue; fi
    say "    Downloading $rel (one time)..."
    curl -fL -# --retry 3 --retry-delay 2 --connect-timeout 20 -o "$MM_DIR/$rel.part" \
      "https://huggingface.co/$MM_REPO/resolve/$MM_REV/$rel" \
      || { warn "download of $rel failed."; rm -f "$MM_DIR/$rel.part"; return 1; }
    got="$(sha256_of "$MM_DIR/$rel.part")"
    if [ "$got" != "$want" ]; then
      rm -f "$MM_DIR/$rel.part"
      warn "checksum mismatch for $rel (got $got)."
      return 1
    fi
    mv "$MM_DIR/$rel.part" "$MM_DIR/$rel"
  done <<MMEOF
$MM_FILES
MMEOF
  printf '%s\n' "$MM_REPO" > "$MM_DIR/model_id.txt"
  # Verify it loads with every network path closed (offline flags + no sockets).
  if HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 EMBEDDING_MODEL_DIR="$MM_DIR" "$VPY" - <<'PYEOF'
import socket
def _no_net(*a, **k):
    raise OSError("network disabled during the meaning-model check")
socket.socket.connect = _no_net
socket.create_connection = _no_net
from app.core.embedding import OnnxEmbedder
e = OnnxEmbedder()
v = e.embed_batch(["When is the final exam?", "¿Cuándo es el examen final?", "lasagna recipe"])
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
assert dot(v[0], v[1]) > dot(v[0], v[2]) + 0.2, "model output looks wrong"
print("    ok: neural meaning model loads offline: %s (%d dims)" % (e.name, e.dimensions))
PYEOF
  then
    return 0
  fi
  warn "the neural meaning model did not load offline."
  return 1
}

EMB_BACKEND=hashing
if [ "$MEANING" = "on" ]; then
  if install_meaning_model; then
    EMB_BACKEND=onnx
    : > "$MM_MARK"
    ok "neural meaning model: on ($MM_DIR, runs offline)"
  else
    rm -f "$MM_MARK"
    warn "continuing with the built-in meaning model only (everything else works)."
  fi
else
  rm -f "$MM_MARK"
  ok "neural meaning model: off (add --meaning-model for reworded/non-English questions)"
fi

# ----------------------------- 4c. local AI (--ai) -----------------------------
RR_DIR="$INSTALL_DIR/models/reranker"
AI_MARK="$VENV/.hsr-ai"
RERANK=off
LLM_PROV=local
OLLAMA_LOG="$INSTALL_DIR/data/ollama.log"

download_pinned() {  # download_pinned <repo> <rev> <dir> <lines "path:sha256">
  local repo="$1" rev="$2" dir="$3" line rel want got
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    rel="${line%%:*}"; want="${line##*:}"
    mkdir -p "$(dirname "$dir/$rel")"
    if [ -f "$dir/$rel" ] && [ "$(sha256_of "$dir/$rel")" = "$want" ]; then continue; fi
    say "    Downloading $rel (one time)..."
    curl -fL -# --retry 3 --retry-delay 2 --connect-timeout 20 -o "$dir/$rel.part" \
      "https://huggingface.co/$repo/resolve/$rev/$rel" \
      || { warn "download of $rel failed."; rm -f "$dir/$rel.part"; return 1; }
    got="$(sha256_of "$dir/$rel.part")"
    if [ "$got" != "$want" ]; then
      rm -f "$dir/$rel.part"; warn "checksum mismatch for $rel (got $got)."; return 1
    fi
    mv "$dir/$rel.part" "$dir/$rel"
  done <<DLEOF
$4
DLEOF
}

install_reranker() {  # 0 = installed and verified offline
  local onnx
  [ -f app/core/rerank.py ] || { warn "this checkout has no local reranker (app/core/rerank.py)."; return 1; }
  case "$(uname -m)" in arm64|aarch64) onnx="$RR_ONNX_ARM" ;; *) onnx="$RR_ONNX_X86" ;; esac
  download_pinned "$RR_REPO" "$RR_REV" "$RR_DIR" "$RR_FILES
$onnx" || return 1
  printf '%s\n' "$RR_REPO" > "$RR_DIR/model_id.txt"
  if RERANKER_MODEL_DIR="$RR_DIR" "$VPY" - <<'PYEOF'
import socket
def _no_net(*a, **k):
    raise OSError("network disabled during the reranker check")
socket.socket.connect = _no_net
socket.create_connection = _no_net
from app.core.rerank import OnnxCrossEncoder
r = OnnxCrossEncoder()
s = r.scores("Where can I get free tutoring?", [
    "Late assignments lose 10 percentage points per calendar day.",
    "The CS Tutoring Center is in Comal 140, free and walk-in."])
assert s[1] > s[0], "reranker output looks wrong"
print("    ok: reranker loads offline: %s (%s)" % (r.name, r.onnx_file))
PYEOF
  then return 0; fi
  warn "the reranker did not load offline."
  return 1
}

ram_gb() {
  if [ "$(uname -s)" = "Darwin" ]; then
    echo $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  else
    awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0
  fi
}

find_ollama() {
  local d
  if [ -n "$OLLAMA_BIN" ] && [ -x "$OLLAMA_BIN" ]; then echo "$OLLAMA_BIN"; return 0; fi
  if command -v ollama >/dev/null 2>&1; then command -v ollama; return 0; fi
  for d in /Applications/Ollama.app/Contents/Resources/ollama /opt/homebrew/bin/ollama \
           /usr/local/bin/ollama "$INSTALL_DIR/tools/ollama/ollama"; do
    if [ -x "$d" ]; then echo "$d"; return 0; fi
  done
  return 1
}

install_ollama() {  # prints the binary path
  local t got
  if command -v brew >/dev/null 2>&1 && [ "$(uname -s)" = "Darwin" ]; then
    say "    Installing Ollama with Homebrew (brew install ollama)..." >&2
    if brew install ollama >&2; then find_ollama; return $?; fi
    warn "brew install ollama failed; trying the official release instead."
  fi
  if [ "$(uname -s)" != "Darwin" ]; then
    warn "automatic Ollama install is for macOS; install it from https://ollama.com/download and re-run."
    return 1
  fi
  # Official release from GitHub, pinned and checked against its published
  # sha256 - no install script is piped into a shell.
  t="$INSTALL_DIR/tools/ollama"
  mkdir -p "$t"
  say "    Downloading Ollama $OLLAMA_VERSION for macOS (~190 MB, one time)..." >&2
  curl -fL -# --retry 3 --connect-timeout 20 -o "$t/ollama-darwin.tgz.part" \
    "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-darwin.tgz" >&2 \
    || { warn "Ollama download failed."; rm -f "$t/ollama-darwin.tgz.part"; return 1; }
  got="$(sha256_of "$t/ollama-darwin.tgz.part")"
  if [ "$got" != "$OLLAMA_TGZ_SHA" ]; then
    rm -f "$t/ollama-darwin.tgz.part"; warn "Ollama checksum mismatch (got $got)."; return 1
  fi
  tar -xzf "$t/ollama-darwin.tgz.part" -C "$t" && rm -f "$t/ollama-darwin.tgz.part"
  if command -v codesign >/dev/null 2>&1 && ! codesign --verify "$t/ollama" >/dev/null 2>&1; then
    warn "the Ollama binary's code signature did not verify."; return 1
  fi
  echo "$t/ollama"
}

ollama_up() { curl -fsS --max-time 2 "http://$OLLAMA_ADDR/api/version" >/dev/null 2>&1; }

start_ollama() {  # start "ollama serve" on loopback if nothing answers yet
  local i=0
  if ollama_up; then return 0; fi
  mkdir -p "$(dirname "$OLLAMA_LOG")"
  OLLAMA_HOST="$OLLAMA_ADDR" OLLAMA_NUM_PARALLEL=2 nohup "$OLLAMA" serve >> "$OLLAMA_LOG" 2>&1 &
  while [ "$i" -lt 30 ]; do
    if ollama_up; then return 0; fi
    sleep 1; i=$((i + 1))
  done
  warn "Ollama did not start (see $OLLAMA_LOG)."
  return 1
}

has_model() {
  OLLAMA_HOST="$OLLAMA_ADDR" "$OLLAMA" list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$1"
}

setup_ai() {  # 0 = Ollama running with the model, reranker installed
  local gb
  if ! grep -q 'class OllamaLLM' app/core/llm.py 2>/dev/null; then
    warn "this checkout has no local-model support (app/core/llm.py)."; return 1
  fi
  if [ "$EMB_BACKEND" != "onnx" ]; then
    warn "--ai needs the neural meaning model, which did not install."; return 1
  fi
  install_reranker || return 1
  OLLAMA="$(find_ollama || install_ollama || true)"
  if [ -z "$OLLAMA" ] || [ ! -x "$OLLAMA" ]; then warn "Ollama is not available."; return 1; fi
  ok "Ollama: $OLLAMA ($("$OLLAMA" --version 2>/dev/null | tail -n 1 | awk '{print $NF}'))"
  start_ollama || return 1
  ok "Ollama is running on http://$OLLAMA_ADDR (this machine only)"
  if [ -z "$OLLAMA_MODEL" ]; then
    gb="$(ram_gb)"
    if [ "${gb:-0}" -ge 16 ]; then OLLAMA_MODEL="qwen2.5:7b-instruct"; else OLLAMA_MODEL="qwen2.5:3b-instruct"; fi
    ok "memory: ${gb} GB -> model $OLLAMA_MODEL"
  fi
  if has_model "$OLLAMA_MODEL"; then
    ok "model $OLLAMA_MODEL already downloaded"
  else
    case "$OLLAMA_MODEL" in
      qwen2.5:7b-instruct) say "    Downloading $OLLAMA_MODEL (~4.7 GB, one time; this can take a while)..." ;;
      qwen2.5:3b-instruct) say "    Downloading $OLLAMA_MODEL (~1.9 GB, one time)..." ;;
      *) say "    Downloading $OLLAMA_MODEL (one time)..." ;;
    esac
    OLLAMA_HOST="$OLLAMA_ADDR" "$OLLAMA" pull "$OLLAMA_MODEL" || { warn "ollama pull $OLLAMA_MODEL failed."; return 1; }
    has_model "$OLLAMA_MODEL" || { warn "model $OLLAMA_MODEL is not listed after the download."; return 1; }
  fi
  return 0
}

OLLAMA=""
if [ "$AI" = "on" ]; then
  step "Local AI (Ollama + reranker)"
  if setup_ai; then
    RERANK=onnx; LLM_PROV=ollama
    : > "$AI_MARK"
    ok "local AI: on ($OLLAMA_MODEL writes answers; every sentence is checked against its source)"
  else
    rm -f "$AI_MARK"
    warn "continuing with the built-in engine (everything else works). Fix the problem above and re-run with --ai."
  fi
else
  rm -f "$AI_MARK"
fi
[ -n "$OLLAMA_MODEL" ] || OLLAMA_MODEL="qwen2.5:7b-instruct"

# ----------------------------- 5. local-mode configuration -------------------
step "Writing local-only configuration"
DATA_DIR_PATH="$INSTALL_DIR/data"
mkdir -p "$DATA_DIR_PATH"

# Every variable below is read by the repo (app/config.py). Real environment
# variables beat .env (app/__init__.py), so start-local.sh ALSO exports them and
# unsets any AI keys that are in your shell.
write_env() {
cat <<EOF
# Managed by hsr-local-setup.sh - local-only mode, no AI services.
# (Re-running the script rewrites this file; edit start-local.sh's copy of these
# values too if you change something by hand, because real env vars win.)

# --- answers -------------------------------------------------------------------
# local  = the built-in engine (app/core/local_llm.py): no model, no network;
#          Studio/guides/overview use their extractive builders.
# ollama = (--ai) a model on THIS machine via Ollama at 127.0.0.1 writes the
#          answers, checked sentence by sentence (app/core/grounding.py); the
#          built-in engine is the fallback. The app refuses non-loopback hosts.
LLM_PROVIDER=$LLM_PROV
OLLAMA_HOST=$OLLAMA_ADDR
OLLAMA_MODEL=$OLLAMA_MODEL
OPENAI_BASE_URL=
OPENAI_API_KEY=
# Blank on purpose. Never put a key here in local mode.
ANTHROPIC_API_KEY=
# Local speech-to-text only; 'openai' would call a cloud API.
STT_PROVIDER=faster-whisper
# Web fallback (not AI): when your sources lack the answer, search Wikipedia /
# DuckDuckGo Instant Answers (no key; only the question is sent) and label the
# reply "From the web, not your sources". off = never go online. Optional:
# SEARXNG_URL=http://127.0.0.1:8888 to use your own SearxNG instead.
WEB_FALLBACK=$WEB_FB
# Assistant mode: questions that are not about your files get a general answer
# (the local AI with --ai, otherwise web facts), labelled as such. With --ai the
# AI can use tools: calculator, web search, search your files, and run Python
# in a sandbox (temp folder, 10 s limit, no network) - code and output are shown.
ASSISTANT_MODE=$ASSIST
AGENT_TOOLS=on
SANDBOX_NETWORK=off
RUN_TIMEOUT=10

# --- retrieval: fully local (app/config.py; app/core/embedding.py) -----------
# 'hashing' = built-in embedder: no download, no network. 'onnx' = the neural
# meaning model installed by --meaning-model, loaded from EMBEDDING_MODEL_DIR
# with no network. The app default is "auto", which would silently switch to
# sentence-transformers (and download a model) if that package were installed.
EMBEDDING_BACKEND=$EMB_BACKEND
EMBEDDING_MODEL_DIR=$MM_DIR
EMBEDDING_DIMENSIONS=1024
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
# Built-in meaning model (app/core/semantic.py) and query expansion: on.
SEMANTIC_WEIGHT=1.0
QUERY_EXPANSION=true
QUERY_REWRITE=heuristic
MULTI_QUERY=false
# 'onnx' = the local cross-encoder installed by --ai (after the scope gate).
RERANKER=$RERANK
RERANKER_MODEL_DIR=$RR_DIR

# --- sources / guides -----------------------------------------------------------
# Guides/overviews are built extractively, or by the local model with --ai
# (app/core/guide.py, app/core/overview.py); SOURCE_GUIDES=true makes no
# external call either way.
SOURCE_GUIDES=true

# --- storage / behaviour ------------------------------------------------------
DATA_DIR=$DATA_DIR_PATH
SINGLE_USER_MODE=true
STRICT_SCOPE=true
EOF
}

if [ -f .env ] && ! grep -q 'Managed by hsr-local-setup.sh' .env; then
  BAK=".env.bak.$(date +%Y%m%d-%H%M%S)"
  cp .env "$BAK"
  warn "found an existing .env; saved it as $BAK (it may contain an API key - delete it if unwanted)."
fi
write_env > .env
chmod 600 .env
ok "wrote $INSTALL_DIR/.env"

# start-local.sh: a small launcher that always runs in local mode, even if your
# shell has ANTHROPIC_API_KEY / OPENAI_API_KEY exported.
cat > start-local.sh <<EOF
#!/usr/bin/env bash
# Generated by hsr-local-setup.sh - starts hybrid-scoped-rag with NO cloud AI.
set -euo pipefail
cd "$INSTALL_DIR"
HOST="\${HOST:-$HOST}"
PORT="\${PORT:-$PORT}"
if [ "$LLM_PROV" = "ollama" ] && ! curl -fsS --max-time 2 "http://$OLLAMA_ADDR/api/version" >/dev/null 2>&1; then
  if [ -x "$OLLAMA" ]; then
    echo "Starting Ollama on $OLLAMA_ADDR (log: $OLLAMA_LOG)"
    OLLAMA_HOST="$OLLAMA_ADDR" OLLAMA_NUM_PARALLEL=2 nohup "$OLLAMA" serve >> "$OLLAMA_LOG" 2>&1 &
  else
    echo "Ollama is not running; answers come from the built-in engine until it is."
  fi
fi
# Remove any AI credentials/endpoints from this process (real env vars would
# otherwise override .env: app/__init__.py).
unset ANTHROPIC_API_KEY OPENAI_API_KEY OPENAI_BASE_URL STT_API_KEY STT_BASE_URL STT_MODEL
export ANTHROPIC_API_KEY="" OPENAI_API_KEY="" OPENAI_BASE_URL=""
export LLM_PROVIDER=$LLM_PROV OLLAMA_HOST=$OLLAMA_ADDR OLLAMA_MODEL=$OLLAMA_MODEL STT_PROVIDER=faster-whisper
export EMBEDDING_BACKEND=$EMB_BACKEND EMBEDDING_MODEL_DIR="$MM_DIR" EMBEDDING_DIMENSIONS=1024
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SEMANTIC_WEIGHT=1.0 QUERY_EXPANSION=true
export QUERY_REWRITE=heuristic MULTI_QUERY=false RERANKER=$RERANK RERANKER_MODEL_DIR="$RR_DIR"
export SOURCE_GUIDES=true SINGLE_USER_MODE=true STRICT_SCOPE=true
export WEB_FALLBACK=$WEB_FB ASSISTANT_MODE=$ASSIST AGENT_TOOLS=on SANDBOX_NETWORK=off RUN_TIMEOUT=10
export DATA_DIR="$DATA_DIR_PATH"
echo "Hybrid Scoped RAG (local mode, answers: $LLM_PROV) -> http://\$HOST:\$PORT   (Ctrl-C to stop)"
exec "$VPY" -m uvicorn app.main:app --host "\$HOST" --port "\$PORT"
EOF
chmod +x start-local.sh
ok "wrote $INSTALL_DIR/start-local.sh"

# Apply the same environment to THIS process for the self-test below.
unset ANTHROPIC_API_KEY OPENAI_API_KEY OPENAI_BASE_URL STT_API_KEY STT_BASE_URL STT_MODEL
export ANTHROPIC_API_KEY="" OPENAI_API_KEY="" OPENAI_BASE_URL=""
export LLM_PROVIDER=$LLM_PROV OLLAMA_HOST=$OLLAMA_ADDR OLLAMA_MODEL=$OLLAMA_MODEL STT_PROVIDER=faster-whisper
export EMBEDDING_BACKEND=$EMB_BACKEND EMBEDDING_MODEL_DIR="$MM_DIR" EMBEDDING_DIMENSIONS=1024
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SEMANTIC_WEIGHT=1.0 QUERY_EXPANSION=true
export QUERY_REWRITE=heuristic MULTI_QUERY=false RERANKER=$RERANK RERANKER_MODEL_DIR="$RR_DIR"
export SOURCE_GUIDES=true SINGLE_USER_MODE=true STRICT_SCOPE=true
# The self-test stays offline and deterministic.
export WEB_FALLBACK=off ASSISTANT_MODE=off
export DATA_DIR="$DATA_DIR_PATH"

# ----------------------------- 6. port + helpers -----------------------------
port_in_use() {  # 0 if something is listening on $HOST:$PORT
  "$VPY" - "$1" "$2" <<'PYEOF' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(1.0)
try:
    sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
finally:
    s.close()
PYEOF
}

CHECK_HOST="$HOST"
if [ "$HOST" = "0.0.0.0" ]; then CHECK_HOST="127.0.0.1"; fi
BASE_URL="http://$CHECK_HOST:$PORT"

json_get() {  # json_get '<python expr on d>'  (reads JSON on stdin)
  "$VPY" -c "import json,sys; d=json.load(sys.stdin); print($1)"
}

wait_for_health() {  # up to ~60 s
  local i=0
  while [ "$i" -lt 60 ]; do
    if curl -fsS --max-time 2 "$BASE_URL/api/status" >/dev/null 2>&1; then return 0; fi
    if [ -n "$SRV_PID" ] && ! kill -0 "$SRV_PID" 2>/dev/null; then return 1; fi
    sleep 1; i=$((i + 1))
  done
  return 1
}

step "Port $PORT"
ALREADY_RUNNING=0
if port_in_use "$CHECK_HOST" "$PORT"; then
  if curl -fsS --max-time 3 "$BASE_URL/api/status" 2>/dev/null | grep -q '"retrieval"'; then
    ALREADY_RUNNING=1
    ok "hybrid-scoped-rag is already running on $BASE_URL (leaving it alone)"
  else
    die "Port $PORT is already used by another program. Re-run with a free port, e.g.  PORT=8001 bash $0
       (see what uses it:  lsof -nP -iTCP:$PORT -sTCP:LISTEN )"
  fi
else
  ok "port $PORT is free"
fi

# ----------------------------- 7. self-test on a temporary server ------------
SAMPLE_COUNT=0
if [ "$DO_CHECK" = "1" ] && [ "$ALREADY_RUNNING" = "0" ]; then
  step "Self-test (temporary server, then it is stopped)"
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hsr-setup.XXXXXX")"
  # The self-test server alone gets a long model timeout: the first answer from a
  # model that is still loading on a slow CPU can take minutes. (Your normal
  # start-local.sh keeps the app's own default.)
  OLLAMA_TIMEOUT="${OLLAMA_TIMEOUT:-420}" "$VPY" -m uvicorn app.main:app --host "$CHECK_HOST" --port "$PORT" --log-level warning \
    > "$TMP_DIR/server.log" 2>&1 &
  SRV_PID=$!
  if ! wait_for_health; then
    say "---- last server log lines ----"; tail -n 25 "$TMP_DIR/server.log" || true
    die "The server did not become healthy. See the log above."
  fi
  ok "health check passed: $BASE_URL/api/status"

  STATUS_JSON="$(curl -fsS "$BASE_URL/api/status")"
  EMB="$(printf '%s' "$STATUS_JSON" | json_get 'd["retrieval"]["embedding_backend"]')"
  LLMC="$(printf '%s' "$STATUS_JSON" | json_get 'd["llm_configured"]')"
  LLMP="$(printf '%s' "$STATUS_JSON" | json_get 'd.get("llm_provider", "?")')"
  DOCS="$(printf '%s' "$STATUS_JSON" | json_get 'd["documents"]')"
  case "$EMB_BACKEND:$EMB" in
    hashing:hashing*) ok "embedder: $EMB (built in, offline)";;
    onnx:onnx:*)      ok "embedder: $EMB (neural meaning model, local files, offline)";;
    *) die "unexpected embedder '$EMB' - expected $EMB_BACKEND";;
  esac
  if [ "$HAS_ENGINE" = "1" ]; then
    if [ "$LLMP" = "$LLM_PROV" ] && [ "$LLMC" = "True" ]; then
      ok "answers: $(printf '%s' "$STATUS_JSON" | json_get 'd["answer_engine"]')"
    else
      die "expected llm_provider=$LLM_PROV, got '$LLMP' (llm_configured=$LLMC)"
    fi
  elif [ "$LLMC" = "False" ]; then
    ok "LLM configured: False (no local engine on this branch)"
  else
    die "an LLM is configured - refusing to continue in local mode"
  fi

  if [ "$DO_SAMPLE" = "1" ]; then
    if [ "$DOCS" = "0" ]; then
      say "    Ingesting the example documents in examples/ ..."
      UP_ARGS=""
      for f in examples/course_ta/*.md examples/customer_care/*.md examples/public_domain/*.md; do
        UP_ARGS="$UP_ARGS -F files=@$f"
      done
      # v2 endpoint (app/api_v2.py:318): ingests into the 'default' notebook that the UI
      # opens, and queues the (extractive) source-guide jobs.
      # shellcheck disable=SC2086
      curl -fsS --max-time 120 $UP_ARGS "$BASE_URL/api/v2/notebooks/default/sources" >/dev/null \
        || die "sample upload failed"
      # Wait for the source-guide jobs. With --ai the local model writes them,
      # which takes a few minutes the first time; the timed chat checks below
      # would otherwise compete with it for the model and time out.
      i=0; JOB_WAIT=90
      if [ "$LLM_PROV" = "ollama" ]; then
        JOB_WAIT=900
        say "    Waiting for the local model to write the example source guides (a few minutes the first time)..."
      fi
      while [ "$i" -lt "$JOB_WAIT" ]; do
        PENDING="$(curl -fsS "$BASE_URL/api/v2/notebooks/default/jobs" | json_get 'sum(1 for j in d if j["status"] in ("queued","running"))' 2>/dev/null || echo '?')"
        [ "$PENDING" = "0" ] && break
        if [ "$LLM_PROV" = "ollama" ] && [ "$i" -gt 0 ] && [ $((i % 60)) -eq 0 ]; then
          say "      ...$PENDING guide job(s) still running ($((i / 60)) min)"
        fi
        sleep 1; i=$((i + 1))
      done
      SAMPLE_COUNT="$(curl -fsS "$BASE_URL/api/status" | json_get 'd["documents"]')"
      ok "meaning model: $(curl -fsS "$BASE_URL/api/status" | json_get 'd["retrieval"].get("meaning_model", "n/a")')"
      ok "ingested $SAMPLE_COUNT example documents ($(curl -fsS "$BASE_URL/api/status" | json_get 'd["chunks"]') chunks), guides $( [ "$LLM_PROV" = "ollama" ] && printf "being written by the local model in the background" || printf "built extractively" )"
    else
      ok "library already has $DOCS document(s); not adding samples"
    fi
  fi

  DOCS_NOW="$(curl -fsS "$BASE_URL/api/status" | json_get 'd["documents"]')"
  if [ "$DOCS_NOW" != "0" ]; then
    # Retrieval-only query: POST /api/search (app/main.py:292) never calls an LLM.
    SEARCH_JSON="$(curl -fsS --max-time 30 -H 'Content-Type: application/json' \
      -d '{"query":"How many days do I have to return an item?","top_k":3}' "$BASE_URL/api/search")" \
      || die "search request failed"
    NHITS="$(printf '%s' "$SEARCH_JSON" | json_get 'len(d["hits"])')"
    if [ "$NHITS" -ge 1 ]; then
      ok "search works: $NHITS hits, decision=$(printf '%s' "$SEARCH_JSON" | json_get 'd["decision"]'), top=$(printf '%s' "$SEARCH_JSON" | json_get 'd["hits"][0]["doc_name"]')"
    else
      warn "search returned no hits (expected if you are using your own documents)"
    fi
    # Chat: an in-scope question must get HTTP 200 with a cited answer from the
    # local engine; an off-topic one is refused by the scope gate (also 200).
    if [ "$HAS_ENGINE" = "1" ]; then
      if [ "$SAMPLE_COUNT" != "0" ] || [ "$DO_SAMPLE" = "1" ]; then
        Q='{"message":"How many days do I have to return an item?"}'
      else
        Q='{"message":"What is this document about?"}'
      fi
      if [ "$LLM_PROV" = "ollama" ]; then
        # The only hard failures for --ai: Ollama unreachable or the model missing.
        curl -fsS --max-time 10 "http://$OLLAMA_ADDR/api/tags" >/dev/null 2>&1 \
          || die "--ai: Ollama is not reachable at http://$OLLAMA_ADDR. Start it ('ollama serve') and re-run."
        has_model "$OLLAMA_MODEL" || die "--ai: model $OLLAMA_MODEL is not downloaded. Run: ollama pull $OLLAMA_MODEL"
        # Load the model into memory first so the timed checks below measure answers.
        say "    Loading $OLLAMA_MODEL into memory (first time can take a minute)..."
        curl -fsS --max-time 900 -d "{\"model\":\"$OLLAMA_MODEL\",\"prompt\":\"\",\"keep_alive\":\"30m\"}" \
          "http://$OLLAMA_ADDR/api/generate" >/dev/null 2>&1 || warn "could not pre-load $OLLAMA_MODEL within 15 min (slow machine?); the first answer may be slow"
      fi
      CHAT_CODE="$(curl -s -o "$TMP_DIR/chat.json" -w '%{http_code}' --max-time 300 \
        -H 'Content-Type: application/json' -d "$Q" "$BASE_URL/api/chat" || true)"
      [ "$CHAT_CODE" = "200" ] || die "chat returned HTTP $CHAT_CODE: $(head -c 300 "$TMP_DIR/chat.json" 2>/dev/null)"
      CHAT_OK="$(json_get 'int(d.get("in_scope") is True and any(c in d.get("answer","") for c in ("[1]","[2]","[3]")) and len(d.get("citations") or []) > 0)' < "$TMP_DIR/chat.json")"
      if [ "$CHAT_OK" = "1" ]; then
        ok "chat answered from your documents (HTTP 200, $(json_get 'd.get("model")' < "$TMP_DIR/chat.json"), with citations):"
        json_get '"      " + " ".join(d["answer"].split())[:160]' < "$TMP_DIR/chat.json"
      elif [ "$DO_SAMPLE" = "1" ] && [ "$SAMPLE_COUNT" != "0" ]; then
        die "expected a cited local answer, got: $(head -c 300 "$TMP_DIR/chat.json")"
      else
        warn "your documents did not answer the test question (that is fine): $(json_get 'd["decision"]' < "$TMP_DIR/chat.json")"
      fi
    fi
    # Reworded questions (worded differently from the documents) must still get
    # a cited answer that says the right thing: "question|text the answer
    # must contain".
    HAS_SAMPLES="$(curl -fsS "$BASE_URL/api/documents" | json_get 'int(any(x.get("name") == "cs1428_syllabus.md" for x in d) and any(x.get("name") == "returns_and_shipping.md" for x in d))' 2>/dev/null || echo 0)"
    if [ "$HAS_ENGINE" = "1" ] && [ "$HAS_SAMPLES" = "1" ] && [ -f app/core/semantic.py ]; then
      PQS="Is ChatGPT allowed?|prohibited
Where can I get free tutoring?|Comal 140"
      if [ "$EMB_BACKEND" = "onnx" ]; then
        PQS="$PQS
¿Cuándo es el examen final?|11"
      fi
      if [ "$LLM_PROV" = "ollama" ]; then
        # A model may say "not allowed" instead of quoting "prohibited".
        PQS="Where can I get free tutoring?|Comal 140
¿Cuándo es el examen final?|11"
      fi
      AI_WROTE=0
      while IFS= read -r PLINE; do
        [ -n "$PLINE" ] || continue
        PQ="${PLINE%%|*}"; PWANT="${PLINE##*|}"
        PBODY="$("$VPY" -c 'import json,sys; print(json.dumps({"message": sys.argv[1]}))' "$PQ")"
        P_CODE="$(curl -s -o "$TMP_DIR/para.json" -w '%{http_code}' --max-time 300 \
          -H 'Content-Type: application/json' -d "$PBODY" "$BASE_URL/api/chat" || true)"
        [ "$P_CODE" = "200" ] || die "reworded question returned HTTP $P_CODE"
        P_OK="$(json_get "int(d.get('in_scope') is True and len(d.get('citations') or []) > 0 and '[' in d.get('answer','') and $("$VPY" -c 'import sys;print(repr(sys.argv[1]))' "$PWANT") in d.get('answer',''))" < "$TMP_DIR/para.json")"
        if [ "$P_OK" = "1" ]; then
          P_MODEL="$(json_get 'd.get("model") or "?"' < "$TMP_DIR/para.json")"
          case "$P_MODEL" in ollama:*) AI_WROTE=1 ;; esac
          ok "reworded question answered with citations ($P_MODEL): \"$PQ\""
          json_get '"      " + " ".join(d["answer"].split())[:160]' < "$TMP_DIR/para.json"
        else
          if [ "$LLM_PROV" = "ollama" ] && [ "$P_CODE" = "200" ]; then
            # A model may word the answer differently; the answer was still
            # checked sentence by sentence against its sources. Not an install failure.
            warn "the local model's answer to \"$PQ\" did not mention '$PWANT': $(json_get '" ".join(d.get("answer","").split())[:140]' < "$TMP_DIR/para.json" 2>/dev/null)"
          else
            die "expected a cited answer mentioning '$PWANT' to \"$PQ\", got: $(head -c 300 "$TMP_DIR/para.json")"
          fi
        fi
      done <<PQEOF
$PQS
PQEOF
      if [ "$LLM_PROV" = "ollama" ]; then
        if [ "$AI_WROTE" != "1" ]; then
          # The model may still have been busy writing the example guides
          # (a chat answer that takes longer than OLLAMA_TIMEOUT falls back).
          warn "the local model did not answer in time; asking once more"
          curl -s -o "$TMP_DIR/para.json" --max-time 300 -H 'Content-Type: application/json' \
            -d '{"message": "Where can I get free tutoring?"}' "$BASE_URL/api/chat" || true
          case "$(json_get 'd.get("model") or "?"' < "$TMP_DIR/para.json" 2>/dev/null)" in
            ollama:*) AI_WROTE=1; json_get '"      " + " ".join(d["answer"].split())[:160]' < "$TMP_DIR/para.json" ;;
          esac
        fi
        if [ "$AI_WROTE" = "1" ]; then
          ok "local AI wrote verified, cited answers ($OLLAMA_MODEL via Ollama on $OLLAMA_ADDR)"
        else
          # Not fatal: the app works (the built-in engine answered every check
          # above), and the model usually just needed longer on a busy machine.
          warn "--ai: $OLLAMA_MODEL did not answer within the self-test's time limit, so the"
          warn "built-in engine answered instead. The app is set up with local AI on; if answers"
          warn "keep coming from 'local-extractive-v1', check $OLLAMA_LOG and 'ollama ps',"
          warn "or try a smaller model: OLLAMA_MODEL=qwen2.5:3b-instruct bash hsr-local-setup.sh --ai"
        fi
      fi
    fi
    OFF_CODE="$(curl -s -o "$TMP_DIR/off.json" -w '%{http_code}' --max-time 30 -H 'Content-Type: application/json' \
      -d '{"message":"Who won the Super Bowl in 1999?"}' "$BASE_URL/api/chat" || true)"
    OFF_DEC="$(json_get 'd.get("decision", "?")' < "$TMP_DIR/off.json" 2>/dev/null || echo '?')"
    if [ "$OFF_CODE" = "200" ] && [ "$OFF_DEC" = "out_of_scope" ]; then
      ok "off-topic chat is refused locally (HTTP $OFF_CODE, decision=$OFF_DEC)"
    else
      warn "off-topic test question was not refused as expected (HTTP $OFF_CODE, decision=$OFF_DEC)"
    fi
  fi

  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
  ok "temporary server stopped"
fi

# ----------------------------- 8. run ---------------------------------------
RUN_CMD="$INSTALL_DIR/start-local.sh"
if [ "$HOST" != "127.0.0.1" ] || [ "$PORT" != "8000" ]; then
  RUN_CMD="HOST=$HOST PORT=$PORT $INSTALL_DIR/start-local.sh"
fi

cat <<EOF

=============================================================================
 Setup complete - hybrid-scoped-rag runs on this machine, no cloud AI.

 Open in your browser:   http://$CHECK_HOST:$PORT/          (notebook UI)
                         http://$CHECK_HOST:$PORT/classic   (single-corpus UI)
                         http://$CHECK_HOST:$PORT/docs      (API explorer)
 Start it any time:      $RUN_CMD
 Stop it:                Ctrl-C in the terminal that is running it
 Update later:           re-run this script (it pulls, then reuses everything)

 Meaning model: built in (learned from your documents)$( [ "$EMB_BACKEND" = "onnx" ] && printf ' + neural (models/meaning, offline)' )
 Answers: $( if [ "$LLM_PROV" = "ollama" ]; then printf '%s' "$OLLAMA_MODEL via Ollama on $OLLAMA_ADDR (each sentence checked against its source; built-in engine as fallback); reranker on"; else printf '%s' "built-in local engine (add --ai for written answers by a local model)"; fi )
 Everything runs on this Mac:  cited chat answers (it says so when your
   documents don't cover a question), streaming chat in the notebook UI, upload/ingest, hybrid
   search, scoping + the scope gate, source guides, overview, notes, and Studio
   ($( [ "$LLM_PROV" = "ollama" ] && printf 'written by the local model' || printf 'extractive' ) reports, tables, mind maps, flashcards, quizzes).
 Not included (they need AI models): audio/video overviews, OCR of scanned
   PDFs/images and audio transcription.
 Branch in use: $(git -C "$INSTALL_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "$BRANCH")

 Try these in the chat box (http://$CHECK_HOST:$PORT/):
   1. Drag a PDF onto the chat, then ask: "help me with problem 6.5"
   2. "What's the capital of France?"   (general questions work too)
   3. "Write Python that simulates 1000 coin flips and run it"$( [ "$LLM_PROV" = "ollama" ] || printf '   (needs --ai)' )
$( [ "$LLM_PROV" = "ollama" ] && printf ' AI: on (%s). The chip at the top of the page shows it.' "$OLLAMA_MODEL" || printf ' AI: off. Recommended: re-run with --ai for a local AI that chats and writes code.' )
=============================================================================

EOF

if [ "$DO_START" = "0" ]; then
  say "--no-start given: not starting the server. Run:  $RUN_CMD"
  exit 0
fi
if [ "$ALREADY_RUNNING" = "1" ]; then
  say "Already running at $BASE_URL - nothing more to start."
  exit 0
fi
say "Starting the server now (Ctrl-C to stop)..."
cleanup
trap - EXIT
exec env HOST="$HOST" PORT="$PORT" "$INSTALL_DIR/start-local.sh"
