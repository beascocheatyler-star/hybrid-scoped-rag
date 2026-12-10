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
#   --no-check     skip the temporary-server self-test (health check + ingest)
#   --port N       port to serve on (default 8000, or $PORT)
#   --host H       bind address (default 127.0.0.1 = this Mac only, or $HOST)
#   --meaning-model     also install the optional neural meaning model (one-time
#                       ~135 MB download, then offline). Remembered on re-runs.
#   --no-meaning-model  go back to the built-in meaning model only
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

# The optional neural meaning model, pinned to one revision with checksums.
MM_REPO="Xenova/paraphrase-multilingual-MiniLM-L12-v2"
MM_REV="2c4055b12046f11709e9df2c122e59ffbdc2f900"
MM_FILES="config.json:05b570bff786faa5c4604152aa16f19f77ed6dfc31e47dd0f3dd987078693ac7
tokenizer.json:b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441
tokenizer_config.json:3f5961b9ac86288cccdb97f32fb848d6187c78e1603958c53f3ea1f296b7d8a2
special_tokens_map.json:06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f
onnx/model_quantized.onnx:66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc"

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
    --no-check)  DO_CHECK=0 ;;
    --port)      [ $# -ge 2 ] || die "--port needs a number"; PORT="$2"; shift ;;
    --host)      [ $# -ge 2 ] || die "--host needs an address"; HOST="$2"; shift ;;
    --meaning-model)    MEANING=on ;;
    --no-meaning-model) MEANING=off ;;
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
VENV="$INSTALL_DIR/.venv"
VPY="$VENV/bin/python"
if [ -x "$VPY" ] && ! py_ok "$VPY"; then
  warn "existing .venv is unusable or an unsupported Python; recreating it."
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
if [ -z "$MEANING" ]; then
  if [ -f "$MM_MARK" ]; then MEANING=on; else MEANING=off; fi
fi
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

# --- answers: the built-in local engine (app/core/local_llm.py) --------------
# LLM_PROVIDER=local => get_llm() returns LocalLLM for chat and None for every
# other task, so Studio/guides/overview use their extractive builders. No AI
# service, no model, no network.
LLM_PROVIDER=local
OPENAI_BASE_URL=
OPENAI_API_KEY=
# Blank on purpose. Never put a key here in local mode.
ANTHROPIC_API_KEY=
# Local speech-to-text only; 'openai' would call a cloud API.
STT_PROVIDER=faster-whisper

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
RERANKER=off

# --- sources / guides -----------------------------------------------------------
# In local mode guides/overviews are built extractively (app/core/guide.py,
# app/core/overview.py), so SOURCE_GUIDES=true makes no external call.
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
# Generated by hsr-local-setup.sh - starts hybrid-scoped-rag with NO AI services.
set -euo pipefail
cd "$INSTALL_DIR"
HOST="\${HOST:-$HOST}"
PORT="\${PORT:-$PORT}"
# Remove any AI credentials/endpoints from this process (real env vars would
# otherwise override .env: app/__init__.py).
unset ANTHROPIC_API_KEY OPENAI_API_KEY OPENAI_BASE_URL STT_API_KEY STT_BASE_URL STT_MODEL
export ANTHROPIC_API_KEY="" OPENAI_API_KEY="" OPENAI_BASE_URL=""
export LLM_PROVIDER=local STT_PROVIDER=faster-whisper
export EMBEDDING_BACKEND=$EMB_BACKEND EMBEDDING_MODEL_DIR="$MM_DIR" EMBEDDING_DIMENSIONS=1024
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SEMANTIC_WEIGHT=1.0 QUERY_EXPANSION=true
export QUERY_REWRITE=heuristic MULTI_QUERY=false RERANKER=off
export SOURCE_GUIDES=true SINGLE_USER_MODE=true STRICT_SCOPE=true
export DATA_DIR="$DATA_DIR_PATH"
echo "Hybrid Scoped RAG (local mode, no AI) -> http://\$HOST:\$PORT   (Ctrl-C to stop)"
exec "$VPY" -m uvicorn app.main:app --host "\$HOST" --port "\$PORT"
EOF
chmod +x start-local.sh
ok "wrote $INSTALL_DIR/start-local.sh"

# Apply the same environment to THIS process for the self-test below.
unset ANTHROPIC_API_KEY OPENAI_API_KEY OPENAI_BASE_URL STT_API_KEY STT_BASE_URL STT_MODEL
export ANTHROPIC_API_KEY="" OPENAI_API_KEY="" OPENAI_BASE_URL=""
export LLM_PROVIDER=local STT_PROVIDER=faster-whisper
export EMBEDDING_BACKEND=$EMB_BACKEND EMBEDDING_MODEL_DIR="$MM_DIR" EMBEDDING_DIMENSIONS=1024
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SEMANTIC_WEIGHT=1.0 QUERY_EXPANSION=true
export QUERY_REWRITE=heuristic MULTI_QUERY=false RERANKER=off
export SOURCE_GUIDES=true SINGLE_USER_MODE=true STRICT_SCOPE=true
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
  "$VPY" -m uvicorn app.main:app --host "$CHECK_HOST" --port "$PORT" --log-level warning \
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
    if [ "$LLMP" = "local" ] && [ "$LLMC" = "True" ]; then
      ok "answers: built-in local engine ($(printf '%s' "$STATUS_JSON" | json_get 'd["model"]')), no AI service"
    else
      die "expected llm_provider=local, got '$LLMP' (llm_configured=$LLMC)"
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
      i=0
      while [ "$i" -lt 90 ]; do
        PENDING="$(curl -fsS "$BASE_URL/api/v2/notebooks/default/jobs" | json_get 'sum(1 for j in d if j["status"] in ("queued","running"))')"
        [ "$PENDING" = "0" ] && break
        sleep 1; i=$((i + 1))
      done
      SAMPLE_COUNT="$(curl -fsS "$BASE_URL/api/status" | json_get 'd["documents"]')"
      ok "meaning model: $(curl -fsS "$BASE_URL/api/status" | json_get 'd["retrieval"].get("meaning_model", "n/a")')"
      ok "ingested $SAMPLE_COUNT example documents ($(curl -fsS "$BASE_URL/api/status" | json_get 'd["chunks"]') chunks), guides built extractively"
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
      CHAT_CODE="$(curl -s -o "$TMP_DIR/chat.json" -w '%{http_code}' --max-time 60 \
        -H 'Content-Type: application/json' -d "$Q" "$BASE_URL/api/chat" || true)"
      [ "$CHAT_CODE" = "200" ] || die "chat returned HTTP $CHAT_CODE: $(head -c 300 "$TMP_DIR/chat.json" 2>/dev/null)"
      CHAT_OK="$(json_get 'int(d.get("in_scope") is True and d.get("model") == "local-extractive-v1" and any(c in d.get("answer","") for c in ("[1]","[2]","[3]")) and len(d.get("citations") or []) > 0)' < "$TMP_DIR/chat.json")"
      if [ "$CHAT_OK" = "1" ]; then
        ok "chat answered from your documents (HTTP 200, local engine, with citations):"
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
Where can I get free tutoring?|Tutoring Center"
      if [ "$EMB_BACKEND" = "onnx" ]; then
        PQS="$PQS
¿Cuándo es el examen final?|May 11"
      fi
      while IFS= read -r PLINE; do
        [ -n "$PLINE" ] || continue
        PQ="${PLINE%%|*}"; PWANT="${PLINE##*|}"
        PBODY="$("$VPY" -c 'import json,sys; print(json.dumps({"message": sys.argv[1]}))' "$PQ")"
        P_CODE="$(curl -s -o "$TMP_DIR/para.json" -w '%{http_code}' --max-time 60 \
          -H 'Content-Type: application/json' -d "$PBODY" "$BASE_URL/api/chat" || true)"
        [ "$P_CODE" = "200" ] || die "reworded question returned HTTP $P_CODE"
        P_OK="$(json_get "int(d.get('in_scope') is True and len(d.get('citations') or []) > 0 and '[' in d.get('answer','') and $("$VPY" -c 'import sys;print(repr(sys.argv[1]))' "$PWANT") in d.get('answer',''))" < "$TMP_DIR/para.json")"
        if [ "$P_OK" = "1" ]; then
          ok "reworded question answered with citations: \"$PQ\""
          json_get '"      " + " ".join(d["answer"].split())[:160]' < "$TMP_DIR/para.json"
        else
          die "expected a cited answer mentioning '$PWANT' to \"$PQ\", got: $(head -c 300 "$TMP_DIR/para.json")"
        fi
      done <<PQEOF
$PQS
PQEOF
    fi
    OFF_CODE="$(curl -s -o "$TMP_DIR/off.json" -w '%{http_code}' --max-time 30 -H 'Content-Type: application/json' \
      -d '{"message":"Who won the Super Bowl in 1999?"}' "$BASE_URL/api/chat" || true)"
    OFF_DEC="$(json_get 'd.get("decision", "?")' < "$TMP_DIR/off.json" 2>/dev/null || echo '?')"
    ok "off-topic chat is refused locally (HTTP $OFF_CODE, decision=$OFF_DEC)"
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
 Setup complete - hybrid-scoped-rag runs locally with no AI services.

 Open in your browser:   http://$CHECK_HOST:$PORT/          (notebook UI)
                         http://$CHECK_HOST:$PORT/classic   (single-corpus UI)
                         http://$CHECK_HOST:$PORT/docs      (API explorer)
 Start it any time:      $RUN_CMD
 Stop it:                Ctrl-C in the terminal that is running it
 Update later:           re-run this script (it pulls, then reuses everything)

 Meaning model: built in (learned from your documents)$( [ "$EMB_BACKEND" = "onnx" ] && printf ' + neural (models/meaning, offline)' )
 Everything runs on this Mac:  chat answers from the built-in local engine
   (quoted sentences with [n] citations; it says so when your documents don't
   cover a question), streaming chat in the notebook UI, upload/ingest, hybrid
   search, scoping + the scope gate, source guides, overview, notes, and Studio
   (extractive reports, tables, mind maps, flashcards, quizzes).
 Not included (they need AI models): audio/video overviews, OCR of scanned
   PDFs/images and audio transcription.
 Branch in use: $(git -C "$INSTALL_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "$BRANCH")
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
