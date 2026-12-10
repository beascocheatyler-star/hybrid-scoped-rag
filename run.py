#!/usr/bin/env python3
"""Start the server.

A convenience wrapper so the project runs with `python run.py` and no uvicorn
incantation. Prints which answer engine is active: the built-in local engine
(the default with no key: no AI service, no network) or a configured model.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the scoped document chatbot.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8000, help="Port.")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on edit.")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print(
            "Missing dependencies. Install them first:\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    from app.config import get_settings

    settings = get_settings()

    print("\n  Scoped Document Chatbot")
    print("  " + "-" * 40)
    print("  Data dir:   {}".format(settings.data_dir))
    print("  Scope floor:{:.2f}".format(settings.relevance_floor))

    from app.core.llm import provider_name

    provider = provider_name(settings)
    if provider == "local":
        print("  Answers:    built-in local engine (no AI service, no network)")
        print("              Set ANTHROPIC_API_KEY or LLM_PROVIDER=openai to use a model instead.")
    elif provider == "none":
        print("  Answers:    OFF (LLM_PROVIDER=none) - search and scope checks only")
    elif provider == "openai":
        print("  Answers:    {} via {}".format(settings.model, settings.openai_base_url or "(OPENAI_BASE_URL unset)"))
    else:
        print("  Answers:    {} via Anthropic ({})".format(
            settings.model, "API key configured" if settings.has_api_key else "API key MISSING"))
    print()
    print("  → http://{}:{}".format(
        "localhost" if args.host in {"127.0.0.1", "0.0.0.0"} else args.host, args.port
    ))
    print()

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
