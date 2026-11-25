"""List the Gemini models your API key can use and check the configured ids exist.

Free call (a model listing, no generation). Needs GOOGLE_API_KEY in the environment:
    uv run --env-file .env python scripts/list_models.py
The key is read by the SDK from the environment and is never printed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google import genai  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> int:
    if not os.environ.get("GOOGLE_API_KEY"):
        print(
            "GOOGLE_API_KEY is not set. Run with: uv run --env-file .env python "
            "scripts/list_models.py"
        )
        return 2
    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    available: set[str] = set()
    for model in client.models.list():
        name = (model.name or "").removeprefix("models/")
        actions = model.supported_actions or []
        if "generateContent" in actions:
            available.add(name)
    print("Models supporting generateContent:")
    for name in sorted(available):
        print(f"  {name}")
    s = get_settings()
    configured = {
        "generator_model": s.generator_model,
        "grader_model": s.grader_model,
        "issup_model": s.issup_model,
        "judge_model": s.judge_model,
    }
    ok = True
    print("\nConfigured models:")
    for field, name in configured.items():
        found = name in available
        ok &= found
        print(f"  {field:16} {name:28} {'OK' if found else 'NOT AVAILABLE'}")
    print("\nNote: this lists models, not free-tier quotas. Check RPM/RPD in AI Studio.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
