#!/usr/bin/env python3
"""Compare Pi cache usage on a fixed public MIMIC-IV Demo schema conversation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.install import packaged_app_dir

PROMPTS = (
    "Using only the public MIMIC-IV Demo schema, explain the relationship "
    "between hosp.admissions and icu.icustays. Use no tools or patient records.",
    "For the same public MIMIC-IV Demo schema, contrast the hospital admission "
    "and ICU stay units of analysis. Use no tools or patient records.",
    "For the same public MIMIC-IV Demo schema, explain how joining patients, "
    "admissions and icustays can change row cardinality. Use no tools or patient records.",
    "Summarize those schema considerations in a short checklist. "
    "Use no tools or patient records.",
)


def main() -> None:
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    base_url = os.environ.get("EASYICU_PI_BASE_URL", "http://127.0.0.1:8317/v1")
    endpoint = urlsplit(base_url)
    if (
        endpoint.scheme not in {"http", "https"}
        or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
        or endpoint.username is not None
        or endpoint.password is not None
    ):
        raise SystemExit("Use a local CLIProxyAPI endpoint without URL credentials.")

    with tempfile.TemporaryDirectory(prefix="pi-cache-demo-", dir=scratch) as directory:
        root = Path(directory)
        gateway = PiGatewayClient(
            app_dir=packaged_app_dir(),
            cwd=root,
            session_dir=root / "sessions",
            environ={
                "PATH": os.environ["PATH"],
                "HOME": str(root),
                "TMPDIR": directory,
                "EASYICU_PI_API_KEY": os.environ["EASYICU_PI_API_KEY"],
                "EASYICU_PI_BASE_URL": base_url,
                "EASYICU_PI_MODEL": os.environ["EASYICU_PI_MODEL"],
                "EASYICU_PI_PROVIDER": "easyicu-local",
                "EASYICU_PI_API": "openai-completions",
            },
        )
        try:
            version = gateway.request("runtime.status")["pi_package_version"]
            session = {"session_id": "public-demo-cache"}
            gateway.request("session.create", {**session, "thinking_level": "medium"})
            for message in PROMPTS:
                state = gateway.request("session.prompt", {**session, "message": message})
                if state["transcript"][-1]["stop_reason"] != "stop":
                    raise SystemExit("A prompt failed before a complete sample was collected.")
        finally:
            gateway.close()

        shell = state["shell_usage"]
        usage = shell["usage"]
        tokens = shell["tokens"]
        raw_input = tokens["input"] + tokens["cacheRead"] + tokens["cacheWrite"]
        if (
            not usage["accounting_complete"]
            or usage["provider_reported_calls"] != len(PROMPTS)
            or usage["calls"] != len(PROMPTS)
            or raw_input < 10
        ):
            raise SystemExit("The proxy did not return complete usage for the fixed prompt sequence.")
        print(f"Pi {version} cached input share: {tokens['cacheRead'] / raw_input:.2%}")


if __name__ == "__main__":
    main()
