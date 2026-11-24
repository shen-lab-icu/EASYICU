"""Account discovery exposes the Codex registry's model IDs."""

import json
from pathlib import Path

from easyicu.webserver.pi_copilot import install


def test_codex_registry_uses_chat_model_ids(tmp_path: Path) -> None:
    registry = tmp_path / install._PI_CODEX_MODEL_REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text(
        json.dumps({
            "openai-codex-responses": {
                "chat:synthetic-chat": {"id": "synthetic-chat", "type": "chat"},
                "image:synthetic-image": {"id": "synthetic-image", "type": "image"},
                "synthetic-legacy": {},
            },
        }),
        encoding="utf8",
    )

    assert install.codex_conversation_models(tmp_path) == {"synthetic-chat", "synthetic-legacy"}
