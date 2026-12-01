from pathlib import Path


def merge_writer_ack(receipt: Path, skills: dict) -> None:
    """Project the durable acknowledgment onto the host-owned snapshot."""
    marker = receipt.with_name(f".writer-guidance-{receipt.parent.parent.name}")
    if not marker.is_symlink() and marker.is_dir():
        skills["applied_skill_ids"] = [
            skill for skill, text in skills["guidance"].items() if text.strip()
        ]
