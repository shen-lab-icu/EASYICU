"""Replay reads the identifier carried by registry validation errors."""

from easyicu.resources import UnregisteredDefinitionError
from tools.owner_coverage_replay import _unknown_concept_ids


def test_registry_error_preserves_the_exact_identifier() -> None:
    class ValidationError(Exception):
        def errors(self):
            error = UnregisteredDefinitionError("synthetic.column")
            return [{"msg": str(error), "ctx": {"error": error}}]

    assert _unknown_concept_ids(ValidationError()) == ("synthetic.column",)
