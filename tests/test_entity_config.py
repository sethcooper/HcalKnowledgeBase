import yaml

from hcal_kb.entity_config import (
    canonicalize_entity,
    load_known_entities,
)


def test_load_known_entities(tmp_path):
    config_file = tmp_path / "private_entities.yaml"

    config_file.write_text(
        yaml.safe_dump({
            "entities": {
                "cmsfoo": {
                    "name": "cmsfoo",
                    "type": "DNS Alias",
                    "description": "Round-robin alias.",
                }
            }
        }),
        encoding="utf-8",
    )

    entities = load_known_entities(config_file)

    assert entities["cmsfoo"]["type"] == "DNS Alias"


def test_private_entity_overrides_llm_classification():
    known = {
        "cmsfoo": {
            "name": "cmsfoo",
            "type": "DNS Alias",
            "description": "Round-robin alias.",
        }
    }

    result = canonicalize_entity(
        "cmsfoo",
        "Account",
        "A user account.",
        known,
    )

    assert result == (
        "cmsfoo",
        "DNS Alias",
        "Round-robin alias.",
    )


def test_unknown_entity_uses_normalization():
    result = canonicalize_entity(
        "somehost",
        "hostname",
        "A host.",
        {},
    )

    assert result == (
        "somehost",
        "Hostname",
        "A host.",
    )


def test_missing_config_returns_empty_mapping(tmp_path):
    result = load_known_entities(
        tmp_path / "does_not_exist.yaml"
    )

    assert result == {}
