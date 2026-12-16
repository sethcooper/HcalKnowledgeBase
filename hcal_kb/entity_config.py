"""Load locally maintained canonical entity definitions."""

from pathlib import Path

import yaml
import logging

from hcal_kb.entity_types import normalize_entity_type

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "config"
    / "private_entities.yaml"
)


def load_known_entities(config_path=DEFAULT_CONFIG_PATH):
    """Load private entity definitions, or return an empty mapping."""
    path = Path(config_path)

    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    entities = config.get("entities", {})

    LOGGER.info("Load known entities from config file: %s", config_path)

    if not isinstance(entities, dict):
        raise ValueError(
            "The 'entities' section in private_entities.yaml "
            "must be a mapping"
        )

    normalized = {}

    for key, definition in entities.items():
        if not isinstance(definition, dict):
            raise ValueError(
                f"Invalid definition for known entity: {key}"
            )

        name = str(definition.get("name", key)).strip()

        if not name:
            raise ValueError(
                f"Known entity {key!r} has an empty name"
            )

        entity_type = str(
            definition.get("type", "Unknown")
        ).strip()

        description = str(
            definition.get("description", "")
        ).strip()

        normalized[str(key).strip().casefold()] = {
            "name": name,
            "type": normalize_entity_type(entity_type),
            "description": description,
        }

    return normalized


def canonicalize_entity(
    name,
    entity_type,
    description,
    known_entities,
):
    """Apply a private canonical definition when one is configured."""
    clean_name = str(name or "").strip()

    if not clean_name:
        return None

    known = known_entities.get(clean_name.casefold())

    if known:
        return (
            known["name"],
            known["type"],
            known["description"],
        )

    return (
        clean_name,
        normalize_entity_type(entity_type),
        str(description or "").strip(),
    )
