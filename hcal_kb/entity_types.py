"""Canonical entity-type labels used by the knowledge-base pipeline."""

import re


# These are formatting aliases, not semantic equivalences.
# Add entries here when the same type appears with different spelling.
_CANONICAL_TYPES = {
    "hostname": "Hostname",
    "dns alias": "DNS Alias",
    "hostname pattern": "Hostname Pattern",
    "software": "Software",
    "script": "Script",
    "hardware": "Hardware",
    "service": "Service",
    "protocol": "Protocol",
    "configuration file": "Configuration File",
    "command": "Command",
    "account": "Account",
    "person": "Person",
    "organization": "Organization",
    "document": "Document",
    "alarm rule": "Alarm Rule",
}

# Preserve common technical acronyms when formatting an unfamiliar type.
_ACRONYMS = {
    "cms": "CMS",
    "db": "DB",
    "dns": "DNS",
    "fpga": "FPGA",
    "hcal": "HCAL",
    "http": "HTTP",
    "https": "HTTPS",
    "i2c": "I2C",
    "ipmi": "IPMI",
    "pci": "PCI",
    "qie": "QIE",
    "sql": "SQL",
    "ssh": "SSH",
    "tcp": "TCP",
    "udp": "UDP",
    "usb": "USB",
    "vme": "VME",
}


def normalize_entity_type(entity_type: object) -> str:
    """Return a stable display label for an extracted entity type.

    Case, whitespace, hyphens, and underscores are normalized.
    Known labels use an explicit canonical spelling. Unknown labels
    are formatted consistently without being mapped to another concept.
    """
    raw = str(entity_type or "").strip()

    if not raw:
        return "Unknown"

    # Treat spaces, hyphens, and underscores as equivalent separators.
    key = re.sub(r"[\s_-]+", " ", raw).strip().casefold()

    if not key:
        return "Unknown"

    if key in _CANONICAL_TYPES:
        return _CANONICAL_TYPES[key]

    # Keep unknown types, but make their formatting consistent.
    words = key.split()
    return " ".join(
        _ACRONYMS.get(word, word.capitalize())
        for word in words
    )
