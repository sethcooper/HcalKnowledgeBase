import pytest

from hcal_kb.entity_types import normalize_entity_type


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hostname", "Hostname"),
        ("Hostname", "Hostname"),
        (" HOSTNAME ", "Hostname"),
        ("dns_alias", "DNS Alias"),
        ("dns-alias", "DNS Alias"),
        ("DNS Alias", "DNS Alias"),
        ("hostname_pattern", "Hostname Pattern"),
        ("hostname-pattern", "Hostname Pattern"),
        ("Hostname Pattern", "Hostname Pattern"),
        ("software", "Software"),
        ("Software", "Software"),
        ("configuration_file", "Configuration File"),
        ("SSH Host", "SSH Host"),
        ("ssh_host", "SSH Host"),
        ("", "Unknown"),
        (None, "Unknown"),
    ],
)
def test_normalize_entity_type(raw, expected):
    assert normalize_entity_type(raw) == expected


def test_normalize_entity_type_does_not_merge_different_concepts():
    assert normalize_entity_type("Hostname") != normalize_entity_type(
        "DNS Alias"
    )
    assert normalize_entity_type("Script") != normalize_entity_type(
        "Software"
    )
    assert normalize_entity_type("Alarm") != normalize_entity_type(
        "Alarm Rule"
    )
