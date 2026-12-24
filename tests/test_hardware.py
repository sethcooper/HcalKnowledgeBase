import json
from types import SimpleNamespace

import pytest

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.hardware import (
    apply,
    build,
    check,
    check_single,
    common,
    convert,
    depends_on,
    find,
    find_links,
    find_names,
    history,
    preview,
    propose,
    read_file,
    read_rows,
    read_tables,
    write_links,
)
from tests.test_temporal_integration import server, settings  # noqa: F401


# Invented values in the layout of the two real pages. In the first table a
# blank cell means "as above"; in the second it means "none".
LINKS = """HBHE: 6 table rows
Phi | iPhi | iEta | iEta Side | Name | uHTR Crate | uHTR slot | uHTR FED | \
CTP7 Crate | CTP7 Slot | CTP7 FED
0 | 71-2 | 01-02 | + | Pos_00 | 30 | 10 | 1148 | 3 (S2E10-33) | 8 | 1356
|  | 03-04 |  | Pos_01 |  | 10 |  |  |  |
|  | 11-12 |  | Pos_05 |  | 11 |  |  |  |
|  |  |  |  |  |  |  |  |  |
0 | 71-2 | 01-02 | - | Neg_00 | 30 | 4 | 1116 | 3 (S2E10-33) | 8 | 1356
|  | 11-12 |  | Neg_05 |  | 5 | 1117 |  |  |
Text after the table"""
CRATES = """Crate/FED mapping: 2 table rows
machine | crate | partition | FED (left) | FED (center) | FED (right) | rack
host-1 | 30 | HBHEc/3 | 1116 | 1117 | 1148 | S2F03
host-2 | 22 | HF/1 | 1118 |  | 1119 | S2F04"""

LINK_ANSWER = {
    "fill_down": True,
    "reason": "Blank cells repeat the row above.",
    "components": {
        "link": {
            "role": "trigger link", "type": "trigger link",
            "name": "trigger link {Name} iPhi {iPhi}",
            "attributes": {
                "trigger_iphi": "iPhi", "trigger_ieta": "iEta",
                "trigger_side": "iEta Side",
            },
        },
        "board": {
            "role": "readout board", "type": "uHTR",
            "name": "uHTR {uHTR Crate}/{uHTR slot}",
        },
        "crate": {
            "role": "crate", "type": "uTCA",
            "name": "HCAL crate {uHTR Crate|number}",
        },
        "fed": {
            "role": "FED", "type": "FED", "name": "FED {uHTR FED|number}",
        },
        "ctp7": {
            "role": "trigger board", "type": "CTP7",
            "name": "CTP7 {CTP7 Crate|number}/{CTP7 Slot}",
        },
    },
    "connections": [
        ["board", "SENDS_DATA_TO", "link"],
        ["link", "SENDS_DATA_TO", "ctp7"],
        ["board", "IN", "crate"],
        ["board", "READ_OUT_BY", "fed"],
    ],
}
FEDS = {
    name: {"role": "FED", "type": "FED", "name": "FED {FED (%s)}" % name}
    for name in ("left", "center", "right")
}
CRATE_ANSWER = {
    "fill_down": False,
    "reason": "A crate can have two FEDs.",
    "components": {
        "crate": {
            "role": "crate", "type": "uTCA", "name": "HCAL crate {crate}",
        },
        "daq": {"role": "DAQ card", "type": "AMC13", "name": "AMC13 {crate}"},
        "rack": {"role": "rack", "type": "rack", "name": "rack {rack}"},
        **FEDS,
    },
    "connections": [
        ["daq", "IN", "crate"],
        ["crate", "IN", "rack"],
        *([name, "PRODUCED_BY", "daq"] for name in FEDS),
    ],
}


def _llm(answer):
    """Return a stand-in LLM client that records what it was asked."""
    text = answer if isinstance(answer, str) else json.dumps(answer)
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return reply

    completions = SimpleNamespace(create=create)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions), calls=calls
    )


def _propose(text, answer, **kwargs):
    document = {"url": f"https://docs.example/{len(text)}", "title": "Map",
                "text": text}
    table = read_tables(text)[0]
    return propose(_llm(answer), "model", document, table, **kwargs), table


def test_read_tables_finds_each_table_and_no_text():
    tables = read_tables(f"Intro\n{LINKS}\n{CRATES}\nThe end")

    assert [len(table) for table in tables] == [7, 3]
    assert tables[1][0][3] == "FED (left)"


def test_blank_cells_repeat_the_row_above_only_within_a_group():
    rows = read_rows(read_tables(LINKS)[0], fill_down=True)

    assert len(rows) == 5
    assert (rows[2]["iPhi"], rows[2]["uHTR slot"]) == ("71-2", "11")
    assert (rows[4]["iEta Side"], rows[4]["uHTR FED"]) == ("-", "1117")


def test_read_file(tmp_path):
    path = tmp_path / "map.txt"
    path.write_text("#Eta\tRBX\tBV\n10\tHBP01\t-999\n\n9  HBP01  7\n")

    assert read_file(path) == [
        ["Eta", "RBX", "BV"], ["10", "HBP01", ""], ["9", "HBP01", "7"],
    ]

    path.write_text("Eta RBX\n10\n")
    with pytest.raises(ValueError, match="line 2: 1 values for 2 columns"):
        read_file(path)


def test_group_without_a_value_is_an_error():
    table = [["a", "b"], ["1", "2"], ["", ""], ["3", ""]]

    with pytest.raises(ValueError, match="nothing above to fill b"):
        read_rows(table, fill_down=True)


@pytest.mark.parametrize("name, text, expected", [
    ("ieta", "11-12", [11, 12]),
    ("ieta", "01-02", [1, 2]),
    ("trigger_iphi", "71-2", [71, 72, 1, 2]),
    ("iphi", "7", [7]),
    ("side", "+", "+"),
    ("ieta", "12-11", "12-11"),
])
def test_convert(name, text, expected):
    assert convert(name, text) == expected


def test_proposal_is_not_approved_and_keeps_its_evidence():
    client = _llm(CRATE_ANSWER)
    table = read_tables(CRATES)[0]
    entry = propose(
        client, "model", {"url": "u", "title": "t", "text": CRATES}, table,
        ["Each crate has one AMC13."],
    )

    assert entry["approved"] is False
    assert entry["page"] == "u"
    assert entry["facts"] == ["Each crate has one AMC13."]
    question = client.calls[0]["messages"][1]["content"]
    assert "Each crate has one AMC13." in question
    assert "host-2" in question


def test_attributes_are_cleaned():
    answer = json.loads(json.dumps(CRATE_ANSWER))
    answer["components"]["crate"]["attributes"] = {
        "Host name": "{machine}", "rack": "rack",
    }
    entry, table = _propose(CRATES, answer)

    crate = apply(entry, table)[0]["HCAL crate 30"]
    assert (crate["host_name"], crate["rack"]) == ("host-1", "S2F03")


def test_components_of_other_pages_are_given_to_the_llm():
    client = _llm(CRATE_ANSWER)
    propose(
        client, "model", {"url": "u", "title": "t", "text": CRATES},
        read_tables(CRATES)[0], known=["crate, type uTCA: HCAL crate {x}"],
    )

    question = client.calls[0]["messages"][1]["content"]
    assert "crate, type uTCA: HCAL crate {x}" in question


def test_a_blank_that_means_none_creates_nothing():
    entry, table = _propose(CRATES, CRATE_ANSWER)
    nodes, edges = apply(entry, table)

    assert ("FED 1119", "PRODUCED_BY", "AMC13 22") in edges
    assert sum(node["role"] == "FED" for node in nodes.values()) == 5


@pytest.mark.parametrize("change, message", [
    (lambda a: a.pop("components"), "left out components"),
    (lambda a: a["components"]["fed"].update(name="FED {FED id}"),
     "unknown columns"),
    (lambda a: a["components"]["fed"].update(name="FED"), "uses no column"),
    (lambda a: a["components"]["fed"].update(role="thing"), "unknown role"),
    (lambda a: a["components"]["fed"].update(attributes={"era": "Name"}),
     "not allowed"),
    (lambda a: a["connections"].append(["board", "LIKES", "fed"]),
     "unknown relation"),
    (lambda a: a["connections"].append(["board", "IN", "rack"]),
     "needs a component rack"),
    (lambda a: a["connections"].append(["board", "IN"]), "not valid"),
    (lambda a: a["components"].update(fed="FED {uHTR FED}"), "LLM proposed"),
])
def test_unusable_proposal_is_refused(change, message):
    answer = json.loads(json.dumps(LINK_ANSWER))
    change(answer)

    with pytest.raises(ValueError, match=message):
        _propose(LINKS, answer)


@pytest.mark.parametrize("answer", ["I cannot do that.", "{not json}", "[]"])
def test_reply_without_a_description_is_refused(answer):
    with pytest.raises(ValueError):
        _propose(LINKS, answer)


def test_wrong_meaning_of_blank_cells_is_noticed():
    # The crate table has a crate without a center FED in its last row. Filled
    # from above, FED 1117 would have two DAQ cards.
    entry, table = _propose(CRATES, {**CRATE_ANSWER, "fill_down": True})
    _, edges = apply(entry, table)

    with pytest.raises(ValueError, match="FED 1117 is PRODUCED_BY both"):
        check_single(edges)


FEC_CRATES = CRATES + """
host-2 | 40 | HBHE FEC |  |  |  | S2F05
host-2 | 19 | server |  |  |  | S2F06
host-2 | 41 | special |  | 700 |  | S2F06"""


def _fec_entry():
    entry, table = _propose(FEC_CRATES, CRATE_ANSWER)
    components = entry["components"]
    entry["skip"] = {"partition": ["server"]}
    components["daq"]["skip"] = {"partition": ["HBHE FEC"]}
    components["clock"] = {
        "role": "clock and control card", "type": "AMC13",
        "name": "AMC13 {crate}", "only": {"partition": ["HBHE FEC"]},
    }
    entry["connections"].append(["clock", "IN", "crate"])
    return entry, table


def test_rows_can_be_skipped_and_components_limited():
    nodes, edges = apply(*_fec_entry())

    assert "HCAL crate 19" not in nodes and "rack S2F06" in nodes
    assert nodes["AMC13 40"]["role"] == "clock and control card"
    assert nodes["AMC13 30"]["role"] == "DAQ card"
    assert ("AMC13 40", "IN", "HCAL crate 40") in edges
    # A crate can have a center FED only.
    assert ("FED 700", "PRODUCED_BY", "AMC13 41") in edges


def test_one_wrong_row_can_be_skipped():
    entry, _ = _propose(CRATES, CRATE_ANSWER)
    # As in the real LMAP file: one row disagrees with the others.
    table = [
        entry["columns"], ["h", "30", "p", "1116", "", "", "r"],
        ["h", "30", "p", "1116", "", "", "wrong"],
    ]
    with pytest.raises(ValueError, match="HCAL crate 30 is IN both"):
        check_single(apply(entry, table)[1])

    entry["skip"] = {"crate": [30], "rack": ["wrong"]}
    check_single(apply(entry, table)[1])

    # A value that exists, but not together with the other one.
    entry["skip"] = {"machine": ["h"], "rack": ["r2"]}
    with pytest.raises(ValueError, match="no row has rack r2"):
        apply(entry, table)
    table.append(["h2", "31", "p2", "1117", "", "", "r3"])
    entry["skip"] = {"machine": ["h2"], "rack": ["wrong"]}
    with pytest.raises(ValueError, match="no row matches"):
        apply(entry, table)


def test_all_contradictions_are_listed():
    edges = {(f"uHTR 1/{n}", "READ_OUT_BY", f"FED {f}")
             for n in range(25) for f in (1, 2)}

    with pytest.raises(ValueError) as error:
        check_single(edges)
    assert len(str(error.value).splitlines()) == 21
    assert str(error.value).endswith("and 5 more")


def test_misspelled_value_is_noticed():
    entry, table = _fec_entry()
    entry["skip"] = {"partition": ["servr"]}

    with pytest.raises(ValueError, match="no row has partition servr"):
        apply(entry, table)


def test_preview_shows_rows_that_would_be_lost():
    entry, table = _propose(LINKS, LINK_ANSWER)
    assert preview(entry, [table])["board"] == (
        "4 found, such as uHTR 30/10, uHTR 30/11; 0 of 5 rows blank"
    )

    entry["fill_down"] = False
    assert preview(entry, [table])["board"].endswith("3 of 5 rows blank")


def test_preview_shows_a_contradiction():
    entry, table = _propose(CRATES, {**CRATE_ANSWER, "fill_down": True})

    assert "FED 1117" in preview(entry, [table])["PROBLEM"]


@pytest.mark.parametrize("text, names", [
    ("FED 1126 was stuck", ["FED 1126"]),
    ("FEDs 1116, 1117 and 1148", ["FED 1116", "FED 1117", "FED 1148"]),
    ("fed id: 1126.", ["FED 1126"]),
    ("uHTR in crate 37, slot 7", ["uHTR 37/7"]),
    ("Crate 37 (slot 07)", ["uHTR 37/7"]),
    ("the uTCA crate 30 lost clock", ["HCAL crate 30"]),
    ("HV crate 2 and CTP7 crate 3", []),
    ("UHTR-8B10B_BAD_DATA_RATE@HF.CR22-SL09-Fib19 alarm",
     ["uHTR 22/9", "uHTR 22/9 fiber 19"]),
    ("RATE@HBHE.CR34 , RATE@HBHE.CR*-SL*-Fib*", ["HCAL crate 34"]),
    ("RATE@HBHE.CR35-SL*", ["HCAL crate 35"]),
    ("target=hcal-uhtr-31-01:50001", ["uHTR 31/1"]),
    ("Clock issues in uHTR 34:5", ["uHTR 34/5"]),
    ("the note on the uHTR 206", []),
    ("HBM03 and HO1P02 lost", ["HBM03", "HO1P02"]),
    ("HBP4-RM2 off", ["HBP04", "HBP04 RM2"]),
    ("HEP100 or SHBP04", []),
    ("crate 1126, federal 1126, FED\n1126 | 3", []),
])
def test_find_names(text, names):
    assert sorted(find_names(text)) == names


@pytest.fixture
def database(server, settings):  # noqa: F811
    return ArcadeDB(settings)


def _build(database, links=LINKS, crates=CRATES):
    first, first_table = _propose(links, LINK_ANSWER)
    second, second_table = _propose(crates, CRATE_ANSWER)
    return build(database, [first, second], [first_table, second_table])


def test_graph_joins_two_pages(database):
    _build(database)
    _build(database)  # a second build changes nothing

    assert database.query("SELECT count(*) AS n FROM Hardware")[0]["n"] == 21
    link = find(database, [
        "trigger_iphi=1", "trigger_ieta=12", "trigger_side=-",
    ])
    assert [row["name"] for row in link] == ["trigger link Neg_05 iPhi 71-2"]

    path = depends_on(database, link[0]["name"])
    # The board and the CTP7 come from one page; card and rack from the other.
    assert {"uHTR 30/5", "CTP7 3/8", "FED 1117", "HCAL crate 30", "AMC13 30",
            "rack S2F03"} < set(path)
    assert "FED 1116" not in path and "uHTR 30/4" not in path

    shared = [name for _, name in common(
        database, ["uHTR 30/4", "uHTR 30/10"]
    )]
    assert "AMC13 30" in shared and "FED 1116" not in shared
    assert find(database, ["fed 1117"])[0]["name"] == "FED 1117"
    edge = database.query(
        "SELECT source_url FROM PRODUCED_BY WHERE out.name = 'FED 1117'"
    )
    assert edge[0]["source_url"] == f"https://docs.example/{len(CRATES)}"


def test_check_reports_pages_that_disagree(database):
    _build(database)
    confirmed, problems, unconfirmed = check(database)
    assert sorted(confirmed) == [
        "uHTR 30/10", "uHTR 30/11", "uHTR 30/4", "uHTR 30/5",
    ]
    assert problems == [] and unconfirmed == ["CTP7 3/8"]

    # Now the crate page has FED 1117 in the other crate.
    _build(database, crates=CRATES.replace("1117", "").replace(
        "1118 | ", "1118 | 1117"
    ))
    assert check(database)[1] == [
        "uHTR 30/5 is in HCAL crate 30, but its FED 1117 is produced in "
        "HCAL crate 22"
    ]


def test_contradiction_leaves_the_previous_graph(database):
    _build(database)

    with pytest.raises(ValueError, match="uHTR 30/10 is READ_OUT_BY both"):
        _build(database, links=LINKS.replace(
            "Pos_01 |  | 10 |  |", "Pos_01 |  | 10 | 1116 |"
        ))
    assert database.query("SELECT count(*) AS n FROM Hardware")[0]["n"] == 21


def test_failed_transaction_changes_nothing(database):
    _build(database)

    with pytest.raises(RuntimeError):
        database.transaction(
            ["DELETE FROM Hardware", "INSERT INTO Missing"], batch_size=1
        )
    assert database.query("SELECT count(*) AS n FROM Hardware")[0]["n"] == 21


def test_unknown_component(database):
    _build(database)

    with pytest.raises(ValueError, match="unknown component: uHTR 9/9"):
        depends_on(database, "uHTR 9/9")


def _add_passage(database, text, date=None):
    rid = database.command(
        f"CREATE VERTEX Document SET url = '{text}'"
    )
    database.insert_chunk(
        rid["result"][0]["@rid"], text, text, [0.1, 0.2], "u"
    )
    if date:
        chunk = database.get_chunk_rid(text)
        database.set_chunk_incident_date(chunk, date)


def test_history_finds_incidents_on_what_a_component_depends_on(database):
    database.init_schema(2)
    _build(database)
    _add_passage(database, "Crate 30 lost its clock", "2025-03-01")
    _add_passage(database, "FED 1148 was stuck", "2024-05-01")
    _add_passage(database, "FED 1148 was stuck again", "2025-05-01")
    _add_passage(database, "FED 1116 was stuck", "2025-06-01")
    _add_passage(database, "Reset crate 30 slot 10 like this")
    _add_passage(database, "FED 700 and uHTR at 30/10")

    links, missing, unread = find_links(database)
    assert len(links) == 5
    assert missing == {"FED 700": 1}
    assert unread == {"uHTR at N/N": 1}

    write_links(database, links)
    write_links(database, links)  # does not add them twice
    assert [
        (row["name"], row["incident_date"])
        for row in history(database, "uHTR 30/10")
    ] == [
        ("uHTR 30/10", None),
        ("FED 1148", "2025-05-01"),
        ("FED 1148", "2024-05-01"),
        ("HCAL crate 30", "2025-03-01"),
    ]


def test_history_goes_from_a_front_end_box_to_an_alarm(database):
    columns = ["Eta", "RBX", "RM", "Crate", "uHTR", "uHTR_FI"]
    entry = {
        "page": "lmap", "era": "Run 3", "columns": columns,
        "fill_down": False,
        "components": {
            "channel": {"role": "channel", "type": "HB",
                        "name": "HB ieta {Eta}"},
            "module": {"role": "front-end module", "type": "RM",
                       "name": "{RBX} RM{RM}"},
            "box": {"role": "front-end box", "type": "RBX",
                    "name": "{RBX}"},
            "fiber": {"role": "fiber", "type": "fiber",
                      "name": "uHTR {Crate}/{uHTR} fiber {uHTR_FI}"},
            "uhtr": {"role": "readout board", "type": "uHTR",
                     "name": "uHTR {Crate}/{uHTR}"},
        },
        "connections": [
            ["channel", "IN", "module"], ["module", "IN", "box"],
            ["box", "SENDS_DATA_TO", "module"],
            ["channel", "SENDS_DATA_TO", "fiber"],
            ["module", "SENDS_DATA_TO", "fiber"],
            ["fiber", "SENDS_DATA_TO", "uhtr"],
        ],
    }
    database.init_schema(2)
    build(database, [entry], [[
        columns, ["1", "HBP01", "1", "30", "10", "0"],
        ["2", "HBP02", "1", "30", "10", "5"],
    ]])
    _add_passage(database, "ALARM@HBHE.CR30-SL10-Fib5", "2025-01-01")
    _add_passage(database, "HBP01 lost power", "2025-02-01")
    write_links(database, find_links(database)[0])

    assert depends_on(database, "HB ieta 2").keys() == {
        "HB ieta 2", "HBP02 RM1", "HBP02", "uHTR 30/10 fiber 5",
        "uHTR 30/10",
    }
    # The alarm is on the fiber of HBP02 and names no box.
    assert [row["name"] for row in history(database, "HBP02")] == [
        "uHTR 30/10 fiber 5",
    ]
    # HBP01 sends data to the same board, so the alarm is listed there too.
    assert [row["name"] for row in history(database, "HBP01")] == [
        "HBP01", "uHTR 30/10",
    ]
