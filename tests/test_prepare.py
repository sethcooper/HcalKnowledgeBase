import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hcal_kb.crawler import CrawlRejected
from hcal_kb.prepare import (
    extract_html_text,
    prepare_documents,
)


def twiki_html(title="HCAL Operations", text="Detector status\nAll systems nominal"):
    return (
        "<html><head><title>{}</title></head>"
        "<body><div id='patternMainContents'><h1>{}</h1>"
        "<p>{}</p></div></body></html>"
    ).format(title, title, text).encode("utf-8")


def test_extract_twiki_text():
    title, text = extract_html_text(
        "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL",
        twiki_html(),
    )

    assert title == "HCAL Operations"
    assert "Detector status" in text
    assert "All systems nominal" in text


def test_extract_twiki_text_rejects_login_page():
    html = (
        "<html><head><title>Sign in</title></head>"
        "<body><div id='patternMainContents'>Please log in</div></body>"
        "</html>"
    ).encode("utf-8")

    with pytest.raises(CrawlRejected):
        extract_html_text(
            "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL",
            html,
        )


def test_prepare_documents_writes_processed_json(tmp_path):
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)

    url = "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL"
    raw_path = raw_dir / "source.html"
    raw_path.write_bytes(twiki_html())

    class FakeDatabase:
        def query(self, sql):
            assert "status = 'success'" in sql
            return [{"url": url, "raw_path": str(raw_path)}]

    settings = SimpleNamespace(data_dir=data_dir)

    count = prepare_documents(settings, FakeDatabase())

    assert count == 1

    document_id = hashlib.sha256(url.encode("utf-8")).hexdigest()
    output_path = data_dir / "processed" / (document_id + ".json")
    assert output_path.is_file()

    document = json.loads(output_path.read_text(encoding="utf-8"))
    assert document["url"] == url
    assert document["title"] == "HCAL Operations"
    assert document["text"]
    assert document["content_hash"] == hashlib.sha256(
        document["text"].encode("utf-8")
    ).hexdigest()


def test_prepare_documents_skips_raw_path_outside_raw_directory(tmp_path):
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)

    outside_path = tmp_path / "outside.html"
    outside_path.write_bytes(twiki_html())

    class FakeDatabase:
        def query(self, sql):
            return [{
                "url": "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL",
                "raw_path": str(outside_path),
            }]

    settings = SimpleNamespace(data_dir=data_dir)

    assert prepare_documents(settings, FakeDatabase()) == 0
    assert list((data_dir / "processed").glob("*.json")) == []




def test_extract_html_text_from_mkdocs():
    html = b"""
    <html>
      <head><title>Detector Operations</title></head>
      <body>
        <nav>Site navigation</nav>
        <main>
          <article>
            <h1>Detector status</h1>
            <p>All systems nominal.</p>
          </article>
        </main>
        <footer>Site footer</footer>
      </body>
    </html>
    """

    title, text = extract_html_text(
        "https://docs.example.org/operations/",
        html,
    )

    assert title == "Detector Operations"
    assert "Detector status" in text
    assert "All systems nominal." in text
    assert "Site navigation" not in text
    assert "Site footer" not in text


def test_extract_html_text_supports_custom_selector():
    html = b"""
    <html>
      <head><title>Operations</title></head>
      <body>
        <div id="documentation">
          <p>Important operational instructions.</p>
        </div>
        <div id="unrelated">Unrelated content</div>
      </body>
    </html>
    """

    title, text = extract_html_text(
        "https://docs.example.org/operations/",
        html,
        content_selector="#documentation",
    )

    assert "Important operational instructions." in text
    assert "Unrelated content" not in text
