import pytest

from hcal_kb.crawler import CrawlRejected, validate_document


def test_validate_document_accepts_mkdocs_html():
    html = b"""
    <html>
      <head><title>Detector Operations</title></head>
      <body>
        <nav>Navigation</nav>
        <main><article><h1>Detector status</h1></article></main>
      </body>
    </html>
    """

    soup = validate_document(
        "https://docs.example.org/operations/",
        "text/html; charset=utf-8",
        html,
    )

    assert soup.title.get_text(strip=True) == "Detector Operations"


def test_validate_document_accepts_twiki_html():
    html = b"""
    <html>
      <head><title>HCAL Operations</title></head>
      <body><div id="patternMainContents">HCAL status</div></body>
    </html>
    """

    soup = validate_document(
        "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL",
        "text/html",
        html,
    )

    assert soup.title.get_text(strip=True) == "HCAL Operations"


def test_validate_document_rejects_password_form():
    html = b"""
    <html>
      <head><title>Documentation</title></head>
      <body><form><input type="password"></form></body>
    </html>
    """

    with pytest.raises(CrawlRejected):
        validate_document(
            "https://docs.example.org/",
            "text/html",
            html,
        )


def test_validate_document_rejects_non_html():
    with pytest.raises(CrawlRejected):
        validate_document(
            "https://docs.example.org/file",
            "application/pdf",
            b"%PDF",
        )
