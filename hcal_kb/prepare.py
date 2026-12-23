"""Prepare successfully crawled Twiki HTML for indexing."""

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup

from hcal_kb.crawler import CrawlRejected, validate_document

LOGGER = logging.getLogger(__name__)


def successful_crawl_records(database):
    """Return manifest records for successful crawls."""
    return database.query(
        "SELECT url, raw_path FROM CrawlManifest "
        "WHERE status = 'success'"
    )


def flatten_tables(content):
    """Turn each data table into one line of text per row.

    Returns a line per table with its nearest heading and number of rows.
    Tables without column names, or containing tables, are layout: skip them.
    """
    counts = []

    for table in content.select("table:has(th):not(:has(table))"):
        rows = [
            [cell.get_text(" ", strip=True) for cell in row(["th", "td"])]
            for row in table("tr")
        ]
        total = sum(1 for row in table("tr") if row.find("td"))
        heading = table.find_previous(re.compile(r"^h[1-6]$"))
        name = heading.get_text(" ", strip=True) if heading else "Table"
        name = name.rstrip(" ¶")  # MkDocs adds a link to each heading

        counts.append(f"{name}: {total} table rows")
        table.replace_with(
            "\n" + "\n".join(" | ".join(row) for row in rows) + "\n"
        )

    return counts


def extract_html_text(url, body, content_selector=None):
    """Extract readable text from a generic HTML documentation page."""
    soup = validate_document(url, "text/html", body)

    title = soup.title.get_text(" ", strip=True)

    content = None
    if content_selector:
        content = soup.select_one(content_selector)

    if content is None:
        content = soup.select_one(
            "#patternMainContents, "
            "#patternTopic, "
            "#topic, "
            ".twikiTopic, "
            "article, "
            "main, "
            "[role='main']"
        )

    if content is None:
        content = soup.body

    if content is None:
        raise CrawlRejected("HTML document has no body")

    # Remove common navigation, layout, and non-content elements.
    for element in content.select(
        "script, style, noscript, form, "
        "nav, header, footer, aside, "
        ".sidebar, .navigation, .navbar, "
        ".breadcrumb, .breadcrumbs, "
        ".toc, .table-of-contents"
    ):
        element.decompose()

    # Put the row counts first, next to the title, so they are found easily.
    counts = flatten_tables(content)
    text = "\n".join([*counts, content.get_text("\n", strip=True)])
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text:
        raise CrawlRejected("HTML page contains no readable text")

    return title, text


def _write_json_atomic(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prepare_documents(settings, database):
    """Convert successful raw crawl records into processed JSON files.

    Returns the number of documents prepared. Invalid or missing raw files
    are logged and skipped; their contents are never indexed.
    """
    raw_root = (Path(settings.data_dir) / "raw").resolve()
    processed_root = Path(settings.data_dir) / "processed"
    processed_root.mkdir(parents=True, exist_ok=True)

    records = successful_crawl_records(database)
    prepared = 0

    for record in records:
        url = str(record.get("url", "")).strip()
        raw_path_value = str(record.get("raw_path", "")).strip()

        if not url or not raw_path_value:
            LOGGER.warning("Skipping manifest record with missing URL/path")
            continue

        raw_path = Path(raw_path_value).resolve()
        try:
            raw_path.relative_to(raw_root)
        except ValueError:
            LOGGER.warning("Skipping raw path outside data/raw: %s", raw_path)
            continue

        if not raw_path.is_file():
            LOGGER.warning("Raw crawl file is missing: %s", raw_path)
            continue

        try:
            body = raw_path.read_bytes()
            title, text = extract_html_text(url, body)
        except (OSError, CrawlRejected, UnicodeError) as exc:
            LOGGER.warning("Could not prepare %s: %s", url, exc)
            continue

        content_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()
        document_id = hashlib.sha256(url.encode("utf-8")).hexdigest()

        document = {
            "url": url,
            "title": title,
            "content_hash": content_hash,
            "text": text,
        }
        _write_json_atomic(
            processed_root / (document_id + ".json"),
            document,
        )
        prepared += 1
        LOGGER.info("Prepared %s", url)

    return prepared
