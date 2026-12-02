"""Scoped, authenticated Twiki crawler using curl and ArcadeDB."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
import shutil

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup


REDIRECT_CODES = {301, 302, 303, 307, 308}


class CrawlRejected(RuntimeError):
    """A response or URL failed a crawl safety check."""


@dataclass(frozen=True)
class Source:
    name: str
    enabled: bool
    start_url: str
    allowed_hosts: tuple[str, ...]
    allowed_paths: tuple[str, ...]
    auth_hosts: tuple[str, ...] = ("auth.cern.ch",)


@dataclass
class CrawlSettings:
    cookie_file: Path
    data_dir: Path
    delay: float = 2.0
    timeout: int = 30
    max_pages: int = 100
    max_redirects: int = 12


def sql_literal(value: str) -> str:
    """Quote a string for ArcadeDB SQL."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def safe_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return (
            parts.scheme == "https"
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
            and parts.port in (None, 443)
        )
    except ValueError:
        return False


def in_scope(url: str, source: Source) -> bool:
    if not safe_url(url):
        return False

    parts = urlsplit(url)

    if parts.hostname not in source.allowed_hosts:
        return False

    # Reject encoded separators and traversal rather than trying
    # to reproduce server-specific URL normalization.
    path = parts.path
    if "%" in path or "\\" in path:
        return False

    if any(segment in {".", ".."} for segment in path.split("/")):
        return False

    return any(
        path == prefix.rstrip("/")
        or path.startswith(prefix.rstrip("/") + "/")
        for prefix in source.allowed_paths
    )


def allowed_hop(url: str, source: Source) -> bool:
    if not safe_url(url):
        return False

    host = urlsplit(url).hostname

    if host in source.auth_hosts:
        return True

    return in_scope(url, source)


def canonical_document_url(url: str) -> str:
    parts = urlsplit(url)

    # Twiki document links are identified by host and path.
    # Do not retain fragments or potentially sensitive queries.
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, "", "")
    )


@dataclass
class HttpResult:
    status: int
    content_type: str
    location: str | None
    body: bytes


class CurlTransport:
    """Curl transport with a private, mutable cookie jar."""

    def __init__(self, cookie_file: Path, timeout: int = 30):
        self.cookie_file = Path(cookie_file).expanduser()
        self.timeout = timeout

        if not self.cookie_file.is_file():
            raise FileNotFoundError(self.cookie_file)

        self._temp_dir = tempfile.TemporaryDirectory()
        self.cookie_jar = (
            Path(self._temp_dir.name) / "cookies.txt"
        )

        shutil.copyfile(self.cookie_file, self.cookie_jar)
        self.cookie_jar.chmod(0o600)

    def close(self) -> None:
        self._temp_dir.cleanup()

    def request(self, url: str) -> HttpResult:
        with tempfile.TemporaryDirectory() as temp_dir:
            body_file = Path(temp_dir) / "body"

            command = [
                "curl",
                "--silent",
                "--show-error",
                "--proto", "=https",
                "--max-time", str(self.timeout),
                "--cookie", str(self.cookie_jar),
                "--cookie-jar", str(self.cookie_jar),
                "--output", str(body_file),
                "--write-out", "%{http_code}",
                "--dump-header", "-",
                url,
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                check=True,
                timeout=self.timeout + 5,
            )

            output = result.stdout.decode("iso-8859-1")
            status = int(output[-3:])
            headers = output[:-3]

            blocks = [
                block
                for block in headers.replace(
                    "\r\n", "\n"
                ).split("\n\n")
                if block.startswith("HTTP/")
            ]

            fields = {}

            if blocks:
                for line in blocks[-1].splitlines()[1:]:
                    if ":" in line:
                        key, value = line.split(":", 1)
                        fields[key.lower()] = value.strip()

            return HttpResult(
                status=status,
                content_type=fields.get("content-type", ""),
                location=fields.get("location"),
                body=body_file.read_bytes(),
            )


def fetch_document(
    url: str,
    source: Source,
    transport: CurlTransport,
    max_redirects: int,
    delay: float,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, bytes]:
    """Follow only explicitly permitted redirect destinations."""

    if not in_scope(url, source):
        raise CrawlRejected("Start URL is outside source scope")

    current = url

    for hop in range(max_redirects + 1):
        if not allowed_hop(current, source):
            raise CrawlRejected("Redirect outside allowed scope")

        response = transport.request(current)

        if response.status in REDIRECT_CODES:
            if not response.location:
                raise CrawlRejected("Redirect has no Location")

            if hop == max_redirects:
                raise CrawlRejected("Too many redirects")

            destination = urljoin(current, response.location)

            if not allowed_hop(destination, source):
                raise CrawlRejected("Redirect outside allowed scope")

            current = destination
            sleep(delay)
            continue

        if response.status != 200:
            raise CrawlRejected(
                f"Unexpected HTTP status {response.status}"
            )

        # Authentication pages are never documents.
        if not in_scope(current, source):
            raise CrawlRejected(
                "Authentication did not return a document"
            )

        if "text/html" not in response.content_type.lower():
            raise CrawlRejected("Response is not HTML")

        # soup = BeautifulSoup(response.body, "html.parser")
        soup = validate_document(
            current,
            response.content_type,
            response.body,
        )

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else ""
        )

        if not title:
            raise CrawlRejected("Document has no title")

        lowered = title.lower()

        if any(
            marker in lowered
            for marker in ("sign in", "login", "log in")
        ):
            raise CrawlRejected("Authentication page rejected")

        if soup.select_one('input[type="password"]'):
            raise CrawlRejected("Password form rejected")

        return canonical_document_url(current), response.body

    raise CrawlRejected("Too many redirects")


def extract_links(
    body: bytes,
    document_url: str,
    source: Source,
) -> set[str]:
    soup = BeautifulSoup(body, "html.parser")
    links = set()

    for anchor in soup.find_all("a", href=True):
        candidate = urljoin(document_url, anchor["href"])

        if in_scope(candidate, source):
            links.add(canonical_document_url(candidate))

    return links


class CrawlManifest:
    """ArcadeDB-backed crawl state."""

    def __init__(self, db):
        self.db = db

    def initialize(self) -> None:
        self.db.command(
            "CREATE VERTEX TYPE CrawlManifest IF NOT EXISTS"
        )
        self.db.command(
            "CREATE PROPERTY CrawlManifest.url "
            "IF NOT EXISTS STRING"
        )
        self.db.command(
            "CREATE INDEX IF NOT EXISTS "
            "ON CrawlManifest (url) UNIQUE"
        )

    def get(self, url: str) -> dict | None:
        rows = self.db.query(
            "SELECT FROM CrawlManifest WHERE url = "
            + sql_literal(url)
        )
        return rows[0] if rows else None

    def save(
        self,
        url: str,
        status: str,
        raw_path: str = "",
        error: str = "",
    ) -> None:
        now = time.time()

        self.db.command(
            "UPDATE CrawlManifest CONTENT {"
            f"'url': {sql_literal(url)}, "
            f"'status': {sql_literal(status)}, "
            f"'raw_path': {sql_literal(raw_path)}, "
            f"'error': {sql_literal(error)}, "
            f"'updated_at': {now}"
            "} UPSERT WHERE url = "
            + sql_literal(url)
        )

    def list_successful(self):
        return self.db.query(
            "SELECT url, raw_path FROM CrawlManifest "
            "WHERE status = 'success'"
        )


def store_document(
    data_dir: Path,
    url: str,
    body: bytes,
) -> Path:
    """Atomically store the original response bytes."""

    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    name = hashlib.sha256(url.encode("utf-8")).hexdigest()
    destination = raw_dir / f"{name}.html"

    fd, temporary = tempfile.mkstemp(dir=raw_dir)

    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)

        os.replace(temporary, destination)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    return destination


def validate_document(
    url: str,
    content_type: str,
    body: bytes,
) -> BeautifulSoup:
    """Validate that a response is an actual Twiki document."""

    if not safe_url(url):
        raise CrawlRejected("Invalid document URL")

    hostname = urlsplit(url).hostname

    if hostname != "twiki.cern.ch":
        raise CrawlRejected("Document is not hosted on Twiki")

    if "text/html" not in content_type.lower():
        raise CrawlRejected("Response is not HTML")

    soup = BeautifulSoup(body, "html.parser")

    title = (
        soup.title.get_text(" ", strip=True)
        if soup.title
        else ""
    )

    if not title:
        raise CrawlRejected("Document has no title")

    title_lower = title.lower()

    rejected_titles = (
        "sign in",
        "log in",
        "login",
        "authentication",
        "access denied",
        "unauthorized",
    )

    if any(marker in title_lower for marker in rejected_titles):
        raise CrawlRejected("Authentication or error page rejected")

    # Reject password forms.
    if soup.select('input[type="password"]'):
        raise CrawlRejected("Password form rejected")

    # Reject common CERN/Keycloak authentication form markers.
    auth_selectors = (
        "#kc-form-login",
        ".login-actions",
        "form#kc-form-login",
    )

    if any(soup.select_one(selector) for selector in auth_selectors):
        raise CrawlRejected("Keycloak authentication page rejected")

    # Reject forms that submit to the CERN authentication service.
    for form in soup.find_all("form", action=True):
        action = urljoin(url, form["action"])

        if urlsplit(action).hostname == "auth.cern.ch":
            raise CrawlRejected(
                "Authentication form rejected"
            )

    # Reject common authentication-related page metadata.
    for meta in soup.find_all("meta"):
        if meta.get("http-equiv", "").lower() == "refresh":
            raise CrawlRejected("Unexpected meta refresh")

    # # A Twiki document should have a recognizable Twiki content
    # # container. This is a useful additional safeguard.
    # twiki_content = soup.select_one(
    #     "#patternMainContents, #patternTopic, #topic"
    # )

    # if twiki_content is None:
    #     raise CrawlRejected("Twiki content container not found")

    return soup


def crawl_source(
    source: Source,
    settings: CrawlSettings,
    manifest: CrawlManifest,
    transport: CurlTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    if not source.enabled:
        return 0

    if not in_scope(source.start_url, source):
        raise CrawlRejected("Invalid source start URL")

    transport = transport or CurlTransport(
        settings.cookie_file,
        settings.timeout,
    )

    queue = deque([canonical_document_url(source.start_url)])
    seen = set()
    completed = 0

    while queue and len(seen) < settings.max_pages:
        url = queue.popleft()

        if url in seen:
            continue

        seen.add(url)

        try:
            final_url, body = fetch_document(
                url,
                source,
                transport,
                settings.max_redirects,
                settings.delay,
                sleep,
            )

            path = store_document(
                settings.data_dir,
                final_url,
                body,
            )

            manifest.save(
                final_url,
                "success",
                raw_path=str(path),
            )

            completed += 1

            for link in sorted(
                extract_links(body, final_url, source)
            ):
                if link not in seen:
                    queue.append(link)

        except (
            CrawlRejected,
            OSError,
            subprocess.SubprocessError,
        ) as exc:
            print(
                f"[crawl] source={source.name} "
                f"path={urlsplit(url).path} "
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )

            # Do not store response bodies or sensitive URLs
            # from failed authentication flows.
            manifest.save(
                url,
                "failed",
                error=type(exc).__name__,
            )

        sleep(settings.delay)

    return completed
