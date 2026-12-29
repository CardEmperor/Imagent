"""Find, download and read company reports."""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import re
import socket
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pypdfium2 as pdfium
import requests
from bs4 import BeautifulSoup

MAX_BYTES = 150 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


class ReportError(RuntimeError):
    pass


def _check_public(url: str) -> None:
    """URLs come from the model and from web pages, so keep them off the local network."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ReportError(f"not an http(s) URL: {url}")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, None)}
    except socket.gaierror:
        # Behind an outbound proxy, names may only resolve at the proxy.
        if parts.hostname == "localhost" or "." not in parts.hostname:
            raise ReportError(f"cannot resolve {parts.hostname}") from None
        return
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise ReportError(f"{parts.hostname} is not a public address")


def fetch(url: str, session: requests.Session | None = None) -> tuple[bytes, str, str]:
    """Return (body, content type, final URL), checking every redirect hop."""
    session = session or requests.Session()
    for _ in range(6):
        _check_public(url)
        try:
            with session.get(url, headers={"User-Agent": USER_AGENT}, timeout=(15, 120),
                             stream=True, allow_redirects=False) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers["Location"])
                    continue
                r.raise_for_status()
                body = bytearray()
                for chunk in r.iter_content(1 << 16):
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise ReportError(f"{url} is larger than {MAX_BYTES >> 20} MB")
                return bytes(body), r.headers.get("Content-Type", ""), url
        except requests.RequestException as e:
            raise ReportError(f"could not fetch {url}: {e}") from e
    raise ReportError(f"too many redirects: {url}")


def page_links(html: bytes, base_url: str) -> list[dict]:
    """Links on an investor-relations page, documents first."""
    soup = BeautifulSoup(html, "html.parser")
    seen, links = set(), []
    for a in soup.find_all("a", href=True):
        url = urljoin(base_url, a["href"].strip()).split("#")[0]
        if not url.startswith("http") or url in seen or url == base_url:
            continue
        seen.add(url)
        text = " ".join(a.get_text(" ").split()) or a.get("title", "")
        is_document = bool(re.search(r"\.(pdf|zip)($|\?)", url, re.I))
        links.append({"text": text[:120], "url": url, "document": is_document})
    return sorted(links, key=lambda link: not link["document"])


@dataclass
class Report:
    id: str
    url: str
    pages: list[str]
    is_pdf: bool = True

    def page(self, number: int) -> str:
        if not 1 <= number <= len(self.pages):
            raise ReportError(f"{self.id} has pages 1-{len(self.pages)}, not {number}")
        return self.pages[number - 1]

    def search(self, query: str, limit: int = 12) -> list[dict]:
        """Pages with the query as a heading first, then by words matched and frequency."""
        phrase = " ".join(query.lower().split())
        terms = sorted(set(re.findall(r"[a-z0-9]+", phrase)))
        if not terms:
            raise ReportError("the query has no searchable words")
        hits = []
        for number, text in enumerate(self.pages, start=1):
            low = " ".join(text.lower().split())
            counts = [low.count(t) for t in terms]
            matched = sum(c > 0 for c in counts)
            if not matched:
                continue
            exact = low.count(phrase)
            heading = any(_is_heading(" ".join(line.split()), phrase) for line in text.splitlines())
            # The statement itself holds more numbers than a note that repeats its title.
            numbers = len(re.findall(r"\d,\d{3}", text)) if heading else 0
            at = low.find(phrase) if exact else min(low.find(t) for t in terms if t in low)
            hits.append(((heading, numbers, exact > 0, matched, exact, sum(min(c, 10) for c in counts)), {
                "page": number,
                "heading": heading,
                "exact_phrase_hits": exact,
                "words_matched": f"{matched}/{len(terms)}",
                "snippet": low[max(at - 80, 0): at + 200],
            }))
        hits.sort(key=lambda h: h[0], reverse=True)
        return [h[1] for h in hits[:limit]]


def _pdf_bytes(body: bytes, url: str) -> bytes:
    if body[:4] == b"PK\x03\x04":  # NSE serves some annual reports zipped
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            pdfs = [i for i in z.infolist() if i.filename.lower().endswith(".pdf")]
            if not pdfs:
                raise ReportError(f"no PDF inside {url}")
            largest = max(pdfs, key=lambda i: i.file_size)
            if largest.file_size > MAX_BYTES:
                raise ReportError(f"the PDF inside {url} is too large")
            body = z.read(largest)
    if b"%PDF" not in body[:1024]:
        raise ReportError(f"{url} is not a PDF")
    return body


def _is_heading(line: str, phrase: str) -> bool:
    low = line.lower()
    rest = low[len(phrase):].strip()
    return (low.startswith(phrase) and line[:1].isupper()
            and (not rest or rest.startswith(("(", "as at", "as of", "for the"))))


def html_pages(html: bytes, size: int = 6000) -> list[str]:
    """Text of a web document, one line per table row, cut into pages at line ends."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for row in soup.find_all("tr"):
        if not row.find("tr"):
            row.replace_with(" | ".join(filter(None, (" ".join(c.get_text(" ").split())
                                                      for c in row.find_all(["td", "th"])))) + "\n")
    pages = [""]
    for line in soup.get_text("\n").splitlines():
        if not (line := line.strip()):
            continue
        if pages[-1] and len(pages[-1]) + len(line) > size:
            pages.append("")
        pages[-1] += line + "\n"
    if not pages[0]:
        raise ReportError("the page has no text; it is probably drawn by JavaScript")
    return pages


class ReportStore:
    """Downloads reports once and keeps their extracted text on disk."""

    def __init__(self, cache_dir: Path):
        self.dir = cache_dir / "reports"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._open: dict[str, Report] = {}

    def open(self, source: str, session: requests.Session | None = None) -> Report:
        """`source` is a URL, or a path given by the user on the command line."""
        report_id = "R" + hashlib.sha256(source.encode()).hexdigest()[:8]
        if report_id in self._open:
            return self._open[report_id]
        text_file = self.dir / f"{report_id}.json"
        if text_file.exists():
            saved = json.loads(text_file.read_text(encoding="utf-8"))
        else:
            body, content_type, _ = fetch(source, session)
            is_pdf = "html" not in content_type.lower()
            pages = self._extract(_pdf_bytes(body, source), source) if is_pdf else html_pages(body)
            saved = {"pages": pages, "is_pdf": is_pdf}
            text_file.write_text(json.dumps(saved), encoding="utf-8")
        return self._add(Report(report_id, source, **saved))

    def open_file(self, path: Path) -> Report:
        body = path.read_bytes()
        report_id = "R" + hashlib.sha256(body).hexdigest()[:8]
        return self._add(Report(report_id, str(path), self._extract(_pdf_bytes(body, str(path)), str(path))))

    def get(self, report_id: str) -> Report:
        if report_id not in self._open:
            raise ReportError(f"no open report {report_id}; open: {sorted(self._open) or 'none'}")
        return self._open[report_id]

    def opened(self) -> list[Report]:
        return list(self._open.values())

    def _add(self, report: Report) -> Report:
        self._open[report.id] = report
        return report

    @staticmethod
    def _extract(pdf: bytes, source: str) -> list[str]:
        try:
            document = pdfium.PdfDocument(pdf)
            pages = [page.get_textpage().get_text_bounded() for page in document]
        except pdfium.PdfiumError as e:
            raise ReportError(f"could not read the PDF {source}: {e}") from e
        if sum(map(len, pages)) < 50 * len(pages):
            raise ReportError(f"{source} has almost no text; it is probably a scan and needs OCR first")
        return pages
