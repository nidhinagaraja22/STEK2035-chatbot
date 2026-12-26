"""Look for new PDFs on the city's STEK pages and give them to the running chatbot.

    python scripts/check_website.py --dry-run    # only show what is new
    python scripts/check_website.py              # add everything new
    python scripts/check_website.py --every 24   # keep running, check once a day

Needs the server and the same STEK_ADMIN_TOKEN the server was started with.
"""
import argparse
import os
import re
import sys
import time
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

import requests

SITE = "https://www.heidelberg.de/HD/Rathaus/"
# Who speaks in the documents on each page. The page decides, because file names
# don't tell: "Zukunftsreise 2035" sounds official but was an event with citizens.
PAGES = {
    SITE + "stadtentwicklungskonzept+2035.html": "official",
    SITE + "was+ist+das+stek.html": "official",
    "https://www.heidelberg.de/7071_814050_2446886_1398516.html": "official",  # Modell Räumliche Ordnung
    SITE + "arbeitskreis.html": "citizens",
    SITE + "workshops.html": "citizens",
    SITE + "onlinebeteiligung.html": "citizens",
    SITE + "aktionstage+zum+stek.html": "citizens",
    SITE + "zusammenfuehrende+veranstaltungen.html": "citizens",
}
HEADERS = {"User-Agent": "STEK 2035 student project, checks these pages once a day"}


HEADINGS = ("h1", "h2", "h3", "h4")


class PdfLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.href = [], None
        self.heading, self.in_heading = "", False

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href, self.text = dict(attrs).get("href") or "", ""
        elif tag in HEADINGS:
            self.heading, self.in_heading = "", True

    def handle_data(self, data):
        if self.href is not None:
            self.text += data
        if self.in_heading:
            self.heading += data

    def handle_endtag(self, tag):
        if tag == "a" and self.href is not None:
            if urlsplit(self.href).path.lower().endswith(".pdf"):
                self.links.append((self.href, " ".join(self.text.split()), " ".join(self.heading.split())))
            self.href = None
        elif tag in HEADINGS:
            self.in_heading = False


def filename(url):
    return unquote(urlsplit(url).path.rsplit("/", 1)[-1])


def describe(url, link_text, heading):
    """Title and date, from the link text if it says something, otherwise from the file name."""
    if link_text.startswith("Mehr dazu"):  # "Nachhaltigkeitsbericht 2026 / Mehr dazu"
        link_text = heading
    title = re.sub(r"\s*\([\d,.]+ [KMG]B.*?\)$", "", link_text)
    if not re.search(r"STEK|MRO|bericht|konzept|plan\b|Dokumentation", title) or "PDF Dokument" in title:
        title = re.sub(r"^\d+_pdf_|\.pdf$", "", filename(url), flags=re.I).replace("_", " ")
    day = re.search(r"\b(\d{2})\.(\d{2})\.(20\d{2})\b", title)
    if day:
        return title, f"{day[3]}-{day[2]}-{day[1]}"
    year = re.search(r"20[12]\d", title.replace("2035", "")) or re.search(r"20[12]\d", filename(url).replace("2035", ""))
    return title, year[0] if year else ""


def check(server, token, dry_run):
    known = {filename(d["url"]) for d in requests.get(f"{server}/documents", timeout=120).json() if d["url"]}
    problems = 0
    for page, side in PAGES.items():
        time.sleep(1)
        try:
            response = requests.get(page, headers=HEADERS, timeout=30)
            response.raise_for_status()
        except requests.RequestException as error:
            print(f"could not read {page}: {error}")
            problems += 1
            continue
        parser = PdfLinks()
        parser.feed(response.text)
        for href, text, heading in parser.links:
            url = urljoin(page, href)
            if filename(url) in known:
                continue
            known.add(filename(url))
            title, published = describe(url, text, heading)
            print(f"new ({side}): {title}  {published or 'no date'}")
            if dry_run:
                continue
            try:
                pdf = requests.get(url, headers=HEADERS, timeout=120)
                pdf.raise_for_status()
                result = requests.post(f"{server}/documents", timeout=1800, headers={"X-Admin-Token": token},
                                       files={"file": (filename(url), pdf.content, "application/pdf")},
                                       data={"title": title, "side": side, "published": published, "url": url})
            except requests.RequestException as error:
                print(f"  failed: {error}")
                problems += 1
                continue
            if result.status_code == 201:
                print(f"  added, {result.json()['chunks']} chunks")
            else:
                print(f"  not added: {result.json()['detail']}")
                problems += result.status_code != 422  # 422: scan, duplicate and so on, nothing to retry
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--every", type=float, metavar="HOURS")
    args = parser.parse_args()
    token = os.getenv("STEK_ADMIN_TOKEN", "")
    if not token and not args.dry_run:
        sys.exit("STEK_ADMIN_TOKEN is not set")

    while True:
        try:
            problems = check(args.server, token, args.dry_run)
        except requests.RequestException as error:
            print(f"chatbot not reachable: {error}")
            problems = 1
        if not args.every:
            sys.exit(1 if problems else 0)
        time.sleep(args.every * 3600)


if __name__ == "__main__":
    main()
