"""
Think Fast, Talk Smart Podcast Transcript Scraper
================================================

Scrapes episode transcripts from fastersmarter.io (Matt Abrahams' podcast).

Usage:
    pip install requests beautifulsoup4
    python scrape_tfts_transcripts.py

Default behavior:
    - Fetches all episode links from the episodes list page
    - Takes the most recent MAX_EPISODES episodes
    - Saves each transcript as a .txt file under ./data/
    - Each file starts with metadata (title, URL, date)

Config:
    - MAX_EPISODES: how many episodes to scrape
    - OUTPUT_DIR:   output directory
    - SLEEP_SEC:    delay between requests (be polite to the server)
"""

import os
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin


# =========== Config ===========
BASE_URL = "https://www.fastersmarter.io"
EPISODES_URL = f"{BASE_URL}/episodes/"
OUTPUT_DIR = "./data"
MAX_EPISODES = 15
SLEEP_SEC = 1.5  # polite crawl delay
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
# ==============================


def get_episode_links():
    """Fetch all individual episode URLs from the episodes list page."""
    print(f"[1/3] Fetching episodes list: {EPISODES_URL}")
    resp = requests.get(EPISODES_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    links = []
    seen = set()
    # Episode links look like /some-slug/ and are not category/utility pages
    exclude_prefixes = (
        "/categories/", "/guests/", "/episodes/", "/videos/",
        "/books/", "/resources/", "/about/", "/premium/",
        "/follow/", "/speaking-", "/english-", "/newsletter-",
        "/playlists/", "/book-list-", "/matts-", "/reviews/",
        "/sponsors/", "/p/",
    )

    for a in soup.find_all("a", href=True):
        href = a["href"]
        # Keep only internal episode links
        if href.startswith("/") and href.endswith("/"):
            if any(href.startswith(p) for p in exclude_prefixes):
                continue
            if href == "/":
                continue
            # Episode slugs contain hyphens (e.g. /clear-concise-communication/)
            if "-" not in href.strip("/"):
                continue
            full_url = urljoin(BASE_URL, href)
            if full_url not in seen:
                seen.add(full_url)
                links.append(full_url)

    print(f"      Found {len(links)} candidate episode links")
    return links


def extract_transcript(url):
    """Extract the transcript from a single episode page."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Title: <h1> is usually "281. Be Clear, Be Concise..."
    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else "Unknown Title"

    # Date: typically a small text above h1, e.g. "April 16, 2026"
    date = ""
    date_match = re.search(
        r"(January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},\s+\d{4}",
        soup.get_text(),
    )
    if date_match:
        date = date_match.group(0)

    # Find "Transcript" marker, then grab all timestamped paragraphs after it
    # Timestamp format: [HH:MM:SS] or [MM:SS]
    full_text = soup.get_text("\n", strip=True)

    transcript_idx = full_text.find("Transcript")
    if transcript_idx == -1:
        return None  # no transcript on this episode

    transcript_section = full_text[transcript_idx:]

    # Split on timestamps as delimiters
    pattern = re.compile(r"(\[\d{1,2}:\d{2}(?::\d{2})?\])")
    parts = pattern.split(transcript_section)

    # parts = [preamble, timestamp1, paragraph1, timestamp2, paragraph2, ...]
    if len(parts) < 3:
        return None  # no timestamps matched

    transcript_lines = []
    for i in range(1, len(parts) - 1, 2):
        timestamp = parts[i]
        content = parts[i + 1].strip()
        # Stop at footer/navigation markers to avoid scraping site boilerplate
        stop_markers = [
            "Be first to know", "Sign up to receive",
            "Recent Episodes", "Browse episodes",
            "Start Here Episodes", "Managing Speaking Anxiety",
        ]
        for marker in stop_markers:
            if marker in content:
                content = content.split(marker)[0].strip()
                transcript_lines.append(f"{timestamp} {content}")
                return {
                    "title": title,
                    "date": date,
                    "url": url,
                    "transcript": "\n\n".join(transcript_lines),
                }
        transcript_lines.append(f"{timestamp} {content}")

    return {
        "title": title,
        "date": date,
        "url": url,
        "transcript": "\n\n".join(transcript_lines),
    }


def sanitize_filename(name):
    """Convert a title into a safe filename."""
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"\s+", "_", name).strip("_")
    return name[:80]


def save_transcript(data, idx):
    """Save transcript data to a .txt file."""
    filename = f"{idx:02d}_{sanitize_filename(data['title'])}.txt"
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"Title: {data['title']}\n")
        f.write(f"Date:  {data['date']}\n")
        f.write(f"URL:   {data['url']}\n")
        f.write("=" * 80 + "\n\n")
        f.write(data["transcript"])

    return filepath


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    links = get_episode_links()
    if not links:
        print("No episode links found — the site structure may have changed.")
        return

    target_links = links[:MAX_EPISODES]
    print(f"[2/3] Scraping {len(target_links)} episodes")

    success = 0
    for idx, url in enumerate(target_links, start=1):
        print(f"\n[{idx}/{len(target_links)}] {url}")
        try:
            data = extract_transcript(url)
            if data is None:
                print("      Skipped: no transcript found")
                continue
            filepath = save_transcript(data, idx)
            word_count = len(data["transcript"].split())
            print(f"      Saved: {filepath} ({word_count} words)")
            success += 1
        except Exception as e:
            print(f"      Error: {e}")
        time.sleep(SLEEP_SEC)

    print(f"\n[3/3] Done! Successfully scraped {success}/{len(target_links)} episodes")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
