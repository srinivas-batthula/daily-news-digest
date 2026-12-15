from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import json
import os
import re
import smtplib
import time
from urllib.parse import urlparse, urlunparse

from dateutil import parser as date_parser
from dotenv import load_dotenv
import feedparser
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests
import random


# --- LOAD ENVIRONMENT VARIABLES FROM .ENV FILE ---
load_dotenv()

# --- CONFIGURATION ---
STATE_FILE = "state.json"
IST = timezone(timedelta(hours=5, minutes=30))

# Pool of modern browser and bot user-agents for rotation
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2.1 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/122.0.0.0",
    "Mozilla/5.0 (compatible; DailyDigestBot/1.0; +https://github.com/srinivas-batthula/daily-news-digest)"
]

# Curated high-signal tech RSS feeds
RSS_FEEDS = [
    # Tech & Dev
    "https://hnrss.org/frontpage?points=100",
    "https://lobste.rs/rss",
    "https://dev.to/feed",
    "https://github.blog/feed/",
    # AI & ML
    "https://huggingface.co/blog/feed.xml",
    # DevOps & Sysadmin
    "https://blog.cloudflare.com/rss/",
    "https://kubernetes.io/feed.xml",
    "https://www.theregister.com/headlines.atom",
    # Cybersecurity
    "https://feeds.feedburner.com/TheHackersNews",
    "https://www.bleepingcomputer.com/feed/",
    "https://krebsonsecurity.com/feed/",
    "https://feeds.arstechnica.com/arstechnica/technology-lab",
]


# --- PYDANTIC SCHEMA FOR GUARANTEED JSON OUTPUT ---
class NewsItem(BaseModel):
    title: str = Field(description="Clean, accurate headline")
    url: str = Field(description="Exact URL from the provided candidate list")
    source: str = Field(description="Publisher or domain name")
    summary: str = Field(
        description="2 concise sentences explaining why this matters"
    )
    priority_score: int = Field(description="Importance score from 1 to 100")


class DailyDigest(BaseModel):
    tech_top_5: list[NewsItem] = Field(
        description=(
            "Top 5 most impactful software engineering, DevOps, cloud,"
            " systems, or hardware stories"
        )
    )
    ai_top_5: list[NewsItem] = Field(
        description=(
            "Top 5 most impactful artificial intelligence, machine learning,"
            " and LLM engineering stories"
        )
    )
    security_top_5: list[NewsItem] = Field(
        description=(
            "Top 5 most impactful cybersecurity, vulnerability, breach,"
            " and threat intelligence stories"
        )
    )


# --- HELPER FUNCTIONS ---
def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {"last_sent_date": "", "sent_urls": []}
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    # Keep only the last 500 URLs to prevent unbounded file growth
    state["sent_urls"] = state["sent_urls"][-500:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def canonicalize_url(url: str) -> str:
    """Strips query parameters (utm_source, etc.) and fragments for accurate deduplication."""
    parsed = urlparse(url.strip())
    return urlunparse(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "", "")
    )


def clean_html(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html or "")
    return re.sub(r"\s+", " ", text).strip()[:300]


def _fetch_single_feed(feed_url: str, cutoff: datetime) -> list[dict]:
    """Fetches and parses a single RSS feed, returning up to `10` recent items."""
    # Pick a random user-agent for this specific request
    headers = {"User-Agent": random.choice(USER_AGENTS)}
    feed_articles = []

    try:
        resp = requests.get(feed_url, headers=headers, timeout=12)
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
        source_name = feed.feed.get("title", urlparse(feed_url).netloc)

        for entry in feed.entries:
            raw_link = entry.get("link", "")
            if not raw_link:
                continue

            pub_str = entry.get("published") or entry.get("updated")
            if not pub_str:
                continue
            try:
                pub_dt = date_parser.parse(pub_str)
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                else:
                    pub_dt = pub_dt.astimezone(timezone.utc)
            except Exception:
                continue

            if pub_dt < cutoff:
                continue

            title = clean_html(entry.get("title", ""))
            if not title:
                continue

            feed_articles.append({
                "title": title,
                "url": canonicalize_url(raw_link),
                "source": source_name[:40],
                "snippet": clean_html(entry.get("summary", "")),
                "published_utc": pub_dt.strftime("%Y-%m-%d %H:%M UTC"),
            })
    except Exception as e:
        print(f"[WARN] Failed feed {feed_url}: {e}")

    # Enhancement 1: Balanced sampling (max 10 newest articles per feed so high-volume feeds don't starve slower ones)
    feed_articles.sort(key=lambda x: x["published_utc"], reverse=True)
    return feed_articles[:10]


def fetch_recent_articles(sent_urls: set[str], hours: int = 24) -> list[dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    articles = []
    seen_urls = set(sent_urls)
    seen_titles = set()

    # Enhancement 3: Concurrent feed fetching using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_url = {
            executor.submit(_fetch_single_feed, url, cutoff): url
            for url in RSS_FEEDS
        }
        for future in as_completed(future_to_url):
            for item in future.result():
                norm_title = re.sub(r"\W+", "", item["title"].lower())
                if item["url"] in seen_urls or norm_title in seen_titles:
                    continue
                seen_urls.add(item["url"])
                seen_titles.add(norm_title)
                articles.append(item)

    return articles


def rank_articles_with_ai(articles: list[dict]) -> DailyDigest:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    # Already balanced per-feed (max 10/feed across 10 feeds <= 130 items), sorted newest first
    candidates = sorted(
        articles, key=lambda x: x["published_utc"], reverse=True
    )[:120]

    prompt = f"""
You are an executive technology news editor. Analyze the following {len(candidates)} tech articles published in the past 24 hours.

Rules:
1. Deduplicate stories covering the exact same event (pick the most authoritative source).
2. Categorize strictly into (do not place the same story in multiple categories):
   - tech_top_5: Major software engineering, DevOps, cloud infrastructure, systems, open-source, big tech, or hardware/semiconductor stories.
   - ai_top_5: Major AI breakthroughs, machine learning models, LLM tooling, and AI engineering developments.
   - security_top_5: Major cybersecurity incidents, zero-days, CVEs, breaches, malware, and threat intelligence.
3. Rank by real-world impact, technical depth, urgency, and significance—ignore clickbait, minor product reviews, and non-tech stories.
4. Select EXACTLY 5 items for tech_top_5, EXACTLY 5 items for ai_top_5, and EXACTLY 5 items for security_top_5 (or fewer only if fewer candidates exist).
5. Preserve the EXACT `url` from the input list. Do not invent or alter URLs.

Candidate Articles:
{json.dumps(candidates, ensure_ascii=False)}
"""

    # Priority list of models to try sequentially if one fails or is deprecated
    model_candidates = [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]

    last_error = None
    for model_name in model_candidates:
        print(f"[INFO] Attempting AI ranking with model: {model_name}")
        for attempt in range(2):  # 2 tries per model
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DailyDigest,
                        temperature=0.2,
                    ),
                )
                return DailyDigest.model_validate_json(response.text)
            except Exception as e:
                last_error = e
                print(
                    f"[WARN] Model {model_name} (attempt {attempt + 1}) failed:"
                    f" {e}"
                )
                # Enhancement 6: Exponential backoff for transient 503 spikes
                time.sleep(4 * (attempt + 1))
        print(f"[WARN] Model {model_name} exhausted. Trying next fallback model...")

    raise RuntimeError(
        f"All Gemini fallback models failed. Last error: {last_error}"
    )


def build_plain_text_email(
    digest: DailyDigest, date_label: str, total_scanned: int
) -> str:
    """Enhancement 4a: Clean plain-text fallback for email clients and spam filters."""
    lines = [
        f"DAILY MORNING BRIEFING ({date_label})",
        f"Curated from {total_scanned} stories in the past 24h",
        "=" * 50,
        "",
    ]

    sections = [
        ("TOP 5 SOFTWARE, DEVOPS & SYSTEMS", digest.tech_top_5),
        ("TOP 5 AI & MACHINE LEARNING", digest.ai_top_5),
        ("TOP 5 CYBERSECURITY", digest.security_top_5),
    ]

    for heading, items in sections:
        lines.append(heading)
        lines.append("-" * len(heading))
        for idx, item in enumerate(items, 1):
            lines.append(
                f"{idx}. {item.title} [{item.source} | Priority:"
                f" {item.priority_score}/100]"
            )
            lines.append(f"   {item.summary}")
            lines.append(f"   Link: {item.url}\n")
        lines.append("")

    lines.append("Source by: Srinivas Batthula")
    lines.append("GitHub: https://github.com/srinivas-batthula/daily-news-digest")
    return "\n".join(lines)


def build_html_email(
    digest: DailyDigest, date_label: str, total_scanned: int
) -> str:
    def render_section(heading: str, items: list[NewsItem]) -> str:
        rows = ""
        for idx, item in enumerate(items, 1):
            rows += f"""
            <div style="margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid #e5e7eb;">
                <div style="font-size: 16px; font-weight: 600; color: #111827;">
                    {idx}. <a href="{item.url}" style="color: #1d4ed8; text-decoration: none;">{item.title}</a>
                </div>
                <div style="font-size: 12px; color: #6b7280; margin: 4px 0;">
                    Source: {item.source} &bull; Priority: {item.priority_score}/100
                </div>
                <div style="font-size: 14px; color: #374151; line-height: 1.5;">
                    {item.summary}
                </div>
            </div>
            """
        return f"<h2 style='color: #111827; border-left: 4px solid #2563eb; padding-left: 10px;'>{heading}</h2>{rows}"

    # Enhancement 4b: Fixed white-on-white footer visibility (#4b5563)
    return f"""
    <html>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 640px; margin: auto; padding: 20px; color: #1f2937;">
        <h1 style="font-size: 22px; margin-bottom: 4px;">Daily Morning Briefing</h1>
        <p style="font-size: 13px; color: #6b7280; margin-top: 0;">{date_label} &bull; Curated from {total_scanned} stories in the past 24h</p>
        <hr style="border: none; border-top: 1px solid #d1d5db; margin: 20px 0;">
        {render_section("Top 5 Software, DevOps & Systems", digest.tech_top_5)}
        {render_section("Top 5 AI & Machine Learning", digest.ai_top_5)}
        {render_section("Top 5 Cybersecurity", digest.security_top_5)}
        <hr style="border: none; border-top: 2px solid #d1d5db; margin: 20px 0;">
        <h2 style="color: #dc2626; font-size: 16px; margin-bottom: 4px;">Source by:</h2>
        <h3 style="color: #4b5563; font-size: 14px; margin-top: 0;">
            Srinivas Batthula
            <br>
            <a href="https://github.com/srinivas-batthula/daily-news-digest" style="color: #1d4ed8;">Src GitHub Repo</a>
        </h3>
    </body>
    </html>
    """


def send_email(subject: str, plain_body: str, html_body: str) -> None:
    sender = os.environ["EMAIL_SENDER"]
    password = os.environ["EMAIL_APP_PASSWORD"]
    recipient = os.environ["EMAIL_RECIPIENT"]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"⚡~ Srinivas Daily News <{sender}>"
    msg["To"] = recipient

    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # Retry loop for SMTP delivery in case of network blips
    for attempt in range(1, 4):
        try:
            print(f"[INFO] Connecting to SMTP server (Attempt {attempt}/3)...")
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
                server.login(sender, password)
                server.sendmail(sender, [recipient], msg.as_string())
            return  # Success, exit function
        except Exception as e:
            print(f"[WARN] SMTP delivery attempt {attempt} failed: {e}")
            if attempt == 3:
                raise
            time.sleep(5 * attempt)


def main() -> None:
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")
    state = load_state()

    # Idempotency check: prevent duplicate emails on the same calendar day
    if state.get("last_sent_date") == today_ist and os.getenv("FORCE_RUN") != "true":
        print(f"[INFO] Digest already sent for {today_ist}. Exiting cleanly.")
        return

    articles = fetch_recent_articles(set(state.get("sent_urls", [])), hours=24)
    print(f"[INFO] Collected {len(articles)} unique articles from past 24h.")

    # Edge case: If 24h yields < 10 articles (e.g., weekend lull), widen to 36h
    if len(articles) < 10:
        print("[WARN] Low article count; widening window to 36h.")
        articles = fetch_recent_articles(set(state.get("sent_urls", [])), hours=36)

    if not articles:
        raise RuntimeError(
            "Zero articles fetched across all RSS feeds. Check network/feeds."
        )

    digest = rank_articles_with_ai(articles)

    # Validate URLs & Enhancement 2: Cross-category deduplication
    valid_urls = {a["url"] for a in articles}
    used_urls = set()

    def filter_unique(items: list[NewsItem]) -> list[NewsItem]:
        filtered = []
        for item in items:
            if item.url in valid_urls and item.url not in used_urls:
                used_urls.add(item.url)
                filtered.append(item)
            if len(filtered) == 5:
                break
        return filtered

    digest.tech_top_5 = filter_unique(digest.tech_top_5)
    digest.ai_top_5 = filter_unique(digest.ai_top_5)
    digest.security_top_5 = filter_unique(digest.security_top_5)

    # Enhancement 5: Post-LLM empty category guard before sending/updating state
    if not (digest.tech_top_5 or digest.ai_top_5 or digest.security_top_5):
        raise RuntimeError(
            "AI returned zero valid URLs after validation. Aborting email send."
        )

    plain_text = build_plain_text_email(digest, today_ist, len(articles))
    html = build_html_email(digest, today_ist, len(articles))
    send_email(
        f"Morning Tech Briefing ({today_ist}): Top Dev, AI & Security",
        plain_text,
        html,
    )
    print("[SUCCESS] Email delivered.")

    # Update state with newly sent URLs
    new_urls = [
        i.url
        for i in digest.tech_top_5 + digest.ai_top_5 + digest.security_top_5
    ]
    state["last_sent_date"] = today_ist
    state["sent_urls"].extend(new_urls)
    save_state(state)


if __name__ == "__main__":
    main()
