# app/nlp/scraper.py
import feedparser
from bs4 import BeautifulSoup
import logging
from typing import List

logger = logging.getLogger(__name__)

class TechNewsScraper:
    """
    Ingests live market data from tech RSS feeds. 
    Built with fault tolerance for network drops or malformed XML.
    """
    def __init__(self):
        # Curated list of high-signal feeds
        self.feed_urls = [
            "https://techcrunch.com/category/artificial-intelligence/feed/",
            "https://news.ycombinator.com/rss"
        ]

    def _clean_html(self, raw_html: str) -> str:
        """Removes HTML tags from feed summaries to provide clean text for NLP."""
        if not raw_html:
            return ""
        soup = BeautifulSoup(raw_html, "html.parser")
        return soup.get_text(separator=" ", strip=True)

    def fetch_latest_market_text(self) -> str:
        """
        Fetches and concatenates recent articles. 
        If one feed is down, it gracefully continues to the next.
        """
        aggregated_text = []

        for url in self.feed_urls:
            try:
                # feedparser doesn't raise exceptions on HTTP errors, it sets the 'bozo' flag
                feed = feedparser.parse(url)
                
                if getattr(feed, 'bozo', 0) == 1 and not feed.entries:
                    logger.warning(f"Feed {url} is malformed or down: {feed.bozo_exception}")
                    continue
                
                # Extract the top 10 most recent entries per feed
                for entry in feed.entries[:10]:
                    title = entry.get("title", "")
                    summary = self._clean_html(entry.get("summary", ""))
                    aggregated_text.append(f"{title}. {summary}")

            except Exception as e:
                logger.error(f"Unexpected network error while scraping {url}: {e}")
                # We do not raise here. We want partial data if at least one feed succeeds.

        if not aggregated_text:
             logger.warning("All RSS feeds failed or returned empty.")
             return ""

        return " ".join(aggregated_text)