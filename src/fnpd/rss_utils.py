from typing import List, Dict
import feedparser


def fetch_rss_entries(urls: List[str], limit_per_feed: int = 10) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for url in urls:
        d = feedparser.parse(url)
        for e in d.entries[:limit_per_feed]:
            title = getattr(e, 'title', '') or ''
            summary = getattr(e, 'summary', '') or ''
            content = title + "\n\n" + summary
            entries.append({
                "title": title,
                "link": getattr(e, 'link', ''),
                "content": content.strip(),
            })
    return entries
