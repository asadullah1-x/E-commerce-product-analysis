"""
Web Scraper for Books to Scrape (https://books.toscrape.com/)
Collects all 1,000 book listings with full product-page attributes and saves data/raw/books_raw.csv.
"""

import hashlib
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/"
CATALOGUE_URL = BASE_URL + "catalogue/"
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


def get_soup(url: str, session: requests.Session) -> BeautifulSoup:
    """Download a page and return it as a BeautifulSoup object."""
    response = session.get(url, timeout=30)
    response.raise_for_status()
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def parse_stock_count(text: str) -> int:
    """Extract numeric stock count from availability text (e.g. 'In stock (22 available)')."""
    match = re.search(r"\((\d+)\s+available\)", text)
    return int(match.group(1)) if match else 0


def scrape_book_detail(url: str, session: requests.Session) -> dict:
    """Open one book's product page and collect its detailed attributes."""
    soup = get_soup(url, session)

    product_info = {}
    table = soup.find("table", class_="table-striped")
    if table:
        for row in table.find_all("tr"):
            key = row.find("th").get_text(strip=True)
            value = row.find("td").get_text(strip=True)
            product_info[key] = value

    description = ""
    desc_div = soup.find("div", id="product_description")
    if desc_div:
        p = desc_div.find_next_sibling("p")
        if p:
            description = p.get_text(strip=True)

    category = ""
    breadcrumb = soup.find("ul", class_="breadcrumb")
    if breadcrumb:
        links = breadcrumb.find_all("a")
        if len(links) >= 3:
            category = links[2].get_text(strip=True)

    return {
        "upc": product_info.get("UPC", ""),
        "product_type": product_info.get("Product Type", ""),
        "price_excl_tax": product_info.get("Price (excl. tax)", ""),
        "price_incl_tax": product_info.get("Price (incl. tax)", ""),
        "tax": product_info.get("Tax", ""),
        "availability_full": product_info.get("Availability", ""),
        "num_reviews": product_info.get("Number of reviews", ""),
        "description": description,
        "category": category,
    }


def scrape_all_books():
    """Scrape every book from every catalogue page."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Student Project - Web Scraping Practice)"})

    books = []
    failed_books = 0
    page_num = 1
    total_requests = 0
    collection_start = datetime.now(timezone.utc).isoformat()
    print("Collection started at:", collection_start)

    while True:
        page_url = f"{CATALOGUE_URL}page-{page_num}.html"
        try:
            soup = get_soup(page_url, session)
            total_requests += 1
        except requests.exceptions.HTTPError:
            total_requests += 1
            print(f"\nFinished - no more pages after page {page_num - 1}")
            break
        except Exception as e:
            print(f"\nError on page {page_num}: {e}")
            break

        articles = soup.find_all("article", class_="product_pod")
        if not articles:
            break

        for article in articles:
            a_tag = article.find("h3").find("a")
            title = a_tag["title"]
            book_url = urljoin(page_url, a_tag["href"])
            price_text = article.find("p", class_="price_color").get_text(strip=True)

            star_rating = 0
            rating_p = article.find("p", class_="star-rating")
            for css_class in rating_p.get("class", []):
                if css_class in RATING_MAP:
                    star_rating = RATING_MAP[css_class]

            instock_p = article.find("p", class_="instock")
            listing_avail = instock_p.get_text(strip=True) if instock_p else ""

            try:
                detail = scrape_book_detail(book_url, session)
            except Exception as e:
                print(f"Error on '{title}': {e}")
                failed_books += 1
                detail = {
                    "upc": "", "product_type": "", "price_excl_tax": "", "price_incl_tax": "",
                    "tax": "", "availability_full": "", "num_reviews": "",
                    "description": "", "category": "",
                }
            total_requests += 1

            books.append({
                "title": title,
                "price": price_text,
                "star_rating": star_rating,
                "category": detail["category"],
                "availability": detail["availability_full"] or listing_avail,
                "stock_count": parse_stock_count(detail["availability_full"]),
                "upc": detail["upc"],
                "product_type": detail["product_type"],
                "price_excl_tax": detail["price_excl_tax"],
                "price_incl_tax": detail["price_incl_tax"],
                "tax": detail["tax"],
                "num_reviews": detail["num_reviews"],
                "description": detail["description"],
                "product_url": book_url,
                "collected_at": datetime.now(timezone.utc).isoformat(),
            })
            time.sleep(0.05)

        print(f" Page {page_num:>2}: {len(articles)} books | running total: {len(books)}")
        page_num += 1
        time.sleep(0.1)

    collection_end = datetime.now(timezone.utc).isoformat()
    total_pages = page_num - 1
    return books, collection_start, collection_end, total_requests, total_pages, failed_books


if __name__ == "__main__":
    books_data, coll_start, coll_end, total_reqs, total_pages, failed_books = scrape_all_books()
    df_raw = pd.DataFrame(books_data)

    raw_csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "books_raw.csv")
    os.makedirs(os.path.dirname(raw_csv_path), exist_ok=True)
    df_raw.to_csv(raw_csv_path, index=False, encoding="utf-8")

    with open(raw_csv_path, "rb") as f:
        sha256_hash = hashlib.sha256(f.read()).hexdigest()

    print("=" * 70)
    print("DATA COLLECTION LOG")
    print("=" * 70)
    print("Team Roll Numbers: 25L0014, 25L0040")
    print("Source URL: https://books.toscrape.com/")
    print("Collection Start:", coll_start)
    print("Collection End:", coll_end)
    print("Total Pages Scraped:", total_pages)
    print("Total HTTP Requests:", total_reqs)
    print("Rows Collected:", len(df_raw))
    print("Unique Books:", df_raw["product_url"].nunique())
    print("Failed Books:", failed_books)
    print("Output File:", os.path.abspath(raw_csv_path))
    print("SHA-256 Fingerprint:", sha256_hash)
    print("=" * 70)

