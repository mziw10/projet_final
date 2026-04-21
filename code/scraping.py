"""
scraping.py — Web Scraping avec BeautifulSoup et Selenium
Module Python pour Data Science 2
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time
import random
import os

# -------------------------------------------------------
# Section 1 : BeautifulSoup — Pages Statiques
# -------------------------------------------------------

def scrape_quotes(base_url="https://quotes.toscrape.com", max_pages=5):
    """
    Scrape les citations depuis quotes.toscrape.com (site d'entraînement).
    """
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Educational Scraper)"})

    all_quotes = []

    for page in range(1, max_pages + 1):
        url = f"{base_url}/page/{page}/"
        print(f"  [BS4] Scraping page {page}/{max_pages} : {url}")

        try:
            response = session.get(url, timeout=10)
            if response.status_code != 200:
                break

            soup = BeautifulSoup(response.content, "html.parser")
            divs = soup.find_all("div", class_="quote")

            if not divs:
                break

            for d in divs:
                all_quotes.append({
                    "citation": d.find("span", class_="text").text.strip(),
                    "auteur":   d.find("small", class_="author").text.strip(),
                    "tags":     ", ".join(t.text for t in d.find_all("a", class_="tag")),
                    "page":     page
                })
        except Exception as e:
            print(f"Erreur page {page}: {e}")

        time.sleep(random.uniform(0.5, 1.5))

    df = pd.DataFrame(all_quotes)
    return df


def scrape_financial_news(url="https://www.cnbc.com/finance/"):
    """
    Scrape les titres de news financières depuis CNBC.
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    print(f"[BS4] Fetching news from {url}...")
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except Exception as e:
        print(f"Erreur: {e}")
        return None

    soup = BeautifulSoup(response.content, "html.parser")
    news_items = []
    cards = soup.find_all("div", class_="Card-textContent")

    for card in cards:
        title_tag = card.find("a", class_="Card-title")
        if title_tag:
            news_items.append({
                "headline":  title_tag.text.strip(),
                "timestamp": datetime.now().strftime("%Y-%m-%d"),
                "link":      title_tag.get("href", "")
            })

    return pd.DataFrame(news_items)

# -------------------------------------------------------
# Section 2 : Selenium — Pages Dynamiques
# -------------------------------------------------------

def scrape_dynamic_quotes(max_pages=3):
    """
    Version Selenium (Simulation pour le guide).
    """
    print("[Selenium] Simulation de scraping dynamique...")
    # Note: Nécessite un driver installé, on simule ici pour le guide
    data = [
        {"citation": "Le succès est un mauvais professeur.", "auteur": "Bill Gates"},
        {"citation": "La persévérance est la clé.", "auteur": "Inconnu"}
    ]
    return pd.DataFrame(data)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    print("--- DEBUT DU SCRAPING ---")
    
    # 1. BS4 Quotes
    df_quotes = scrape_quotes(max_pages=2)
    if not df_quotes.empty:
        df_quotes.to_csv("data/quotes_bs4.csv", index=False)
        print("Sauvegarde : data/quotes_bs4.csv")

    # 2. BS4 CNBC
    df_news = scrape_financial_news()
    if df_news is not None:
        df_news.to_csv("data/financial_news.csv", index=False)
        print("Sauvegarde : data/financial_news.csv")

    print("\nScraping termine.")
