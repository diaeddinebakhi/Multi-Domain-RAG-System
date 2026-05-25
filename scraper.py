"""
Domain scrapers — Autotrader.ca (automotive) and BestBuy.ca (electronics).

Each scraper collects product listings and saves them as JSON to data/raw/.
A generic DomainScraper base class allows adding new domains easily.

Usage:
    python src/scraper.py --domain automotive --max-pages 5
    python src/scraper.py --domain electronics --max-pages 5
    python src/scraper.py --domain all --max-pages 3
"""

import argparse
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ── Base class ─────────────────────────────────────────────────────────────
class DomainScraper(ABC):
    domain: str
    base_url: str

    def __init__(self, output_dir: Path, delay: float = 1.5):
        self.output_dir = output_dir / self.domain
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    @abstractmethod
    def scrape_page(self, page: int) -> list[dict]:
        """Scrape a single listing page and return a list of product dicts."""
        pass

    def scrape(self, max_pages: int = 5) -> list[dict]:
        all_products = []
        for page in range(1, max_pages + 1):
            print(f"  [{self.domain}] page {page}/{max_pages}…")
            try:
                products = self.scrape_page(page)
                all_products.extend(products)
                print(f"    → {len(products)} products collected")
            except Exception as e:
                print(f"    [warn] page {page} failed: {e}")
            time.sleep(self.delay)

        out_path = self.output_dir / "listings.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_products, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(all_products)} products → {out_path}")
        return all_products


# ── Autotrader.ca scraper ──────────────────────────────────────────────────
class AutotraderScraper(DomainScraper):
    domain = "automotive"
    base_url = "https://www.autotrader.ca/cars/"

    def scrape_page(self, page: int) -> list[dict]:
        url = f"{self.base_url}?rcp=15&rcs={15 * (page - 1)}&srt=35&prx=-1&loc=Montreal%2C+QC"
        resp = self.session.get(url, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        products = []
        for card in soup.select(".result-item"):
            try:
                title  = card.select_one(".title-with-trim")
                price  = card.select_one(".price-amount")
                mileage = card.select_one(".odometer-proximity")
                location = card.select_one(".proximity-text")
                specs  = card.select(".orv-spec-value")

                product = {
                    "domain": "automotive",
                    "source": "autotrader.ca",
                    "title":    title.get_text(strip=True)    if title    else None,
                    "price":    price.get_text(strip=True)    if price    else None,
                    "mileage":  mileage.get_text(strip=True)  if mileage  else None,
                    "location": location.get_text(strip=True) if location else None,
                    "specs":    [s.get_text(strip=True) for s in specs],
                }
                if product["title"]:
                    products.append(product)
            except Exception:
                continue
        return products


# ── BestBuy.ca scraper ────────────────────────────────────────────────────
class BestBuyScraper(DomainScraper):
    domain = "electronics"
    base_url = "https://www.bestbuy.ca/en-ca/category/laptops/36539"

    def scrape_page(self, page: int) -> list[dict]:
        url = f"{self.base_url}?currentPage={page}&pageSize=24"
        resp = self.session.get(url, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        products = []
        for card in soup.select("[class*='productItemName']"):
            try:
                name    = card.get_text(strip=True)
                price   = card.find_next(attrs={"class": lambda c: c and "price" in c.lower()})
                rating  = card.find_next(attrs={"class": lambda c: c and "rating" in c.lower()})
                product = {
                    "domain": "electronics",
                    "source": "bestbuy.ca",
                    "title":  name,
                    "price":  price.get_text(strip=True) if price  else None,
                    "rating": rating.get_text(strip=True) if rating else None,
                }
                if product["title"]:
                    products.append(product)
            except Exception:
                continue
        return products


# ── Synthetic fallback (for demo / CI without live scraping) ──────────────
def generate_synthetic_data(output_dir: Path) -> None:
    """
    Generate sample listings when live scraping is not available.
    Used for testing and demonstration purposes.
    """
    automotive = [
        {"domain": "automotive", "source": "autotrader.ca",
         "title": "2021 Toyota Camry SE", "price": "$24,995", "mileage": "42,000 km",
         "location": "Montreal, QC",
         "specs": ["Automatic", "FWD", "4-cylinder", "Gasoline", "5 seats"],
         "description": "Well-maintained 2021 Toyota Camry SE with low mileage. Features include Apple CarPlay, heated seats, lane departure warning, and adaptive cruise control."},
        {"domain": "automotive", "source": "autotrader.ca",
         "title": "2020 Honda Civic EX", "price": "$21,500", "mileage": "55,000 km",
         "location": "Laval, QC",
         "specs": ["CVT", "FWD", "4-cylinder", "Gasoline", "5 seats"],
         "description": "Reliable 2020 Honda Civic EX. Sunroof, Honda Sensing suite, 7-inch touchscreen, remote start, and excellent fuel economy at 6.5L/100km."},
        {"domain": "automotive", "source": "autotrader.ca",
         "title": "2022 Mazda CX-5 GS", "price": "$31,900", "mileage": "28,000 km",
         "location": "Brossard, QC",
         "specs": ["Automatic", "AWD", "4-cylinder turbo", "Gasoline", "5 seats"],
         "description": "2022 Mazda CX-5 GS AWD with turbo engine. Bose audio system, 360° camera, heads-up display, leather-trimmed seats, and i-Activ AWD system."},
        {"domain": "automotive", "source": "autotrader.ca",
         "title": "2019 Ford F-150 XLT", "price": "$38,500", "mileage": "72,000 km",
         "location": "Longueuil, QC",
         "specs": ["Automatic", "4WD", "V8", "Gasoline", "5 seats"],
         "description": "2019 Ford F-150 XLT SuperCrew 4WD. 5.0L V8 engine, 5.5-ft box, tow package rated at 11,600 lbs, SYNC 3 infotainment, backup camera."},
        {"domain": "automotive", "source": "autotrader.ca",
         "title": "2023 Tesla Model 3 Standard Range", "price": "$44,990", "mileage": "12,000 km",
         "location": "Montreal, QC",
         "specs": ["Single motor", "RWD", "Electric", "358 km range", "5 seats"],
         "description": "2023 Tesla Model 3 Standard Range RWD. Autopilot included, 15\" touchscreen, over-the-air updates, 0-100 in 6.1s, Supercharger network access."},
    ]

    electronics = [
        {"domain": "electronics", "source": "bestbuy.ca",
         "title": "Apple MacBook Air 15\" M3", "price": "$1,699.99", "rating": "4.8/5",
         "category": "Laptops",
         "description": "MacBook Air 15-inch with M3 chip, 8GB RAM, 256GB SSD. Up to 18 hours battery life, Liquid Retina display, MagSafe charging, two Thunderbolt 4 ports. Fanless design for silent operation."},
        {"domain": "electronics", "source": "bestbuy.ca",
         "title": "Samsung Galaxy Book4 Pro 16\"", "price": "$1,449.99", "rating": "4.5/5",
         "category": "Laptops",
         "description": "Intel Core Ultra 7, 16GB RAM, 512GB SSD, AMOLED 2X display. 2880x1800 resolution, 120Hz, Windows 11, Wi-Fi 6E, Bluetooth 5.3, 13MP front camera, Galaxy AI features."},
        {"domain": "electronics", "source": "bestbuy.ca",
         "title": "Dell XPS 15 9530", "price": "$1,899.99", "rating": "4.6/5",
         "category": "Laptops",
         "description": "Intel Core i7-13700H, NVIDIA RTX 4060, 16GB DDR5, 512GB NVMe SSD. 15.6-inch OLED touch display, 3.5K resolution, Thunderbolt 4, SD card reader. Ideal for creative professionals."},
        {"domain": "electronics", "source": "bestbuy.ca",
         "title": "Lenovo ThinkPad X1 Carbon Gen 12", "price": "$2,149.99", "rating": "4.7/5",
         "category": "Laptops",
         "description": "Intel Core Ultra 5, 16GB LPDDR5, 512GB SSD, 14-inch IPS 2.8K display. Military-grade durability, fingerprint reader, IR camera, 4G LTE option, 57Wh battery with 65W rapid charge."},
        {"domain": "electronics", "source": "bestbuy.ca",
         "title": "ASUS ROG Zephyrus G16", "price": "$2,299.99", "rating": "4.9/5",
         "category": "Gaming Laptops",
         "description": "AMD Ryzen AI 9 HX 370, NVIDIA RTX 4080, 32GB DDR5, 1TB SSD. 16-inch OLED 240Hz QHD+ display, MUX Switch, ROG Nebula display, 90Wh battery, Dolby Atmos, RGB keyboard."},
    ]

    for domain, listings in [("automotive", automotive), ("electronics", electronics)]:
        out = output_dir / domain
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "listings.json", "w") as f:
            json.dump(listings, f, indent=2)
        print(f"  Synthetic data saved → {out / 'listings.json'}  ({len(listings)} items)")


# ── CLI ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Domain scraper")
    parser.add_argument("--domain", choices=["automotive", "electronics", "all", "synthetic"],
                        default="synthetic")
    parser.add_argument("--max-pages", type=int, default=3)
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    out = Path(args.output_dir)

    if args.domain == "synthetic":
        print("Generating synthetic data (no live scraping)…")
        generate_synthetic_data(out)
        return

    scrapers = []
    if args.domain in ("automotive", "all"):
        scrapers.append(AutotraderScraper(out))
    if args.domain in ("electronics", "all"):
        scrapers.append(BestBuyScraper(out))

    for scraper in scrapers:
        scraper.scrape(max_pages=args.max_pages)


if __name__ == "__main__":
    main()
