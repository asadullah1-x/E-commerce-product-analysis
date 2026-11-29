# E-Commerce Product Analysis and Machine Learning

Semester project for **Programming for AI** (Instructor: Mahhek Tahir) using product data scraped from [Books to Scrape](https://books.toscrape.com/).

## Team Members
| Name | Roll Number |
|------|-------------|
| Asad | 25L0014 |
| Hassan | 25L0040 |

**Random Seed:** `14` (last four digits of lowest roll number `25L0014`)

---

## Project Structure

```text
E-commerce-product-analysis/
├── data/
│   ├── raw/
│   │   └── books_raw.csv                  # Raw scraped dataset (1,000 books × 15 columns)
│   └── processed/
│       ├── books_clean.csv                # Cleaned dataset (1,000 books × 11 columns)
│       └── books_with_missing.csv         # Working copy with 5% artificial missing values
├── notebooks/
│   └── 01_scraping_cleaning_regression.ipynb  # Complete end-to-end notebook (Sections 1–17)
├── report/
│   ├── final_report.md                    # Complete project report (Sections 1–17 + Intro/Conclusion)
│   ├── report_sections_9_17_modelling.md  # Modelling report section notes
│   └── results/                           # Saved CSV comparison tables and model training log
├── src/
│   └── scraper.py                         # Standalone web scraper script
├── requirements.txt
└── README.md
```

---

## Setup & How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the notebook:**
   Open `notebooks/01_scraping_cleaning_regression.ipynb` in Jupyter / VS Code.
   > **Note:** To preserve the original raw dataset and its SHA-256 fingerprint (`5ffa166b89d9c7ce84996944b425c4c8fe796006c3fa5c99815c4e0b5a6df334`), run from **Section 4 onwards** (loading `data/raw/books_raw.csv` directly) rather than re-running the scraping cells in Sections 2–3.

3. **Run the standalone scraper (optional):**
   ```bash
   python src/scraper.py
   ```
