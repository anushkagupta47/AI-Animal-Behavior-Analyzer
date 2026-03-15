from icrawler.builtin import BingImageCrawler
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

keywords = {
    "happy": "happy dog playing",
    "aggressive": "aggressive dog barking teeth",
    "relaxed": "dog sleeping relaxed",
    "fearful": "scared dog hiding"
}

for label, keyword in keywords.items():

    folder = os.path.join(DATASET_DIR, label)
    os.makedirs(folder, exist_ok=True)

    print(f"Downloading images for {label}")

    crawler = BingImageCrawler(storage={"root_dir": folder})

    crawler.crawl(
        keyword=keyword,
        max_num=60,
        min_size=(200,200)
    )