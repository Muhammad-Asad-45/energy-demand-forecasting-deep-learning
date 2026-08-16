import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "energydata_complete.csv"
    print("Downloading energydata_complete.csv ...")
    urllib.request.urlretrieve(URL, dest)
    print(f"  saved to {dest}")


if __name__ == "__main__":
    main()
