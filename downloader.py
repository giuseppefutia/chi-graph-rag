import argparse
from datetime import datetime, timezone
import os

import pandas as pd
import requests

class ChicagoDataDownloader:
    BASE_URL = "https://data.cityofchicago.org/api/views"

    def __init__(self, dataset_id=None):
        self.dataset_id = dataset_id

    def get_download_url(self):
        if not self.dataset_id:
            raise ValueError("Dataset ID is not set.")
        return f"{self.BASE_URL}/{self.dataset_id}/rows.csv?accessType=DOWNLOAD"

    def get_metadata_url(self):
        if not self.dataset_id:
            raise ValueError("Dataset ID is not set.")
        return f"{self.BASE_URL}/{self.dataset_id}.json"

    def download_data(self, save_path=None):
        url = self.get_download_url()
        response = requests.get(url)
        if response.status_code == 200:
            if not save_path:
                save_path = f"{self.dataset_id}.csv"
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"[✔] Data downloaded and saved to '{save_path}'")
            return save_path
        else:
            raise Exception(f"[✖] Failed to download data. HTTP Status: {response.status_code}")

    def load_data(self, file_path=None):
        if not file_path:
            if not self.dataset_id:
                raise ValueError("Dataset ID must be set or a file_path must be provided.")
            file_path = f"{self.dataset_id}.csv"

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"No such file: {file_path}")

        try:
            df = pd.read_csv(file_path)
            print(f"[✔] Loaded {len(df)} records from '{file_path}'")
            return df
        except Exception as e:
            print(f"[✖] Failed to load CSV: {e}")
            return None

    def get_metadata(self):
        url = self.get_metadata_url()
        response = requests.get(url)
        if response.status_code == 200:
            meta = response.json()
            timestamp = meta.get("rowsUpdatedAt")
            updated_at = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S %Z')

            info = {
                "name": meta.get("name"),
                "description": meta.get("description"),
                "updatedAt": updated_at,
                "columns": [col["name"] for col in meta.get("columns", [])]
            }
            print("=== Dataset Metadata ===")
            print(f"Name       : {info['name']}")
            print(f"Description: {info['description']}")
            print(f"Last Updated: {info['updatedAt']}")
            print(f"Columns    : {', '.join(info['columns'])}")
            return info
        else:
            raise Exception(f"[✖] Failed to retrieve metadata. HTTP Status: {response.status_code}")


def main():
    parser = argparse.ArgumentParser(description="Download and inspect datasets from the City of Chicago Data Portal.")
    parser.add_argument("dataset_id", help="Socrata dataset ID (e.g., rsxa-ify5 for Contracts)")
    parser.add_argument("--metadata", action="store_true", help="Show dataset metadata")
    parser.add_argument("--download", action="store_true", help="Download dataset as CSV")
    parser.add_argument("--load", action="store_true", help="Load CSV into memory and show record count")
    parser.add_argument("--file", default=None, help="Path to save or load CSV")

    args = parser.parse_args()
    downloader = ChicagoDataDownloader(args.dataset_id)

    if args.metadata:
        downloader.get_metadata()
    if args.download:
        downloader.download_data(save_path=args.file)
    if args.load:
        downloader.load_data(file_path=args.file)

if __name__ == "__main__":
    main()
