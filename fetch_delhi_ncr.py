# fetch_delhi_ncr.py
"""
Fetch air-quality history from RapidAPI for Delhi-NCR by sampling a grid of lat/lon points.
Saves per-call JSON files, appends normalized rows into a CSV, and upserts into MongoDB if configured.
"""

import os, time, json
from datetime import datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta
from pathlib import Path
import requests
from requests.exceptions import RequestException
import pandas as pd
from pymongo import MongoClient, errors
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ------------ CONFIG - change nothing unless you know what you're doing ------------
HOST = "air-quality.p.rapidapi.com"
ENDPOINT = "/history/airquality"
BASE_URL = f"https://{HOST}"

# Delhi-NCR bounding box (covers Delhi + Noida/Ghaziabad/Gurugram/Faridabad area)
# Chosen box: lat 28.40 -> 28.90, lon 76.90 -> 77.40 (covers NCR suburbs)
LAT_MIN = 28.40
LAT_MAX = 28.90
LON_MIN = 76.90
LON_MAX = 77.40

# Grid resolution in degrees. Start coarse to avoid rate-limits.
# 0.04 deg ≈ ~4–5 km. Reduce to 0.02 (~2–2.5 km) if you have higher API quota.
GRID_STEP = 0.04

# Historical data range - fetch 2-3 years of data
YEARS_BACK = 3  # Number of years of historical data to fetch

OUT_DIR = Path("air_quality_data")
OUT_DIR.mkdir(exist_ok=True)

MONTH_DATA_DIR = Path("month_data")
MONTH_DATA_DIR.mkdir(exist_ok=True)

CSV_PATH = OUT_DIR / "air_quality_records_delhi_ncr.csv"

# environment/config keys
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY", "").strip()
MONGO_URI = os.getenv("MONGO_URI", "").strip()  # optional

if not RAPIDAPI_KEY:
    raise SystemExit("ERROR: Set RAPIDAPI_KEY environment variable (RapidAPI key).")

HEADERS = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": HOST,
    "Accept": "application/json",
}

# Retry/backoff config
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT = 20
SLEEP_BETWEEN_REQUESTS = 0.5  # small gap between calls (increase if hitting 429)

# Mongo config
DB_NAME = "air_quality_db"
COLLECTION_NAME = "measurements"

# -----------------------------------------------------------------------------
def fetch_point(lat, lon, start_date=None, end_date=None):
    """Fetch single lat/lon with retries + backoff. Optionally with date range for historical data."""
    params = {"lat": str(lat), "lon": str(lon)}
    
    # Add date range if provided (format: YYYY-MM-DD)
    if start_date:
        params["start"] = start_date
    if end_date:
        params["end"] = end_date
    
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        attempt += 1
        try:
            resp = requests.get(BASE_URL + ENDPOINT, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT)
        except RequestException as e:
            wait = 2 ** attempt
            print(f"[{lat:.4f},{lon:.4f}] RequestError attempt {attempt}: {e} — waiting {wait}s")
            time.sleep(wait)
            continue

        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                print(f"[{lat:.4f},{lon:.4f}] Non-JSON response; returning raw text.")
                return {"_raw_text": resp.text}
        elif resp.status_code == 429:
            wait = 2 ** attempt
            print(f"[{lat:.4f},{lon:.4f}] HTTP 429 rate-limited. Backing off {wait}s (attempt {attempt})")
            time.sleep(wait)
            continue
        else:
            print(f"[{lat:.4f},{lon:.4f}] HTTP {resp.status_code}: {resp.text[:200]}")
            # for 4xx/5xx break after showing. We won't retry infinitely for e.g. 401.
            break
    return None

def save_json(data, lat, lon):
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = OUT_DIR / f"delhi_ncr_{lat:.4f}_{lon:.4f}_{ts}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return filename

def append_records_to_csv(records, city_name=None, lat=None, lon=None):
    if not records:
        return None
    df = pd.json_normalize(records)
    # Add location information
    if city_name:
        df['city_name'] = city_name
    if lat is not None:
        df['latitude'] = lat
    if lon is not None:
        df['longitude'] = lon
    # If CSV exists, append without header
    if CSV_PATH.exists():
        df.to_csv(CSV_PATH, mode="a", index=False, header=False)
    else:
        df.to_csv(CSV_PATH, index=False)
    # flush to disk
    print(f"CSV appended: {len(df)} rows -> {CSV_PATH}")
    return df

def connect_mongo(uri):
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        print("MongoDB connection OK")
        return client
    except errors.PyMongoError as e:
        print("Mongo connection failed:", e)
        return None

def ensure_index_and_upsert(col, rec):
    # Attempt to use timestamp+lat+lon as unique key
    ts = rec.get("timestamp_utc") or rec.get("timestamp") or rec.get("time")
    lat = rec.get("location", {}).get("lat") if isinstance(rec.get("location"), dict) else None
    lon = rec.get("location", {}).get("lon") if isinstance(rec.get("location"), dict) else None
    filter_q = {}
    if ts: filter_q["timestamp_utc"] = ts
    if lat is not None: filter_q["location.lat"] = lat
    if lon is not None: filter_q["location.lon"] = lon
    if not filter_q:
        # fallback unique key
        filter_q = {"_generated_id": rec.get("id") or (str(ts) + "_" + str(lat) + "_" + str(lon))}
        rec["_generated_id"] = filter_q["_generated_id"]
    # upsert
    try:
        col.replace_one(filter_q, rec, upsert=True)
        return True
    except Exception as e:
        print("Mongo upsert error:", e)
        return False

# ----------------- main flow -----------------
def main():
    total_calls = 0
    success_calls = 0
    total_records = 0

    mongo_client = None
    mongo_col = None
    if MONGO_URI:
        mongo_client = connect_mongo(MONGO_URI)
        if mongo_client:
            mongo_col = mongo_client[DB_NAME][COLLECTION_NAME]
            # create unique index to avoid duplicates (ignore errors if already exists)
            try:
                mongo_col.create_index([("timestamp_utc",1), ("location.lat",1), ("location.lon",1)], unique=True, name="u_time_lat_lon")
            except Exception as e:
                pass

    lat = LAT_MIN
    lat_steps = []
    # build list of latitudes to avoid float accumulation issues
    cur = LAT_MIN
    while cur <= LAT_MAX + 1e-9:
        lat_steps.append(round(cur,6))
        cur += GRID_STEP

    lon_steps = []
    cur = LON_MIN
    while cur <= LON_MAX + 1e-9:
        lon_steps.append(round(cur,6))
        cur += GRID_STEP

    # Calculate date range for historical data (2-3 years back)
    end_date = datetime.now(timezone.utc)
    start_date = end_date - relativedelta(years=YEARS_BACK)
    
    # Format dates as YYYY-MM-DD for API
    start_date_str = start_date.strftime("%Y-%m-%d")
    end_date_str = end_date.strftime("%Y-%m-%d")
    
    print(f"Fetching historical data from {start_date_str} to {end_date_str} ({YEARS_BACK} years)")
    print(f"Grid size: {len(lat_steps)} lat x {len(lon_steps)} lon = {len(lat_steps)*len(lon_steps)} points")
    print("Beginning fetch... (this may take time depending on grid and rate limits)")

    for la in lat_steps:
        for lo in lon_steps:
            total_calls += 1
            print(f"Fetching point {total_calls}: lat={la:.4f}, lon={lo:.4f} ...", end=" ")
            # Fetch with date range for historical data
            data = fetch_point(la, lo, start_date=start_date_str, end_date=end_date_str)
            if data is None:
                print("FAILED")
                time.sleep(SLEEP_BETWEEN_REQUESTS)
                continue
            # Save raw JSON for traceability
            saved = save_json(data, la, lo)
            print("OK ->", saved.name)
            success_calls += 1

            # try to get records list (common pattern: data['data'] is list)
            records = None
            city_name = None
            if isinstance(data, dict):
                records = data.get("data")
                city_name = data.get("city_name")
                # if top-level is already a list, treat it as records
                if isinstance(data, list):
                    records = data
            # normalize: if records is list of dicts, append to CSV and to Mongo
            if isinstance(records, list) and records:
                df = append_records_to_csv(records, city_name=city_name, lat=la, lon=lo)
                total_records += len(records)
                if mongo_col:
                    for rec in records:
                        ensure_index_and_upsert(mongo_col, rec)
            else:
                # If there is a single object, treat it as single record
                if isinstance(data, dict) and data:
                    city_name = data.get("city_name")
                    # append dict as one record
                    df = append_records_to_csv([data], city_name=city_name, lat=la, lon=lo)
                    total_records += 1
                    if mongo_col:
                        ensure_index_and_upsert(mongo_col, data)

            time.sleep(SLEEP_BETWEEN_REQUESTS)  # small gap between requests; increase if needed

    print("\n--- DATA FETCH COMPLETE ---")
    print(f"Total points tried: {total_calls}")
    print(f"Successful API calls: {success_calls}")
    print(f"Total records written to CSV (approx): {total_records}")
    print("CSV path:", CSV_PATH)
    print("\nTo create aggregates, run: python create_aggregates.py")
    print("This will create daily and monthly data organized by month and city in 'aggregate_data/' folder")
    if mongo_client:
        print("MongoDB: data upsert attempted to", DB_NAME, ".", COLLECTION_NAME)

if __name__ == "__main__":
    main()
