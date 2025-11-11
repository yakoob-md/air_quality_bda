# download_delhi_north_recent_rate_limited.py
"""
Rate-limit-aware downloader for recent OpenAQ data (Delhi NCR + nearby).
- Conservative defaults to avoid 429s
- Watches X-Ratelimit-Remaining and X-Ratelimit-Reset when present
- PROBE only selected parameters (pm25/pm10/no2) to reduce traffic
- TEST_MODE by default (first center, latest month)
"""

import os, time, json, math, requests
from datetime import datetime, timedelta, timezone
from dateutil.relativedelta import relativedelta
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
if not API_KEY:
    raise SystemExit("Set OPENAQ_API_KEY in .env (rotate the key you exposed earlier).")

HEADERS = {"X-API-Key": API_KEY}
LOCATIONS_URL = "https://api.openaq.org/v3/locations"
SENSOR_MEASUREMENTS = "https://api.openaq.org/v3/sensors/{sensor_id}/measurements"

OUTDIR = "data"
os.makedirs(OUTDIR, exist_ok=True)

# region centers (you can edit)
CENTERS = [
    ("new_delhi", 28.644800, 77.216721),
    ("noida", 28.535517, 77.391029),
    ("gurugram", 28.457523, 77.026344),
    ("ghaziabad", 28.667856, 77.449791),
    ("faridabad", 28.411200, 77.313200),
    ("meerut", 28.9845, 77.7064),
    ("sonipat", 28.9944, 77.0141),
    ("panipat", 29.3909, 76.9635),
    ("rohtak", 28.8955, 76.6066),
    ("rewari", 28.1976, 76.6171),
    ("alwar", 27.5600, 76.6250),
    ("mathura", 27.4924, 77.6737),
]

# conservative defaults
RADIUS_M = 20000           # 20 km
PROBE_MONTHS = 6           # how many months back to probe
PROBE_LIMIT = 1            # tiny probe to check existence
FETCH_LIMIT = 1000         # max page size when fetching real data
SLEEP_BETWEEN_REQUESTS = 2.0  # seconds between fetch requests (increase to be safer)
SLEEP_BETWEEN_PROBES = 0.2    # seconds between probe requests (reduced for speed)
MAX_429_RETRIES = 4
MAX_TOTAL_RETRIES = 4
TEST_MODE = True           # True = run only first center and latest month
TEST_CENTER_INDEX = 0
TEST_MONTHS = 1            # months to run in test mode (latest N months)
SKIP_PROBING = True        # If True, fetch all sensors without probing (faster but may fetch empty sensors)

# filter parameters (only probe/fetch these). Keep as list of parameter names.
PARAM_FILTER = {"pm25", "pm10", "no2"}  # change if you need more/fewer parameters


# ---------- helper functions ----------
def now_utc():
    return datetime.now(timezone.utc)

def log_with_time(msg):
    """Print message with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")

def month_list_recent(n):
    now = now_utc()
    # Start from previous month (most recent complete month) since current month may be incomplete
    # Go back 1 month to get the most recent complete month
    current = datetime(now.year, now.month, 1, tzinfo=timezone.utc) - relativedelta(months=1)
    months = [current - relativedelta(months=i) for i in range(n)]
    return sorted(months)

def safe_get_headers_info(resp):
    """Return tuple (remaining:int or None, reset_seconds:int or None)"""
    if not resp:
        return None, None
    rem = resp.headers.get("X-Ratelimit-Remaining")
    reset = resp.headers.get("X-Ratelimit-Reset")
    try:
        rem_i = int(rem) if rem is not None else None
    except:
        rem_i = None
    try:
        reset_i = int(reset) if reset is not None else None
    except:
        reset_i = None
    return rem_i, reset_i

def sleep_respecting_rate(rem, reset):
    """If remaining is low, wait until reset + small buffer"""
    if rem is None or reset is None:
        return
    if rem <= 3:
        wait = reset + 3
        print(f"Rate header shows only {rem} remaining; sleeping {wait}s")
        time.sleep(wait)

def request_with_backoff(url, params=None, headers=None):
    """General GET with backoff that respects Retry-After and X-ratelimit headers."""
    attempt = 0
    backoff = 1.0
    while attempt < MAX_TOTAL_RETRIES:
        attempt += 1
        try:
            r = requests.get(url, params=params, headers=headers, timeout=40)
        except requests.RequestException as e:
            if attempt == MAX_TOTAL_RETRIES:  # Only log on final attempt
                log_with_time(f"Request exception after {attempt} attempts: {e}")
            time.sleep(backoff)
            backoff *= 2
            continue

        # if rate-limited
        if r.status_code == 429:
            ra = r.headers.get("Retry-After")
            if ra:
                try:
                    wait = int(ra) + 1
                except:
                    wait = backoff + 2
            else:
                wait = backoff + 2
            if attempt < MAX_TOTAL_RETRIES:  # Don't log every 429, too noisy
                pass  # Silent retry
            time.sleep(wait)
            backoff *= 2
            continue

        # server errors (5xx)
        if 500 <= r.status_code < 600:
            if attempt == MAX_TOTAL_RETRIES:  # Only log on final attempt
                log_with_time(f"Server error {r.status_code} after {attempt} attempts")
            time.sleep(backoff)
            backoff *= 2
            continue

        # success or client error (4xx other than 429): return response (caller handles 4xx)
        return r

    # Only log final failure
    log_with_time(f"Failed after {MAX_TOTAL_RETRIES} attempts: {url}")
    if params:
        log_with_time(f"  Params: {params}")
    return None

# ---------- main logic ----------
def find_locations_for_center(lat, lon, radius):
    params = {"coordinates": f"{lat},{lon}", "radius": radius, "limit": 1000}
    r = request_with_backoff(LOCATIONS_URL, params=params, headers=HEADERS)
    if not r:
        log_with_time(f"Locations request failed after retries for {lat},{lon}")
        return []
    if r.status_code != 200:
        log_with_time(f"Locations fetch failed: HTTP {r.status_code}")
        log_with_time(f"Response: {r.text[:500]}")
        return []
    try:
        j = r.json()
    except json.JSONDecodeError as e:
        log_with_time(f"JSON decode error for locations: {e}")
        log_with_time(f"Response text: {r.text[:500]}")
        return []
    results = j.get("results", [])
    if not results:
        log_with_time(f"Warning: No results in locations response. Full response keys: {list(j.keys())}")
    return results

def sensor_has_data(sensor_id, df_iso, dt_iso):
    url = SENSOR_MEASUREMENTS.format(sensor_id=sensor_id)
    # Try camelCase first (OpenAQ v3 standard)
    params = {"datetimeFrom": df_iso, "datetimeTo": dt_iso, "limit": PROBE_LIMIT, "page": 1}
    r = request_with_backoff(url, params=params, headers=HEADERS)
    if not r:
        return False
    # If 422 (Unprocessable), try snake_case
    if r.status_code == 422:
        params = {"datetime_from": df_iso, "datetime_to": dt_iso, "limit": PROBE_LIMIT, "page": 1}
        r = request_with_backoff(url, params=params, headers=HEADERS)
        if not r:
            return False
    if r.status_code != 200:
        # Don't print for expected errors (404 = sensor doesn't exist, 422 = bad params)
        return False
    try:
        j = r.json()
    except json.JSONDecodeError:
        return False
    results = j.get("results", [])
    return bool(results)

def fetch_sensor_all_pages(sensor_id, df_iso, dt_iso):
    out = []
    page = 1
    param_format = "camelCase"  # Track which format works
    while True:
        url = SENSOR_MEASUREMENTS.format(sensor_id=sensor_id)
        if param_format == "camelCase":
            params = {"datetimeFrom": df_iso, "datetimeTo": dt_iso, "limit": FETCH_LIMIT, "page": page}
        elif param_format == "snake_case":
            params = {"datetime_from": df_iso, "datetime_to": dt_iso, "limit": FETCH_LIMIT, "page": page}
        else:  # no_date
            params = {"limit": FETCH_LIMIT, "page": page}
        r = request_with_backoff(url, params=params, headers=HEADERS)
        if not r:
            # If request_with_backoff returns None, all retries failed
            # Try without date parameters as fallback
            if page == 1 and param_format == "camelCase":
                log_with_time(f"  All retries failed for sensor {sensor_id}, trying without date filters...")
                params_no_date = {"limit": FETCH_LIMIT, "page": page}
                r = request_with_backoff(url, params=params_no_date, headers=HEADERS)
                if r and r.status_code == 200:
                    # Success without date filter - continue with this approach
                    param_format = "no_date"
                else:
                    log_with_time(f"  Failed fetch for sensor {sensor_id} page {page} after retries.")
                    break
            else:
                log_with_time(f"  Failed fetch for sensor {sensor_id} page {page} after retries.")
                break
        # If 422 on first page, try snake_case format
        elif r.status_code == 422 and page == 1 and param_format == "camelCase":
            log_with_time(f"  HTTP 422 for sensor {sensor_id}, trying snake_case format...")
            param_format = "snake_case"
            continue
        elif r.status_code != 200:
            error_msg = r.text[:300] if hasattr(r, 'text') else str(r)
            log_with_time(f"  HTTP {r.status_code} for sensor {sensor_id} page {page}: {error_msg}")
            # If it's a 400/404, the sensor might not exist or have data - continue to next sensor
            if r.status_code in (400, 404):
                break
            # For other errors, also break to avoid infinite loops
            break
        try:
            j = r.json()
        except json.JSONDecodeError as e:
            log_with_time(f"  JSON decode error for sensor {sensor_id} page {page}: {e}")
            log_with_time(f"  Response text: {r.text[:500]}")
            break
        results = j.get("results", [])
        if not results:
            break
        out.extend(results)
        # Show progress for multi-page fetches
        meta = j.get("meta", {})
        found = meta.get("found", 0)
        limit = meta.get("limit", FETCH_LIMIT)
        # Convert to int if string
        try:
            found = int(found) if found is not None else 0
        except (ValueError, TypeError):
            found = 0
        try:
            limit = int(limit) if limit is not None else FETCH_LIMIT
        except (ValueError, TypeError):
            limit = FETCH_LIMIT
        if found > 0:
            log_with_time(f"    Page {page}: {len(results)} records (total so far: {len(out)}, estimated total: {found})")
        if page * limit >= found:
            break
        # watch rate headers and sleep slightly if remaining low
        rem, reset = safe_get_headers_info(r)
        sleep_respecting_rate(rem, reset)
        page += 1
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    return out

def normalize_record(rec, sid, location):
    # Handle date - API v3 uses 'period' instead of 'date'
    # Try 'date' first (for backward compatibility), then 'period'
    date = rec.get("date") or {}
    period = rec.get("period") or {}
    
    date_utc = None
    date_local = None
    
    # Try date field first
    if isinstance(date, str):
        date_utc = date
    elif isinstance(date, dict):
        date_utc = date.get("utc")
        date_local = date.get("local")
    
    # If no date, try period field (OpenAQ v3 format)
    if not date_utc and period:
        if isinstance(period, dict):
            # Period can have 'from' and 'to' or 'utc' and 'local'
            date_utc = period.get("utc") or period.get("from")
            date_local = period.get("local") or period.get("to")
        elif isinstance(period, str):
            date_utc = period
    
    # Handle coordinates
    coords = rec.get("coordinates") or {}
    if isinstance(coords, dict):
        lat = coords.get("latitude")
        lon = coords.get("longitude")
    else:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
    
    # Handle parameter - can be dict with name/id, or string, or int
    param_field = rec.get("parameter")
    param = None
    if isinstance(param_field, dict):
        param = param_field.get("name") or param_field.get("id") or str(param_field.get("id", ""))
    elif param_field is not None:
        param = str(param_field)
    
    return {
        "id": rec.get("id"),
        "sensor_id": sid,
        "location_id": location.get("id"),
        "location_name": location.get("name"),
        "parameter": param,
        "value": rec.get("value"),
        "unit": rec.get("unit"),
        "date_utc": date_utc,
        "date_local": date_local,
        "latitude": lat,
        "longitude": lon,
        "country": rec.get("country") or (location.get("country") or {}).get("code") if isinstance(location.get("country"), dict) else location.get("country"),
        "attribution": rec.get("attribution") or location.get("attribution"),
        "raw": rec
    }

def write_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

def process_center(center_name, lat, lon, radius, months_back):
    start_time = time.time()
    log_with_time(f"\n=== Center: {center_name} ===")
    log_with_time(f"Fetching locations for {center_name}...")
    locations = find_locations_for_center(lat, lon, radius)
    log_with_time(f"Found {len(locations)} locations.")
    if not locations:
        log_with_time(f"No locations found for {center_name}. Check coordinates and radius.")
        return

    # build list of sensors but only keep sensors with parameter in PARAM_FILTER
    loc_sensors = {}
    total_sensors = 0
    for loc in locations:
        loc_id = loc.get("id")
        sensors = []
        for s in (loc.get("sensors") or []):
            total_sensors += 1
            param = s.get("parameter")
            pname = None
            if isinstance(param, dict):
                pname = param.get("name")
            else:
                pname = param
            if pname and pname.lower() in PARAM_FILTER:
                sensors.append(s)
        # fall back: if no sensors filtered but user wants to attempt everything, comment next line.
        if sensors:
            loc_sensors[loc_id] = {"location": loc, "sensors": sensors}
    
    filtered_count = sum(len(info['sensors']) for info in loc_sensors.values())
    log_with_time(f"Total sensors found: {total_sensors}, filtered to {filtered_count} sensors matching {PARAM_FILTER}")
    if not loc_sensors:
        log_with_time(f"No sensors found matching parameters {PARAM_FILTER} for {center_name}.")
        return

    months = month_list_recent(months_back)
    for m in months:
        df = datetime(m.year, m.month, 1, tzinfo=timezone.utc)
        dt = df + relativedelta(months=1)
        df_iso = df.strftime("%Y-%m-%dT%H:%M:%SZ")
        dt_iso = (dt - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        month_name = df.strftime("%Y-%m")
        log_with_time(f"\n-- Month {month_name}: {df_iso} -> {dt_iso}")

        # probe sensors quickly to find those with any data
        sensors_to_fetch = []
        total_to_probe = sum(len(info['sensors']) for info in loc_sensors.values())
        
        if SKIP_PROBING:
            # Skip probing, just fetch all sensors
            log_with_time(f"Skipping probe - will fetch all {total_to_probe} sensors...")
            for loc_id, info in loc_sensors.items():
                loc = info["location"]
                for s in info["sensors"]:
                    sid = s.get("id")
                    if sid:
                        sensors_to_fetch.append((sid, loc))
        else:
            probed = 0
            probe_start = time.time()
            last_progress_time = probe_start
            log_with_time(f"Probing {total_to_probe} sensors for data in {month_name}...")
            for loc_id, info in loc_sensors.items():
                loc = info["location"]
                for s in info["sensors"]:
                    sid = s.get("id")
                    if not sid:
                        continue
                    probed += 1
                    # Show progress every 20 sensors or every 3 seconds
                    current_time = time.time()
                    if probed % 20 == 0 or (current_time - last_progress_time) >= 3:
                        elapsed = current_time - probe_start
                        rate = probed / elapsed if elapsed > 0 else 0
                        remaining = total_to_probe - probed
                        eta = remaining / rate if rate > 0 else 0
                        log_with_time(f"  Probed {probed}/{total_to_probe} sensors ({elapsed:.1f}s, ~{eta:.0f}s remaining)...")
                        last_progress_time = current_time
                    try:
                        if sensor_has_data(sid, df_iso, dt_iso):
                            sensors_to_fetch.append((sid, loc))
                    except Exception as e:
                        log_with_time(f"Probe exception for sensor {sid}: {e}")
                    time.sleep(SLEEP_BETWEEN_PROBES)  # configurable gap for probe
            elapsed_total = time.time() - probe_start
            log_with_time(f"✓ Probed {probed} sensors in {elapsed_total:.1f}s; {len(sensors_to_fetch)} sensors have data for {month_name}")

        if not sensors_to_fetch:
            log_with_time("No sensors with data. Skipping month file.")
            continue

        # fetch data for each sensor, dedupe by measurement id or composite key
        dedupe = {}
        total_raw = 0
        skip_count = 0
        fetch_start = time.time()
        for idx, (sid, loc) in enumerate(sensors_to_fetch, 1):
            elapsed = time.time() - fetch_start
            progress_pct = (idx / len(sensors_to_fetch)) * 100
            log_with_time(f" Fetching sensor {idx}/{len(sensors_to_fetch)} ({progress_pct:.1f}%): {sid} at '{loc.get('name')}' (elapsed: {elapsed:.1f}s)...")
            recs = fetch_sensor_all_pages(sid, df_iso, dt_iso)
            total_raw += len(recs)
            if not recs:
                skip_count += 1
                log_with_time(f"  ⚠ No records returned for sensor {sid}")
            else:
                log_with_time(f"  ✓ Got {len(recs)} raw records from sensor {sid}")
            skipped_normalize = 0
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                mid = rec.get("id")
                # Try to get date and parameter for key generation
                date_obj = rec.get("date") or {}
                period_obj = rec.get("period") or {}
                param_obj = rec.get("parameter")
                if isinstance(param_obj, dict):
                    param_name = param_obj.get("name") or param_obj.get("id")
                else:
                    param_name = param_obj
                # Try date first, then period
                if isinstance(date_obj, dict):
                    date_utc = date_obj.get("utc")
                elif isinstance(period_obj, dict):
                    date_utc = period_obj.get("utc") or period_obj.get("from")
                else:
                    date_utc = None
                key = str(mid) if mid is not None else f"{sid}-{date_utc}-{param_name}-{rec.get('value')}"
                if key in dedupe:
                    continue
                norm = normalize_record(rec, sid, loc)
                # sanity: ensure date_utc and parameter exist
                if not norm.get("date_utc") or not norm.get("parameter"):
                    skipped_normalize += 1
                    # Debug: log first few failures to see what's wrong
                    if skipped_normalize <= 2:
                        log_with_time(f"  ⚠ Skipped record - missing date_utc or parameter. Record keys: {list(rec.keys())[:10]}")
                        if "date" in rec:
                            log_with_time(f"     date type: {type(rec.get('date'))}, value: {rec.get('date')}")
                        if "period" in rec:
                            log_with_time(f"     period type: {type(rec.get('period'))}, value: {rec.get('period')}")
                        if "parameter" in rec:
                            log_with_time(f"     parameter type: {type(rec.get('parameter'))}, value: {rec.get('parameter')}")
                    continue
                dedupe[key] = norm
            if skipped_normalize > 0:
                log_with_time(f"  ⚠ Skipped {skipped_normalize} records during normalization (missing required fields)")

        if not dedupe:
            log_with_time("After fetching all sensors, no usable records were obtained. Skipping.")
            continue

        out_file = f"{OUTDIR}/{center_name}_{month_name}.jsonl"
        out_path = os.path.join(OUTDIR, f"{center_name}_{month_name}.jsonl")
        write_jsonl(out_path, dedupe.values())
        elapsed_total = time.time() - start_time
        file_size = os.path.getsize(out_path) / (1024 * 1024)  # Size in MB
        log_with_time(f"✓✓✓ WROTE {len(dedupe)} deduped records to {out_path} ({file_size:.2f} MB)")
        log_with_time(f"   Raw fetched: {total_raw}, Skipped sensors: {skip_count}, Total time: {elapsed_total:.1f}s")

def main():
    script_start = time.time()
    log_with_time("=" * 60)
    log_with_time("Starting OpenAQ data fetch")
    log_with_time(f"TEST_MODE: {TEST_MODE}")
    if TEST_MODE:
        log_with_time(f"Running in TEST mode: {TEST_MONTHS} month(s), center index {TEST_CENTER_INDEX}")
    log_with_time("=" * 60)
    months_back = TEST_MONTHS if TEST_MODE else PROBE_MONTHS
    centers = [CENTERS[TEST_CENTER_INDEX]] if TEST_MODE else CENTERS
    for center_name, lat, lon in centers:
        process_center(center_name, lat, lon, RADIUS_M, months_back)
    total_elapsed = time.time() - script_start
    log_with_time("=" * 60)
    log_with_time(f"✓✓✓ Completed in {total_elapsed:.1f} seconds. Check data/ for output files.")
    log_with_time("=" * 60)

if __name__ == "__main__":
    main()
