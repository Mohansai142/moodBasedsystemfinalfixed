"""
Script to download all mudra images locally to static/mudras/
Run once: python scripts/download_mudra_images.py
"""
import os, json, requests, time
from pathlib import Path

MUDRAS_JSON = Path(__file__).parent.parent / "data" / "mudras.json"
OUTPUT_DIR  = Path(__file__).parent.parent / "static" / "mudras"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.google.com/"
}

# Fallback Wikimedia Commons URLs indexed by mudra name
WIKIMEDIA_FALLBACKS = {
    "Gyan Mudra":        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Gyan_Mudra.jpg/320px-Gyan_Mudra.jpg",
    "Prana Mudra":       "https://upload.wikimedia.org/wikipedia/commons/thumb/5/52/Prana_Mudra.jpg/320px-Prana_Mudra.jpg",
    "Vayu Mudra":        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Vayu_Mudra.jpg/320px-Vayu_Mudra.jpg",
    "Dhyana Mudra":      "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Dhyana_Mudra.jpg/320px-Dhyana_Mudra.jpg",
    "Anjali Mudra":      "https://upload.wikimedia.org/wikipedia/commons/thumb/2/22/Anjali_mudra.jpg/320px-Anjali_mudra.jpg",
    "Prithvi Mudra":     "https://www.artofliving.org/sites/default/files/styles/original_image/public/prithivi-mudra.jpg",
    "Apan Mudra":        "https://www.artofliving.org/sites/default/files/styles/original_image/public/apana-mudra.jpg",
    "Hakini Mudra":      "https://www.artofliving.org/sites/default/files/styles/original_image/public/hakini-mudra.jpg",
    "Surya Mudra":       "https://www.artofliving.org/sites/default/files/styles/original_image/public/surya-mudra-yoga.jpg",
    "Shuni Mudra":       "https://www.artofliving.org/sites/default/files/styles/original_image/public/shuni-mudra.jpg",
    "Uttarabodhi Mudra": "https://www.artofliving.org/sites/default/files/styles/original_image/public/uttarabodhi-mudra.jpg",
    "Padma Mudra":       "https://www.artofliving.org/sites/default/files/styles/original_image/public/padma-mudra.jpg",
    "Rudra Mudra":       "https://www.artofliving.org/sites/default/files/styles/original_image/public/rudra-mudra.jpg",
    "Varuna Mudra":      "https://www.artofliving.org/sites/default/files/styles/original_image/public/varuna-mudra.jpg",
    "Kubera Mudra":      "https://www.artofliving.org/sites/default/files/styles/original_image/public/kubera-mudra.jpg",
}

def download_image(url, dest_path):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200 and len(r.content) > 1000:
            dest_path.write_bytes(r.content)
            print(f"  [OK] Downloaded: {dest_path.name} ({len(r.content)//1024}KB)")
            return True
        else:
            print(f"  [FAIL] HTTP {r.status_code} | Size: {len(r.content)} bytes")
            return False
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False

with open(MUDRAS_JSON, encoding="utf-8") as f:
    mudras = json.load(f)

updated = False
for mudra in mudras:
    name  = mudra["name"]
    url   = mudra["image"]
    fname = name.lower().replace(" ", "_") + ".jpg"
    dest  = OUTPUT_DIR / fname

    print(f"\n--- {name} ---")

    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [SKIP] Already exists: {fname}")
    else:
        # Try primary URL first
        ok = download_image(url, dest)
        # Try Wikimedia/AoL fallback if primary failed
        if not ok and name in WIKIMEDIA_FALLBACKS:
            print(f"  Trying fallback URL...")
            ok = download_image(WIKIMEDIA_FALLBACKS[name], dest)
        if not ok:
            print(f"  [WARNING] Could not download image for {name}")
            dest.unlink(missing_ok=True)
            continue

    # Update JSON to local static path
    local_url = f"/static/mudras/{fname}"
    if mudra["image"] != local_url:
        mudra["image"] = local_url
        updated = True
    time.sleep(0.3)  # Be polite to servers

if updated:
    with open(MUDRAS_JSON, "w", encoding="utf-8") as f:
        json.dump(mudras, f, indent=2, ensure_ascii=False)
    print("\n[DONE] mudras.json updated with local image paths.")
else:
    print("\n[DONE] No changes needed.")

print(f"\nImages saved to: {OUTPUT_DIR}")
