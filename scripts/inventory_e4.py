"""Inventory reviewed E4 visit archives without extracting or publishing files."""
import csv
import hashlib
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/raw/empatica_e4"
REQUIRED = {"BVP.csv", "TEMP.csv", "EDA.csv", "HR.csv", "IBI.csv"}

def inventory(folder, sessions):
    dates = {}
    for s in sessions:
        dates.setdefault(s["session_date"],set()).add((s["part_id"],s["visit"]))
    result, seen = [], set()
    for path in sorted(folder.rglob("*.zip")):
        if path.parent != folder or not re.fullmatch(r"SL2201_E4_[0-9]{3}\.zip",path.name):
            raise ValueError("Check archive location and filename")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if len(names)!=len(set(names)) or REQUIRED-set(names):
                raise ValueError(f"{path.name} has duplicate or missing channels")
            if set(names)-REQUIRED-{"ACC.csv","tags.csv","info.txt"}:
                raise ValueError(f"Check extra entries in {path.name}")
            with z.open("BVP.csv") as f:
                day=datetime.fromtimestamp(float(f.readline()),timezone.utc).date().isoformat()
                if float(f.readline())!=64:
                    raise ValueError("Unexpected BVP rate")
            if day in seen or len(dates.get(day,()))!=1:
                raise ValueError(f"{path.name} cannot be matched to a unique visit day")
            seen.add(day)
            if z.testzip() is not None:
                raise ValueError(f"Corrupt ZIP in {path.name}")
        with path.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        result.append([path.name,path.stat().st_size,digest,"|".join(sorted(names))])
    return result

if __name__=="__main__":
    with (ROOT/"metadata/sessions.csv").open() as f:
        rows=inventory(FOLDER,csv.DictReader(f))
    manifest = FOLDER / "manifest.csv"
    previous = manifest.read_bytes() if manifest.exists() else None
    with manifest.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["archive","bytes","sha256","members"])
        w.writerows(rows)
    p=ROOT/"metadata/sources.csv"
    with p.open() as f:
        sources=list(csv.DictReader(f))
    raw,=[s for s in sources if s["source_id"]=="e4_raw"]
    raw["file_count"]=str(len(rows))
    if not (rows and previous == manifest.read_bytes() and raw["access"] == "Public on GitHub"):
        raw["access"]="Local inventory. Release status unverified" if rows else "Pending upload and release review"
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sources[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(sources)
    print(f"{len(rows)} archives inventoried for 44 visit days. No files uploaded.")
