"""
Copies a 5-year slice (2000-2004) of Esbjerg data into data/sample/
preserving the exact folder structure expected by main.py.
Run once from the repo root: python create_sample_data.py
"""
import shutil
from pathlib import Path

REPO_ROOT   = Path(__file__).resolve().parent
SRC_ROOT    = REPO_ROOT / "data" / "processed"
DST_ROOT    = REPO_ROOT / "data" / "sample" / "processed"
GEO_SRC     = REPO_ROOT / "data" / "geodata"
GEO_DST     = REPO_ROOT / "data" / "sample" / "geodata"
SAMPLE_YEARS = range(2000, 2005)
REGIONS     = [f"Region{i}.0" for i in range(1, 16)]

def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  copied {src.name}")

# sea level residuals
sla_src = SRC_ROOT / "sla_points" / "detide" / "02b_Esbjerg"
sla_dst = DST_ROOT / "sla_points" / "detide" / "02b_Esbjerg"
for f in sla_src.glob("*.csv"):
    if any(str(y) in f.name for y in SAMPLE_YEARS):
        copy(f, sla_dst / f.name)

# local wind at Esbjerg point
uv_point_src = SRC_ROOT / "ua_va_points" / "02b_Esbjerg"
uv_point_dst = DST_ROOT / "ua_va_points" / "02b_Esbjerg"
for f in uv_point_src.glob("*.csv"):
    if any(str(y) in f.name for y in SAMPLE_YEARS):
        copy(f, uv_point_dst / f.name)

# regional wind for all 15 regions
for region in REGIONS:
    reg_src = SRC_ROOT / "ua_va_regions" / "region_division_01" / region
    reg_dst = DST_ROOT / "ua_va_regions" / "region_division_01" / region
    for f in reg_src.glob("*.csv"):
        if any(str(y) in f.name for y in SAMPLE_YEARS):
            copy(f, reg_dst / f.name)

# geodata shapefiles (small, copy entirely)
if GEO_SRC.exists():
    shutil.copytree(GEO_SRC / "region_division_01",
                    GEO_DST / "region_division_01",
                    dirs_exist_ok=True)
    print("  copied geodata/region_division_01/")

print("\nSample data created in data/sample/")
