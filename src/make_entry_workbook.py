"""Create data/private/listings.xlsx - the data-entry workbook (dropdowns + instructions).
Usage:  python src/make_entry_workbook.py   (will not overwrite an existing file)
"""
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

OUT = C.DATA / "private" / "listings.xlsx"
COLS = [  # (column, width, help text)
    ("ilan_no", 14, "İlan No (number shown on the listing)"),
    ("ilan_tarihi", 12, "İlan Tarihi, YYYY-MM-DD"),
    ("url", 40, "Full link of the listing"),
    ("collection_date", 13, "Date YOU recorded it, YYYY-MM-DD"),
    ("coords", 22, "PASTE '39.791234, 32.804567' from Google Maps (fills lat/lon)"),
    ("latitude", 11, "optional if coords filled"),
    ("longitude", 11, "optional if coords filled"),
    ("imar_durumu", 16, "choose from list"),
    ("m2", 9, "parcel area, number only"),
    ("fiyat_tl", 14, "price TL, number only"),
    ("kaks_emsal", 10, "e.g. 1.20 or empty"),
    ("gabari", 9, "e.g. 9.50 or empty"),
    ("tapu_durumu", 16, "choose from list"),
    ("kimden", 18, "choose from list"),
    ("mahalle", 16, "optional"),
    ("ada", 7, "optional (Ada No)"),
    ("parsel", 7, "optional (Parsel No)"),
    ("collector", 12, "your name (who entered it)"),
    ("notes", 25, "optional"),
]


def main():
    if OUT.exists():
        import pandas as pd
        filled = pd.read_excel(OUT, sheet_name="listings", dtype=str, skiprows=[1]).dropna(how="all").shape[0]
        if "--force" not in sys.argv or filled > 0:
            sys.exit(f"{OUT} already exists ({filled} filled rows) - not overwritten. "
                     "Use --force to rebuild an EMPTY workbook (close Excel first).")
        OUT.unlink()
    wb = Workbook()
    ws = wb.active
    ws.title = "listings"
    head = PatternFill("solid", fgColor="1A6E3A")
    for i, (c, w, h) in enumerate(COLS, 1):
        cell = ws.cell(1, i, c)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), head
        hc = ws.cell(2, i, h)
        hc.font, hc.alignment = Font(italic=True, color="777777", size=8), Alignment(wrap_text=True)
        ws.column_dimensions[cell.column_letter].width = w
    ws.freeze_panes = "A3"
    # lists sheet for dropdowns
    ls = wb.create_sheet("lists")
    for j, (name, vals) in enumerate([("imar", C.IMAR_CLASSES), ("tapu", C.TAPU_CLASSES),
                                      ("kimden", C.KIMDEN_CLASSES)], 1):
        ls.cell(1, j, name)
        for k, v in enumerate(vals, 2):
            ls.cell(k, j, v)
    col = {c: ws.cell(1, i).column_letter for i, (c, _, _) in enumerate(COLS, 1)}
    for c, ref in [("imar_durumu", f"lists!$A$2:$A${len(C.IMAR_CLASSES) + 1}"),
                   ("tapu_durumu", f"lists!$B$2:$B${len(C.TAPU_CLASSES) + 1}"),
                   ("kimden", f"lists!$C$2:$C${len(C.KIMDEN_CLASSES) + 1}")]:
        dv = DataValidation(type="list", formula1=ref, allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{col[c]}3:{col[c]}2000")
    lon0, lat0, lon1, lat1 = C.BBOX
    for c, lo, hi in [("latitude", lat0, lat1), ("longitude", lon0, lon1)]:
        dv = DataValidation(type="decimal", operator="between", formula1=str(lo), formula2=str(hi),
                            showErrorMessage=True, errorTitle="Outside study area",
                            error=f"{c} must be between {lo} and {hi} ({C.STUDY_AREA_NAME})")
        ws.add_data_validation(dv); dv.add(f"{col[c]}3:{col[c]}2000")
    for c in ("m2", "fiyat_tl"):
        dv = DataValidation(type="decimal", operator="greaterThan", formula1="0", showErrorMessage=True,
                            error="Positive number only (no 'TL', no dots)")
        ws.add_data_validation(dv); dv.add(f"{col[c]}3:{col[c]}2000")
    # live check column: unit price
    ws.cell(1, len(COLS) + 1, "unit_tl_m2 (auto)").font = Font(bold=True)
    L = ws.cell(1, len(COLS) + 1).column_letter
    for r in range(3, 1001):
        ws[f"{L}{r}"] = f'=IF(AND({col["m2"]}{r}>0,{col["fiyat_tl"]}{r}>0),ROUND({col["fiyat_tl"]}{r}/{col["m2"]}{r},0),"")'
    ws.column_dimensions[L].width = 15
    # instructions
    ins = wb.create_sheet("HOW TO", 0)
    text = [
        "HOW TO FILL THIS WORKBOOK (one row = one 'Satılık Arsa' listing, start at row 3 of sheet 'listings')",
        "",
        "1. Open a publicly visible Satılık Arsa listing in " + C.STUDY_AREA_NAME + " in your browser (manually - no bots).",
        "2. Copy İlan No, İlan Tarihi, URL, İmar Durumu, m², Fiyat, Kaks (Emsal), Gabari, Tapu Durumu, Kimden.",
        "   Numbers: type plain numbers  (fiyat 6250000, not '6.250.000 TL'; emsal 1.20).",
        "   If emsal / gabari says 'Belirtilmemiş' or 'Serbest', leave the cell EMPTY.",
        "3. Coordinates (latitude / longitude):",
        "   a) Open the listing's 'Konum' map, find the same spot on Google Maps, RIGHT-CLICK the parcel centre ->",
        "      the first menu line is 'lat, lon' -> click to copy -> paste it as it is into the 'coords' column.",
        "   b) BEST: if the listing shows Ada / Parsel, search it on parselsorgu.tkgm.gov.tr (TKGM Parsel Sorgu),",
        "      it shows the exact parcel - right-click its centre on Google Maps as above. Fill ada / parsel too.",
        "4. NEVER record seller names or phone numbers.",
        "5. Skip duplicates (same land posted twice), listings without price or m², and 'Satılık Arsa' outside the area.",
        "6. collection_date = the day you recorded it. Keep the whole collection within about 2 months.",
        "7. The grey column 'unit_tl_m2 (auto)' checks your typing: an unusual value usually means a typo.",
        "",
        f"Target: ≥ 300 rows total. Two people -> ~150 each, ~20 per day = 1 week.",
        "Tip: work in ONE shared copy (Google Sheets: File > Import this xlsx) and download it back as .xlsx at the end.",
        "Save as data/private/listings.xlsx and run:  python run_pipeline.py",
        "This file is PRIVATE (git-ignored). Never upload it to GitHub.",
    ]
    for i, t in enumerate(text, 1):
        ins.cell(i, 1, t).font = Font(bold=(i == 1), size=12 if i == 1 else 11)
    ins.column_dimensions["A"].width = 120
    wb.save(OUT)
    print("created", OUT)


if __name__ == "__main__":
    main()
