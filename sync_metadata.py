"""Copy team names, student numbers, links and DOI from config.py into README.md,
.zenodo.json and CITATION.cff, so they are typed only once.
Usage:  python sync_metadata.py      (run again whenever config.py changes)
"""
import json
import re
from pathlib import Path

import config as C

ROOT = Path(__file__).resolve().parent


def split_name(full):
    parts = full.strip().split()
    return (" ".join(parts[:-1]) or parts[0], parts[-1])  # given names, family name


def block(text, tag, content):
    return re.sub(rf"<!--{tag}-->.*?<!--/{tag}-->", f"<!--{tag}-->{content}<!--/{tag}-->", text, flags=re.S)


# README ------------------------------------------------------------------
r = (ROOT / "README.md").read_text(encoding="utf-8")
doi_badge = (f"\n[![DOI](https://zenodo.org/badge/DOI/{C.ZENODO_DOI}.svg)](https://doi.org/{C.ZENODO_DOI})\n"
             f"[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)]({C.HOSTED_URL})\n")
team = "\n| Group member | Student number |\n|---|---|\n" + "".join(f"| {n} | {no} |\n" for n, no in C.STUDENTS)
links = (f"\n🌐 **Hosted system:** {C.HOSTED_URL}  \n📦 **Zenodo archive:** https://doi.org/{C.ZENODO_DOI}  \n"
         f"💻 **GitHub:** {C.GITHUB_URL}\n")
r = block(r, "BADGES", doi_badge)
r = block(r, "TEAM", team)
r = block(r, "LINKS", links)
r = block(r, "AREA", f"Study area: **{C.STUDY_AREA_NAME} (Türkiye)**.")
(ROOT / "README.md").write_text(r, encoding="utf-8")

# .zenodo.json --------------------------------------------------------------
z = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
z["creators"] = [{"name": f"{split_name(n)[1]}, {split_name(n)[0]}", "affiliation": "Karabük University"}
                 for n, _ in C.STUDENTS]
z["title"] = C.PROJECT_TITLE
(ROOT / ".zenodo.json").write_text(json.dumps(z, indent=2, ensure_ascii=False), encoding="utf-8")

# CITATION.cff --------------------------------------------------------------
authors = "".join(f"  - family-names: {split_name(n)[1]}\n    given-names: {split_name(n)[0]}\n"
                  f"    affiliation: Karabük University\n" for n, _ in C.STUDENTS)
cff = (f'cff-version: 1.2.0\nmessage: "If you use this software, please cite it via its Zenodo DOI."\n'
       f'title: "{C.PROJECT_TITLE}"\nauthors:\n{authors}doi: {C.ZENODO_DOI}\n'
       f'repository-code: "{C.GITHUB_URL}"\nurl: "{C.HOSTED_URL}"\nlicense: MIT\n'
       f'notes: "{C.COURSE}. Supervisor: {C.SUPERVISOR}"\n')
(ROOT / "CITATION.cff").write_text(cff, encoding="utf-8")

# LICENSE -----------------------------------------------------------------
lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
lic = re.sub(r"Copyright \(c\) .*", f"Copyright (c) 2026 {C.team_line()}", lic)
(ROOT / "LICENSE").write_text(lic, encoding="utf-8")

print("Synced:", C.team_line(), "| DOI", C.ZENODO_DOI, "|", C.HOSTED_URL)
placeholders = [s for s in ("Name Surname", "20xxxxxxxx", "XXXXXXX", "<user>", "<app-name>")
                if s in (ROOT / "config.py").read_text(encoding="utf-8")]
if placeholders:
    print("Still placeholders in config.py:", ", ".join(placeholders))
