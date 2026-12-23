"""Write references.json, the papers behind the method list, from their Crossref records.

It needs the internet, so run it by hand after adding a DOI to methods.json:
python tests/make_references.py ../deepbatch-r/inst
References that are already in the file stay as they are.
"""
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).parents[1] / "src" / "deepbatch"
# Slips in the Crossref records, corrected after PubMed.
SLIPS = {"10.15252/msb.202110240": ("MSB202110240", "e10240"), "10.1038/nprot.2011.335": ("Joshau", "Joshua"),
         "10.1111/j.1442-9993.1993.tb00438.x": ("CLARKE", "Clarke")}


def fetch(doi):
    with urlopen("https://api.crossref.org/works/" + quote(doi, safe=""), timeout=60) as answer:
        text = answer.read().decode()
    time.sleep(0.5)
    return json.loads(text.replace(*SLIPS.get(doi, ("", ""))))["message"]


def clean(text):
    return " ".join(text.replace("\u2010", "-").split())


def short_name(a):
    first = "".join(w[0] for w in re.split(r"[\s.-]+", clean(a.get("given", ""))) if w).upper()
    return a.get("name") or " ".join(filter(None, (a["family"], first, a.get("suffix"))))


def long_name(a):
    first = clean(a.get("given", "").replace(".", ". ")).replace(". -", ".-")
    return f"{{{a['name']}}}" if "name" in a else ", ".join(filter(None, (a["family"], a.get("suffix"), first)))


def reference(doi, r, used):
    """Text and BibTeX for one record. Books and chapters carry an ISBN."""
    people = sorted(r["author"], key=lambda a: "name" in a)
    book = "ISBN" in r
    title, where = clean(r["title"][0]).rstrip("."), clean(r["container-title"][-1])
    year = r.get("published-print", r["issued"])["date-parts"][0][0]
    volume, issue = r.get("volume", ""), r.get("issue", "")
    pages = "-".join(dict.fromkeys(clean(r.get("page") or r.get("article-number", "")).split("-")))
    names = [short_name(a) for a in people]
    names = ", ".join(names if len(names) <= 6 else [*names[:3], "et al."])
    number = volume + (f"({issue})" if issue else "")
    text = (f"{names} ({year}). {title}. " + (f"In: {where}, {pages}. {r['publisher']}" if book else
                                              ", ".join(filter(None, (f"{where} {number}", pages)))) + f". https://doi.org/{doi}")
    key = re.sub("[^A-Za-z]", "", unicodedata.normalize("NFKD", people[0]["family"])) + str(year)
    key = next(k for k in (key + s for s in ("", *"bcdefgh")) if k not in used)
    used.add(key)
    fields = {"author": " and ".join(map(long_name, people)), "title": f"{{{title}}}",
              "booktitle" if book else "journal": where, "publisher": r["publisher"] if book else "", "year": year,
              "volume": volume, "number": issue, "pages": pages.replace("-", "--"), "doi": doi,
              "url": f"https://doi.org/{doi}"}
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
    return {"text": text, "bibtex": f"@{'incollection' if book else 'article'}{{{key},\n{body}\n}}".replace("&", r"\&")}


if __name__ == "__main__":
    methods = json.loads((HERE / "methods.json").read_text(encoding="utf-8"))
    path = HERE / "references.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    wanted = dict.fromkeys(m["doi"] for m in methods if m["doi"])
    used = {re.search(r"{(\w+),", old[doi]["bibtex"])[1] for doi in wanted if doi in old}
    new = {doi: old.get(doi) or reference(doi, fetch(doi), used) for doi in wanted}
    for folder in (HERE, *map(Path, sys.argv[1:])):
        (folder / "references.json").write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(new)} references, {len(set(new) - set(old))} of them new")
