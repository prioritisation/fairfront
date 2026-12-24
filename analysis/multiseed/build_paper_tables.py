"""Assemble the paper's table files from the generated tables (no data needed).

Inputs (all in this folder's tables/): tables_draft.tex (make_tables.py), appendix_tables.tex
(appendix_tables.py) and cross_measures.tex (cross_measures.py). Outputs:
  main_table7.tex  the compact Table 6 for main.tex (label tab:primary)
  supp_tables.tex  every table of the Supplementary Material, S1 to S13, in order:
                   S1-S2 tree settings, S3 full Table 6, S4-S8 other selection rules,
                   S9 balanced-accuracy objective, S10 out-of-bag scores, S11 baselines,
                   S12-S13 effect of the selection on the other measures.
The supplement is a separate document without a bibliography or links to the paper, so its
citations are written out and references to the paper's tables become plain text.
Usage: python build_paper_tables.py [TABLES_DIR]
"""
import re, sys
from pathlib import Path

T = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "tables")
B = chr(92)
draft = (T / "tables_draft.tex").read_text(encoding="utf-8")
appx = (T / "appendix_tables.tex").read_text(encoding="utf-8")
cross = (T / "cross_measures.tex").read_text(encoding="utf-8")


def blocks(text):
    out = {}
    for m in re.finditer(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", text, re.S):
        out[re.search(r"\\label\{([^}]+)\}", m.group(0)).group(1)] = m.group(0)
    return out


def wrap(t):
    """Fit a table to the text width (the generated main-style tables are not wrapped)."""
    if "adjustbox" in t:
        return t
    t = t.replace(B + "begin{tabular}", B + "begin{adjustbox}{max width=" + B + "textwidth}\n" + B + "begin{tabular}", 1)
    return t.replace(B + "end{tabular}", B + "end{tabular}\n" + B + "end{adjustbox}", 1)


CITE = {"Nadeau2003InferenceError": ("Nadeau and Bengio", "2003"),
        "Hardt2016EqualityLearning": ("Hardt et al.", "2016"),
        "Kamiran2012DataPreprocessing": ("Kamiran and Calders", "2012")}


def for_supplement(t):
    t = re.sub(r"\\citep\{([^}]+)\}", lambda m: "(%s, %s)" % CITE[m.group(1)], t)
    t = re.sub(r"\\citet\{([^}]+)\}", lambda m: "%s (%s)" % CITE[m.group(1)], t)
    t = t.replace("Table~" + B + "ref{tab:primary}", "Table 6 of the paper")
    t = t.replace("table*", "table")                      # one-column document
    assert B + "cite" not in t and B + "ref{" not in t.replace(B + "ref{tab:app_f13}", ""), t[:200]  # S13 refers to S5
    return t


d, a, c = blocks(draft), blocks(appx), blocks(cross)
main7 = a["tab:primary"].replace("Full values: Table~" + B + "ref{tab:app_primary}.",
                                 "Full values: Table~S3 of the Supplementary Material.")
assert "Table~S3" in main7
(T / "main_table7.tex").write_text(main7 + "\n", encoding="utf-8")

full7 = d["tab:primary"].replace(B + "label{tab:primary}", B + "label{tab:app_primary}")
full7 = full7.replace(B + "caption{Front~1 against", B + "caption{Full values of Table 6 of the paper. Front~1 against", 1)
order = [wrap(d["tab:app_vs_forest"]), wrap(d["tab:app_vs_random"]), wrap(full7),
         a["tab:app_f12"], a["tab:app_f13"], a["tab:app_p10"], a["tab:app_p30"], a["tab:app_p50"],
         a["tab:app_ba"], a["tab:primary_oob"], wrap(d["tab:baselines"]),
         c["tab:cross_f1"], c["tab:cross_f13"]]
supp = "% Made by analysis/multiseed/build_paper_tables.py; do not edit by hand.\n\n" + \
       "\n\n".join(for_supplement(t) for t in order) + "\n"
(T / "supp_tables.tex").write_text(supp, encoding="utf-8")
print("written", T / "main_table7.tex", "and", T / "supp_tables.tex", f"({len(order)} tables)")
