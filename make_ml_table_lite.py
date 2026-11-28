"""Free MIT Starter: Format an ML benchmark DataFrame into LaTeX booktabs with per-column best bold & second-best underline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def format_ml_table(df: pd.DataFrame, method_col: str, directions: dict[str, str], decimals: int = 3) -> str:
    cols = list(directions.keys())
    headers = [method_col] + [f"{c} {'$\\uparrow$' if directions[c] == 'up' else '$\\downarrow$'}" for c in cols]
    best, second = {}, {}
    for c in cols:
        vals = df[c].to_numpy(dtype=float)
        ord_idx = np.argsort(-vals) if directions[c] == "up" else np.argsort(vals)
        best[c] = int(ord_idx[0])
        if len(ord_idx) > 1:
            second[c] = int(ord_idx[1])

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Benchmark comparison (best in bold, second-best underlined).}",
        f"\\begin{{tabular}}{{l{'c' * len(cols)}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for i, (_, row) in enumerate(df.iterrows()):
        cells = [str(row[method_col])]
        for c in cols:
            s = f"{float(row[c]):.{decimals}f}"
            if i == best[c]:
                s = f"\\textbf{{{s}}}"
            elif i == second.get(c, -1):
                s = f"\\underline{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    demo = pd.DataFrame(
        {
            "Method": ["Baseline", "Tree Ensemble", "Proposed Model"],
            "AUROC": [0.781, 0.842, 0.908],
            "Brier": [0.189, 0.152, 0.114],
        }
    )
    tex = format_ml_table(demo, "Method", {"AUROC": "up", "Brier": "down"})
    Path("sample_ml_table.tex").write_text(tex, encoding="utf-8")
    print(tex)
