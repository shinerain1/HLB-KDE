from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _format_float(v: str) -> str:
    return f"{float(v) * 100:.2f}"


def ood_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{CIFAR-10 vs OOD detection results (\\%).}")
    lines.append("\\begin{tabular}{lccc}")
    lines.append("\\toprule")
    lines.append("Method & AUROC$\\uparrow$ & AUPR$\\uparrow$ & FPR@95TPR$\\downarrow$\\\\")
    lines.append("\\midrule")
    for r in rows:
        if r["ood_dataset"] != "mean":
            continue
        lines.append(
            f'{r["method"]} & {_format_float(r["auroc"])} & {_format_float(r["aupr"])} & {_format_float(r["fpr95"])}\\\\'
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def mvtec_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{MVTec AD image-level anomaly detection results (\\%).}")
    lines.append("\\begin{tabular}{lccc}")
    lines.append("\\toprule")
    lines.append("Method & AUROC$\\uparrow$ & AUPR$\\uparrow$ & FPR@95TPR$\\downarrow$\\\\")
    lines.append("\\midrule")
    for r in rows:
        if r["category"] != "mean":
            continue
        lines.append(
            f'{r["method"]} & {_format_float(r["auroc"])} & {_format_float(r["aupr"])} & {_format_float(r["fpr95"])}\\\\'
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ood_csv", type=str, required=True)
    parser.add_argument("--mvtec_csv", type=str, required=True)
    parser.add_argument("--out_tex", type=str, required=True)
    args = parser.parse_args()

    ood_rows = _read_csv(Path(args.ood_csv))
    mvtec_rows = _read_csv(Path(args.mvtec_csv))
    content = "\n\n".join([ood_table(ood_rows), mvtec_table(mvtec_rows)])
    Path(args.out_tex).write_text(content, encoding="utf-8")
    print(f"Saved: {args.out_tex}")


if __name__ == "__main__":
    main()

