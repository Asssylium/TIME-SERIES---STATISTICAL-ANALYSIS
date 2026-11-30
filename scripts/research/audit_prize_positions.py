"""Check whether prize-position digit biases persist across independent eras."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pearsonr

from src.prize_features import PRIZE_COLUMNS, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/prize_structure_probe"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prizes = normalize_prizes(pd.read_csv(ROOT / "data/processed/xsmb_prizes_2026-11-06.csv", dtype=str))
    endings = np.column_stack([prizes[c].str[-2:].astype(int).to_numpy() for c in PRIZE_COLUMNS])
    years = prizes.index.year.to_numpy()
    eras = {
        "early_2005_2015": years <= 2015,
        "middle_2016_2020": (years >= 2016) & (years <= 2020),
        "later_2021_2026": years >= 2021,
    }
    rows = []
    deviations = {}
    for era, mask in eras.items():
        subset = endings[mask]
        for digit_position, digit_arr in (("tens", subset // 10), ("units", subset % 10)):
            total = np.bincount(digit_arr.ravel(), minlength=10)
            for j, col in enumerate(PRIZE_COLUMNS):
                slot = np.bincount(digit_arr[:, j], minlength=10)
                rest = total - slot
                chi2, p, _, _ = chi2_contingency(np.vstack((slot, rest)))
                deviation = slot / len(subset) - rest / (len(subset) * 26)
                deviations[(era, col, digit_position)] = deviation
                rows.append({"era": era, "position": col, "digit_position": digit_position,
                             "draws": len(subset), "chi2": chi2, "p": p,
                             "most_excess_digit": int(np.argmax(deviation)),
                             "max_excess_percentage_points": 100 * float(deviation.max()),
                             "most_deficient_digit": int(np.argmin(deviation)),
                             "max_deficit_percentage_points": 100 * float(deviation.min())})
    frame = pd.DataFrame(rows)
    for era in eras:
        index = frame.index[frame.era == era]
        # Benjamini-Hochberg over all 54 position x digit-position probes in this era.
        p = frame.loc[index, "p"].to_numpy()
        order = np.argsort(p)
        adjusted = np.empty(len(p))
        adjusted[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        frame.loc[index, "bh_q"] = np.minimum(adjusted, 1.0)
    frame.to_csv(OUT / "position_digit_tests.csv", index=False)

    stability = []
    for col in PRIZE_COLUMNS:
        for pos in ("tens", "units"):
            a = deviations[("early_2005_2015", col, pos)]
            b = deviations[("middle_2016_2020", col, pos)]
            c = deviations[("later_2021_2026", col, pos)]
            stability.append({"position": col, "digit_position": pos,
                              "early_middle_corr": pearsonr(a, b).statistic,
                              "middle_later_corr": pearsonr(b, c).statistic,
                              "early_later_corr": pearsonr(a, c).statistic})
    pd.DataFrame(stability).to_csv(OUT / "position_digit_stability.csv", index=False)
    print("Position-digit tests with BH q<0.05 by era")
    print(frame.groupby("era").apply(lambda group: int((group.bh_q < .05).sum()), include_groups=False))
    print("Top later deviations")
    print(frame.query("era == 'later_2021_2026'").sort_values("p").head(10).to_string(index=False))
    print("Stability of the top later positions")
    top = frame.query("era == 'later_2021_2026'").sort_values("p").head(10)
    print(pd.DataFrame(stability).merge(top[["position", "digit_position", "p", "bh_q"]],
                                         on=["position", "digit_position"]).to_string(index=False))


if __name__ == "__main__":
    main()
