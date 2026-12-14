"""用随附的两张 CSV 表重算报告中的模型比较与偏差统计。"""

from pathlib import Path

import pandas as pd

from regdesk.data import OPS, change, combine, read
from regdesk.model import METHODS, fit


def main():
    base = Path(__file__).resolve().parent / "examples"
    a = change(read(base / "returns.csv"), OPS[0], "日期")
    d = combine(a, read(base / "factors.csv"), "左连接", "日期", "日期")
    rows = []
    for method, features in [(METHODS[0], ["市场因子"])] + [
        (m, ["市场因子", "规模因子"]) for m in METHODS
    ]:
        res = fit(d, "组合收益率", features, method, time="日期", alpha=0.01)
        scores = res["metrics"]
        rows.append([method, len(features), scores.iloc[3].RMSE, *scores.iloc[0, 3:]])
        if method == METHODS[0] and len(features) == 2:
            print(res["coef"].to_string(index=False))
            print(scores.iloc[1].to_string())
            detail = res["detail"]
            e = detail["残差"]
            print(
                "正残差数、平均残差、前 8 行均值、后 40 行均值",
                int((e > 0).sum()),
                e.mean(),
                e[:8].mean(),
                e[8:].mean(),
            )
            print(detail.loc[[12, e.abs().idxmax()]].to_string(index=False))
            print("相对基线的 RMSE 降幅", 1 - scores.iloc[0].RMSE / scores.iloc[1].RMSE)
    print(
        pd.DataFrame(
            rows,
            columns=["方法", "变量数", "五折平均RMSE", "测试R²", "测试RMSE", "测试MAE"],
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
