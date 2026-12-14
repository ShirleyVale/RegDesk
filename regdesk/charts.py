import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy
from scipy.stats import probplot

mpl.rcParams.update(
    {
        "font.sans-serif": [
            "Microsoft YaHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccdae2",
        "axes.labelcolor": "#31475c",
        "xtick.color": "#53697c",
        "ytick.color": "#53697c",
        "axes.titleweight": "bold",
        "text.color": "#112f48",
        "text.parse_math": False,
    }
)
TEAL = "#00887f"
BLUE = "#3260bc"
PLOTS = ["散点与线性趋势", "折线图", "直方图", "箱线图", "相关系数热图", "类别频数"]


class Canvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(7, 4), layout="constrained"))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(150, 130)

    def explore(self, d, kind, x, y):
        self.figure.clear()
        ax = self.figure.subplots()
        if kind == PLOTS[4]:
            c = d.select_dtypes(include="number").iloc[:, :20].corr()
            if c.empty:
                raise ValueError("没有数值列。")
            self.figure.colorbar(ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1), ax=ax)
            ax.set_xticks(range(len(c)), c.columns, rotation=35, ha="right")
            ax.set_yticks(range(len(c)), c.columns)
            if len(c) <= 10:
                for i in range(len(c)):
                    for j in range(len(c)):
                        v = c.iloc[i, j]
                        ax.text(
                            j,
                            i,
                            f"{v:.2f}",
                            ha="center",
                            va="center",
                            color="white" if abs(v) > 0.55 else "#183550",
                        )
            ax.set_title("Pearson 相关系数（前 20 个数值字段）")
        elif kind == PLOTS[5]:
            a = d[x].value_counts().head(15).sort_values()
            ax.barh(a.index.astype(str), a, color=TEAL)
            ax.set_title(x + " · 前 15 类")
        elif kind == PLOTS[1]:
            a = d[[x, y]].dropna() if x != y else d[[x]].dropna()
            ax.plot(
                a[x].astype(str) if not pd.api.types.is_numeric_dtype(a[x]) else a[x],
                pd.to_numeric(a[y]),
                color=TEAL,
            )
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(7, integer=True))
            ax.tick_params(axis="x", rotation=20)
            ax.set(xlabel=x, ylabel=y)
        else:
            a = pd.to_numeric(d[x]).replace([np.inf, -np.inf], np.nan).dropna()
            if a.empty:
                raise ValueError("请选择非空数值列。")
            if kind == PLOTS[2]:
                ax.hist(a, bins=25, color=TEAL, edgecolor="white")
            elif kind == PLOTS[3]:
                ax.boxplot(
                    a,
                    orientation="horizontal",
                    patch_artist=True,
                    boxprops={"facecolor": "#92d9cc"},
                )
            else:
                b = (
                    pd.to_numeric(d.loc[a.index, y])
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                a = a.loc[b.index]
                if a.nunique() < 2:
                    raise ValueError("横轴需要至少两个不同的有效值。")
                ax.scatter(a, b, color=TEAL, s=24, alpha=0.65)
                xx = np.array([a.min(), a.max()])
                ax.plot(xx, np.polyval(np.polyfit(a, b, 1), xx), color=BLUE, lw=2)
                ax.set_ylabel(y)
            ax.set_xlabel(x)
        self.draw()

    def diagnostics(self, r):
        self.figure.clear()
        a, b = self.figure.subplots(1, 2)
        t = r["detail"]
        y, p, e = t["实际值"], t["预测值"], t["残差"]
        a.scatter(y, p, color=TEAL, alpha=0.75, s=22)
        span = [min(y.min(), p.min()), max(y.max(), p.max())]
        a.plot(span, span, "--", color=BLUE)
        a.set(xlabel="实际值", ylabel="预测值", title="测试集拟合")
        b.scatter(p, e, color=BLUE, s=22, alpha=0.75)
        b.axhline(0, color=TEAL, ls="--")
        b.set(xlabel="预测值", ylabel="实际值 − 预测值", title="残差分布")
        self.draw()

    def errors(self, r):
        self.figure.clear()
        a, b = self.figure.subplots(1, 2)
        e = r["detail"]["残差"]
        a.plot(np.arange(1, len(e) + 1), e, color=TEAL)
        a.axhline(0, color=BLUE, ls="--")
        a.set(xlabel="测试集顺序", ylabel="残差", title="逐行误差")
        (x, y), (k, c, _) = probplot(e)
        b.scatter(x, y, color=BLUE, s=18)
        b.plot(x, x * k + c, color=TEAL)
        b.set(xlabel="理论分位数", ylabel="残差分位数", title="正态 Q-Q 图")
        self.draw()
