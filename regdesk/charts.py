import matplotlib as mpl
import matplotlib.dates as mdates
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


def numeric(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        raise ValueError(f"“{series.name}”是日期，请选择数值列。")
    try:
        return pd.to_numeric(series).astype(float).replace([np.inf, -np.inf], np.nan)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"“{series.name}”含有文本，请选数值列或先转为数值。") from exc


def line_data(d, x, y, sort_x=True):
    """仅重排绘图副本。保留缺失的 Y，让曲线在此处断开。"""
    xs = d[x]
    ys = numeric(d[y])
    dates = pd.api.types.is_datetime64_any_dtype(xs)
    if not dates:
        try:
            xs = numeric(xs)
        except ValueError:
            xs = pd.to_datetime(xs, errors="coerce", format="mixed")
            if (d[x].notna() & xs.isna()).any():
                raise ValueError(
                    "折线图的 X 请选择日期或数值列。文本类别可用“类别频数”。"
                )
            dates = True
    points = pd.DataFrame({"x": xs, "y": ys}).dropna(subset=["x"])
    if points.loc[points.y.notna(), "x"].nunique() < 2:
        raise ValueError("折线图至少需要两个不同的有效 X 值。")
    if sort_x:
        points = points.sort_values("x", kind="stable")
    return points, dates


class Canvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(7, 4), layout="constrained"))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(150, 130)

    def explore(self, d, kind, x, y, sort_x=True):
        self.figure.clear()
        ax = self.figure.subplots()
        message = ""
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
            a, dates = line_data(d, x, y, sort_x)
            ax.plot(
                a.x,
                a.y,
                color=TEAL,
                lw=1.5,
                marker="o"
                if len(a) < 60 or not a.y.notna().rolling(2).sum().eq(2).any()
                else None,
                markersize=4,
            )
            if dates:
                locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
                ax.xaxis.set_major_locator(locator)
                fmt = mdates.ConciseDateFormatter(locator)
                fmt.formats[1:3] = ["%m月", "%d日"]
                fmt.zero_formats[1:4] = ["%Y年", "%m月", "%m-%d"]
                fmt.offset_formats[2:5] = ["%Y-%m", "%Y-%m-%d", "%Y-%m-%d"]
                ax.xaxis.set_major_formatter(fmt)
            else:
                ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(8))
            ax.grid(axis="y", color="#e5eef2")
            ax.set(xlabel=x, ylabel=y)
            info = [f"{a.y.count()} 个有效点"]
            if len(d) > len(a):
                info.append(f"跳过 {len(d) - len(a)} 个无效 X")
            if a.y.isna().any():
                info.append("Y 缺失处断线")
            if a.x.duplicated().any():
                info.append("相同 X 按原顺序连接")
            if not sort_x and not a.x.is_monotonic_increasing:
                info.append("X 未升序，可能出现折返")
            elif not dates:
                info.append("观察变量关系可改用散点图")
            message = "，".join(info)
        else:
            a = numeric(d[x]).dropna()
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
                b = numeric(d.loc[a.index, y]).dropna()
                a = a.loc[b.index]
                if a.nunique() < 2:
                    raise ValueError("横轴需要至少两个不同的有效值。")
                ax.scatter(a, b, color=TEAL, s=24, alpha=0.65)
                xx = np.array([a.min(), a.max()])
                ax.plot(xx, np.polyval(np.polyfit(a, b, 1), xx), color=BLUE, lw=2)
                ax.set_ylabel(y)
            ax.set_xlabel(x)
        self.draw()
        return message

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
