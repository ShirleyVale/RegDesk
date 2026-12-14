"""数据接入、示例生成与可单独调用的表运算。"""

from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
JOINS = {
    "纵向追加（按列名）": None,
    "左连接": "left",
    "内连接": "inner",
    "全外连接": "outer",
    "右连接": "right",
}
OPS = [
    "删除重复行",
    "删除本列缺失行",
    "按列筛选",
    "升序排列",
    "降序排列",
    "重命名列",
    "转为数值",
    "转为日期",
    "转为类别文本",
    "去除首尾空格",
    "中位数填补",
    "均值填补",
    "众数填补",
    "指定值填补",
    "标准化 Z 分数",
    "对数 ln",
    "滞后一期",
    "变化率 %",
    "一阶差分",
    "删除本列",
    "添加空列",
]


def demo():
    r = np.random.default_rng(2026)
    n = 240
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    m = r.normal(0, 1, n)
    s = r.normal(0, 0.6, n)
    y = 0.03 + 1.12 * m - 0.38 * s + r.normal(0, 0.42, n)
    y[-40:] += 0.38
    a = pd.DataFrame({"日期": dates, "组合收益率": y.round(5)})
    b = pd.DataFrame({"日期": dates, "市场因子": m.round(5), "规模因子": s.round(5)})
    b.loc[[16, 83, 132, 204], "规模因子"] = np.nan
    return pd.concat([a, a.iloc[[7]]], ignore_index=True), b


def clean(df):
    df = df.reset_index(drop=True)
    df.columns = [str(x).strip() for x in df.columns]
    if df.empty or not all(df.columns) or not df.columns.is_unique:
        raise ValueError("表为空、列名空白或去除空格后重名，请检查表头和数据。")
    return df


def read(source, sheet=0):
    source = str(source)
    web = source.lower().startswith(("https://", "http://"))
    if web:
        with urlopen(
            Request(source, headers={"User-Agent": "RegDesk/1.0"}), timeout=18
        ) as resp:
            raw = resp.read(30_000_001)
        if len(raw) > 30_000_000:
            raise ValueError("在线文件超过 30 MB，请下载到本地后导入。")
    else:
        raw = Path(source).read_bytes()
    if raw.lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise ValueError("收到网页，请使用文件直链。")
    ext = Path(urlsplit(source).path if web else source).suffix.lower()
    if ext == ".xlsx" or raw.startswith(b"PK\x03\x04"):
        return clean(pd.read_excel(BytesIO(raw), sheet_name=sheet, engine="openpyxl"))
    if ext == ".json":
        return clean(pd.read_json(BytesIO(raw)))
    for enc in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            t = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError("无法识别编码，请转存为 UTF-8。")
    from io import StringIO

    head = t.splitlines()[0] if t else ""
    delim = max([",", "\t", ";", "|"], key=head.count)
    return clean(pd.read_csv(StringIO(t), sep=delim))


def combine(a, b, mode, left, right, check="1:1"):
    if JOINS[mode] is None:
        return clean(pd.concat([a, b], ignore_index=True))
    if a[left].isna().any() or b[right].isna().any():
        raise ValueError("连接键含空值，请先清理。")
    if (check in ("1:1", "1:m") and a[left].duplicated().any()) or (
        check in ("1:1", "m:1") and b[right].duplicated().any()
    ):
        raise ValueError(
            "连接键重复，不符合 " + check + " 约束。请检查重复记录或修改匹配关系。"
        )
    return clean(
        a.merge(
            b,
            left_on=left,
            right_on=right,
            how=JOINS[mode],
            validate=check,
            suffixes=("_左", "_右"),
        )
    )


def change(df, op, c, arg="", cond="="):
    d = df.copy()
    x = d[c]

    def scalar():
        if pd.api.types.is_numeric_dtype(x):
            return float(arg)
        if pd.api.types.is_datetime64_any_dtype(x):
            return pd.Timestamp(arg)
        return arg

    if op == OPS[0]:
        d = d.drop_duplicates()
    elif op == OPS[1]:
        d = d.dropna(subset=[c])
    elif op == OPS[2]:
        if cond == "包含":
            keep = x.astype("string").str.contains(arg, regex=False, na=False)
        else:
            keep = (
                getattr(
                    x,
                    {"=": "eq", "≠": "ne", ">": "gt", "<": "lt", "≥": "ge", "≤": "le"}[
                        cond
                    ],
                )(scalar())
                & x.notna()
            )
        d = d.loc[keep]
    elif op in OPS[3:5]:
        d = d.sort_values(c, ascending=op == OPS[3], kind="stable")
    elif op in [OPS[5], OPS[20]]:
        if not arg.strip() or arg.strip() in d:
            raise ValueError("请输入未使用的列名。")
        if op == OPS[5]:
            d = d.rename(columns={c: arg.strip()})
        else:
            d[arg.strip()] = np.nan
    elif op == OPS[6]:
        d[c] = pd.to_numeric(x, errors="coerce")
    elif op == OPS[7]:
        d[c] = pd.to_datetime(x, errors="coerce", format="mixed")
    elif op == OPS[8]:
        d[c] = x.astype("string")
    elif op == OPS[9]:
        d[c] = x.astype("string").str.strip().replace("", pd.NA)
    elif op in OPS[10:14]:
        if x.isna().all() and op != OPS[13]:
            raise ValueError("全空列无法估计填补值。")
        fill = [x.median, x.mean, lambda: x.mode().iloc[0], scalar][
            OPS.index(op) - 10
        ]()
        d[c] = x.fillna(fill)
    elif op == OPS[19]:
        d = d.drop(columns=c)
    else:
        k = c + "_" + op.split()[0]
        if k in d:
            raise ValueError("衍生列已存在。")
        v = pd.to_numeric(x, errors="raise")
        if op == OPS[14]:
            if not v.std(ddof=0) > 0:
                raise ValueError("标准差为零或无有效值。")
            z = (v - v.mean()) / v.std(ddof=0)
        elif op == OPS[15]:
            if (v <= 0).any():
                raise ValueError("对数要求所有非空值大于零。")
            z = np.log(v)
        elif op == OPS[16]:
            z = v.shift()
        elif op == OPS[17]:
            z = v.pct_change(fill_method=None) * 100
        else:
            z = v.diff()
        d[k] = z.replace([np.inf, -np.inf], np.nan)
    return clean(d)


def profile(d):
    n = d.select_dtypes(include="number")
    return (
        pd.DataFrame(
            {
                "字段": d.columns,
                "类型": d.dtypes.astype(str),
                "缺失": d.isna().sum(),
                "缺失率 %": (100 * d.isna().mean()).round(2),
                "不同值": d.nunique(),
                "均值": n.mean(),
                "标准差": n.std(),
                "最小值": n.min(),
                "中位数": n.median(),
                "最大值": n.max(),
            },
            index=d.columns,
        )
        .reset_index(drop=True)
        .round(5)
    )
