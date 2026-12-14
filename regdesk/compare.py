"""双表比对、连接预检与同口径回归。"""

import numpy as np
import pandas as pd

from .automatic import analyze, date_fields, identifier, prepare
from .data import JOINS, combine


def recommend_keys(a, b):
    """Only recommend shared, plausible key names. Do not join arbitrary measures."""
    common = a.columns.intersection(b.columns, sort=False)
    dates = set(date_fields(a)) & set(date_fields(b))
    candidates = [
        c
        for c in common
        if identifier(c)
        or c in dates
        or c.lower() in {"key", "code", "symbol", "股票代码", "名称"}
    ]
    if not candidates:
        return "", ""

    def relevance(k):
        return (a[k].isin(b[k]).mean(), a[k].nunique() + b[k].nunique())

    k = max(candidates, key=relevance)
    return k, k


def compare_fields(a, b):
    rows = []
    for c in a.columns.union(b.columns, sort=False):
        s, t = a.get(c), b.get(c)
        status = (
            "仅右表"
            if s is None
            else "仅左表"
            if t is None
            else "共有"
            if s.dtype == t.dtype
            else "类型不同"
        )

        def stats(v):
            if v is None:
                return ["", np.nan, np.nan, np.nan]
            numeric = pd.api.types.is_numeric_dtype(v)
            return [
                str(v.dtype),
                100 * v.isna().mean(),
                v.mean() if numeric else np.nan,
                v.std() if numeric else np.nan,
            ]

        x, y = stats(s), stats(t)
        rows.append(
            [c, status, x[2], y[2], y[2] - x[2], x[1], y[1], x[3], y[3], x[0], y[0]]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "字段",
            "状态",
            "左均值",
            "右均值",
            "均值差（右−左）",
            "左缺失 %",
            "右缺失 %",
            "左标准差",
            "右标准差",
            "左类型",
            "右类型",
        ],
    )


def preview(a, b, mode, left="", right="", dedup=False):
    before = (len(a), len(b))
    if dedup:
        a, b = a.drop_duplicates(), b.drop_duplicates()
    note = (
        f"整行去重分别删除 {before[0] - len(a)}、{before[1] - len(b)} 行。"
        if dedup
        else ""
    )
    how = JOINS[mode]
    if how is None:
        shared = len(a.columns.intersection(b.columns))
        if not shared:
            raise ValueError("没有同名字段，追加前请先统一列名。")
        note += f"按列名追加，预计 {len(a) + len(b)} 行。共有 {shared} 列，其他字段按缺失值补齐。"
        return a, b, None, note
    if not left or not right:
        raise ValueError("请选择两表的连接键，或选择纵向追加。")
    x, y = a[left], b[right]
    if x.isna().any() or y.isna().any():
        raise ValueError("连接键存在空值，请先清理或改用其他字段。")
    if not x.is_unique and not y.is_unique:
        raise ValueError("两侧的键均有重复，多对多可能造成行数膨胀。请先去重或汇总。")
    check = "1:1" if x.is_unique and y.is_unique else "1:m" if x.is_unique else "m:1"
    l, r = int(x.isin(y).sum()), int(y.isin(x).sum())
    if not l:
        raise ValueError(
            "两表的键没有交集，请核对字段、类型和格式，分期数据可改为纵向追加。"
        )
    n = (
        max(l, r)
        + (len(a) - l if how in ("left", "outer") else 0)
        + (len(b) - r if how in ("right", "outer") else 0)
    )
    note += f"关系 {check}，左表匹配 {l}/{len(a)} 行，右表匹配 {r}/{len(b)} 行。仅左表 {len(a) - l} 行，仅右表 {len(b) - r} 行。预计合并后 {n} 行。"
    return a, b, check, note


def key_changes(a, b, left, right):
    """One row for each unmatched key or unequal shared value, for unique keys."""
    if not (a[left].is_unique and b[right].is_unique):
        return pd.DataFrame()
    x, y = a.set_index(left), b.set_index(right)
    common = x.index.intersection(y.index, sort=False)
    pieces = []
    for keys, status in [
        (x.index.difference(y.index, sort=False), "仅左表"),
        (y.index.difference(x.index, sort=False), "仅右表"),
    ]:
        if len(keys):
            pieces.append(pd.DataFrame({"键": keys, "差异": status}))
    for c in x.columns.intersection(y.columns, sort=False):
        s = x.loc[common, c].astype(object)
        t = y.loc[common, c].astype(object)
        diff = ~(s.eq(t) | (s.isna() & t.isna()))
        if diff.any():
            pieces.append(
                pd.DataFrame(
                    {
                        "键": common[diff],
                        "差异": "值不同",
                        "字段": c,
                        "左值": s[diff].values,
                        "右值": t[diff].values,
                    }
                )
            )
    columns = ["键", "差异", "字段", "左值", "右值"]
    return (
        pd.concat(pieces, ignore_index=True).reindex(columns=columns)
        if pieces
        else pd.DataFrame(columns=columns)
    )


def merge_tables(a, b, mode, left="", right="", dedup=False):
    a, b, rule, note = preview(a, b, mode, left, right, dedup)
    return combine(a, b, mode, left, right, rule), note


def compare_models(tables, target, time, dedup):
    ready = [prepare(d, target, time, dedup) for d in tables.values()]
    common = [c for c in ready[0][1] if all(c in plan[1] for plan in ready)]
    if not common:
        raise ValueError("两表没有共同的可用特征，建议先连接后分析。")
    rows = []
    reports = {}
    for name, d in tables.items():
        _, r = analyze(d, target, time, dedup, features=common)
        reports[name] = r
        score = r["metrics"].iloc[0]
        rows.append(
            [
                name,
                r["config"]["method"],
                score["拟合数"],
                score["评估数"],
                r["board"].iloc[0]["平均 RMSE"],
                score.RMSE,
                score.MAE,
                score["R²"],
                r["detail"]["残差"].mean(),
            ]
        )
    result = pd.DataFrame(
        rows,
        columns=[
            "表",
            "推荐模型",
            "训练量",
            "测试量",
            "验证 RMSE",
            "测试 RMSE",
            "测试 MAE",
            "测试 R²",
            "平均残差",
        ],
    )
    note = f"共同目标为 {target}，共同特征为 {'、'.join(common)}。两表分别选模，测试 RMSE 之差（右减左）为 {rows[1][5] - rows[0][5]:.4g}。两表的样本和难度可能不同，需核对单位、时间和总体后再解释差异。"
    return result, note, reports
