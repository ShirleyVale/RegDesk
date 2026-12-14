"""本地自动回归。候选模型只返回训练段交叉验证分数。"""

import re
from html import escape

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .model import METHODS, design, fit, split_data

TARGETS = (
    "组合收益率",
    "目标值",
    "因变量",
    "目标",
    "target",
    "y",
    "label",
    "outcome",
    "response",
    "收益率",
    "return",
    "returns",
    "tip",
    "price",
    "房价",
    "售价",
    "销售额",
    "销量",
    "利润",
    "收入",
    "score",
    "price_usd",
    "saleprice",
    "close",
    "收盘价",
)
DATE_NAMES = {
    "日期",
    "时间",
    "日期时间",
    "交易日期",
    "交易日",
    "date",
    "datetime",
    "timestamp",
    "时间戳",
    "统计日期",
}


def identifier(c):
    return bool(
        re.search(
            r"(^id$|[_ .-]id$|^index$|编号$|序号$|代码$|编码$|学号$|^unnamed:|^原行号$|^订单号$|^流水号$|^row_?num$|^uuid$)",
            c.lower(),
        )
        or c.endswith("ID")
    )


def date_fields(d):
    out = []
    for c in d:
        if pd.api.types.is_datetime64_any_dtype(d[c]) or c.lower() in DATE_NAMES:
            out.append(c)
        elif not pd.api.types.is_numeric_dtype(d[c]):
            sample = d[c].dropna().head(25).astype(str)
            if len(sample) and sample.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").all():
                out.append(c)
    return out


def numeric_text(series):
    """Parse unambiguous numeric text, keeping percent signs in percentage points."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return series, None
    values = series.astype("string").str.strip().replace("", pd.NA)
    present = values.dropna()
    if (
        present.empty
        or not present.str.fullmatch(
            r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[%％]?"
        ).all()
    ):
        return series, None
    percent = present.str.endswith(("%", "％"))
    if (percent.any() and not percent.all()) or present.str.match(r"^0\d").any():
        return series, None
    out = pd.to_numeric(
        values.str.replace(",", "", regex=False).str.rstrip("%％"), errors="coerce"
    )
    if out.count() != len(present):
        return series, None
    return out.astype(float), (
        "百分数转为百分点" if percent.all() else "数值文本转数值"
    )


def suggest(d):
    dates = date_fields(d)
    candidates = []
    for c in d:
        if c in dates or pd.api.types.is_bool_dtype(d[c]):
            continue
        v = (
            pd.to_numeric(numeric_text(d[c])[0], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(v) >= 20 and v.nunique() > 2:
            candidates.append(c)
    hits = [c for c in candidates if c.lower() in TARGETS]
    # Do not silently choose between multiple plausible business goals.
    selected = hits[0] if len(hits) == 1 else ""
    if not hits and len([c for c in candidates if not identifier(c)]) == 1:
        selected = next(c for c in candidates if not identifier(c))
    return candidates, selected, dates


def prepare(d, target, time="", dedup=True):
    """Use the first training fold for data-dependent feature checks."""
    z = d.drop_duplicates().reset_index(drop=True) if dedup else d.copy()
    converted = {}
    for c in z:
        if c == time or identifier(c) or c.lower() in DATE_NAMES:
            continue
        values, note = numeric_text(z[c])
        if note:
            z[c] = values
            converted[c] = note
    if z.duplicated().any() and dedup:
        z = z.drop_duplicates().reset_index(drop=True)
    data, tr, te, cv = split_data(z, target, time)
    sample = data.iloc[tr]
    first = sample.iloc[next(cv.split(sample))[0]]
    dates = date_fields(first)
    audit = []
    keep = []
    for c in z:
        col = first[c]
        role = "使用"
        if c == target:
            role = "目标"
        elif c == time:
            role = "时间划分"
        elif c in dates:
            role = "日期字段"
        elif identifier(c):
            role = "标识符"
        elif re.search(
            r"预测|实际值|残差|未来|下一期|次日|明日|^lead|^future|^predicted|^prediction|^来源表",
            c.lower(),
        ) or c.startswith(target + "_"):
            role = "可能包含答案或未来信息"
        elif col.isna().mean() >= 0.8:
            role = "首个训练折缺失至少 80%"
        elif col.nunique() < 2:
            role = "首个训练折无变化"
        elif pd.api.types.is_numeric_dtype(col):
            v = col.replace([np.inf, -np.inf], np.nan).dropna()
            if v.nunique() < 2:
                role = "有效值不足"
            elif v.eq(first.loc[v.index, target]).all():
                role = "与目标重复"
            elif (
                len(v) >= 5
                and v.nunique() >= 4
                and np.isclose(
                    abs(v.corr(first.loc[v.index, target])), 1, atol=1e-12, rtol=0
                )
            ):
                role = "与目标完全线性，需排查泄漏"
            elif (
                len(v) >= 8
                and (np.diff(v) == 1).all()
                and (v % 1 == 0).all()
                and c.lower() in ("no", "no.", "row", "number", "行号", "序列号")
            ):
                role = "疑似连续行号"
        elif col.nunique() > 100 or (
            col.nunique() >= 8 and col.nunique() >= 0.9 * col.count()
        ):
            role = "高基数文本"
        if role == "使用":
            keep.append(c)
        audit.append(
            [
                c,
                role,
                converted.get(c, str(z[c].dtype)),
                int(z[c].isna().sum()),
                int(z[c].nunique()),
            ]
        )
    if not keep:
        raise ValueError(
            "未找到可用的解释变量。若收益和因子分在不同表，请先点“多表对比”连接两表。也可在回归建模页手动指定变量。"
        )
    return (
        z,
        keep,
        pd.DataFrame(
            audit, columns=["字段", "处理", "类型或转换", "缺失数", "不同值数"]
        ),
    )


def search(d, target, features, time=""):
    rows = []
    errors = []
    for method in METHODS:
        for alpha in [0.01, 0.1, 1.0] if method in METHODS[1:3] else [1.0]:
            try:
                cv = fit(d, target, features, method, time, alpha=alpha, cv_only=True)
                if not np.isfinite(cv.RMSE).all():
                    raise ValueError("折内分数无效")
                rows.append(
                    [
                        method,
                        alpha if method in METHODS[1:3] else np.nan,
                        cv.RMSE.mean(),
                        cv.RMSE.std(),
                        cv.MAE.mean(),
                        cv["R²"].mean(),
                    ]
                )
            except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as e:
                errors.append(f"{method}（α={alpha:g}）未完成：{e}")
    if not rows:
        raise ValueError("没有可用模型。" + errors[0])
    board = (
        pd.DataFrame(
            rows,
            columns=["方法", "α", "平均 RMSE", "折间标准差", "平均 MAE", "平均 R²"],
        )
        .sort_values("平均 RMSE", kind="stable")
        .reset_index(drop=True)
    )
    best = board.iloc[0]
    r = fit(
        d,
        target,
        features,
        best["方法"],
        time,
        alpha=1.0 if pd.isna(best["α"]) else float(best["α"]),
    )
    r["board"] = board
    r["failures"] = errors
    return r


def fmt(v):
    return f"{v:.4g}" if np.isfinite(v) else "不可计算"


def explain(d, r, original, merge_note=""):
    cfg = r["config"]
    y, time, features = cfg["target"], cfg["time"], cfg["features"]
    t, base, train, cv = [r["metrics"].iloc[i] for i in range(4)]
    det = r["detail"]
    worst = det.loc[det["残差"].abs().idxmax()]
    e = det["残差"]
    mean = e.mean()
    bias = "平均偏低" if mean > 0 else "平均偏高"
    method = cfg["method"]
    gain = (1 - t.RMSE / base.RMSE) * 100 if base.RMSE > 0 else np.nan
    relative = (
        f"比训练均值基线{('降低' if gain > 0 else '增加')} {abs(gain):.1f}%"
        if np.isfinite(gain)
        else "基线误差为零，无法计算相对降幅"
    )
    alpha = f"（α = {cfg['alpha']:g}）" if method in METHODS[1:3] else ""
    report = [
        (
            "模型选择",
            f"以“{y}”为目标，{method}{alpha} 的五折平均 RMSE 最低，为 {fmt(cv.RMSE)}。测试 RMSE 为 {fmt(t.RMSE)}，{relative}。"
            + (
                "本次留出样本上未超过简单基线，不宜直接用于预测。"
                if t.RMSE >= base.RMSE
                else "本次留出样本上优于均值基线。"
            ),
        ),
        (
            "数据与字段",
            f"输入 {original} 行、{len(d.columns)} 列。去除 {original - len(d)} 条整行重复记录，排除 {len(d) - int(t['拟合数'] + t['评估数'])} 条无效目标记录。采用 {len(features)} 个字段，其中 {len(r['nums'])} 个为数值字段。解释变量共有 {int(d[features].isna().sum().sum())} 个空值。自动筛选依据列名与首个训练折，详见字段检查表。",
        ),
        (
            "验证方式",
            (
                f"按“{time}”升序排列，训练段内使用扩展窗口。测试范围为 {det['时间'].iloc[0]} 至 {det['时间'].iloc[-1]}。"
                if time
                else "随机留出 20%，种子为 42。训练集内部使用打乱的五折验证。若数据有先后顺序或同一主体重复出现，随机切分可能高估效果。"
            )
            + f"训练 {int(t['拟合数'])} 行，测试 {int(t['评估数'])} 行。仅按训练段的交叉验证选择模型，各折独立估计填补与编码参数。",
        ),
        (
            "测试表现",
            f"测试 R² 为 {fmt(t['R²'])}，MAE 为 {fmt(t.MAE)}，均值基线 RMSE 为 {fmt(base.RMSE)}。训练 RMSE 为 {fmt(train.RMSE)}，各折 RMSE 从 {fmt(r['metrics'].iloc[4:].RMSE.min())} 到 {fmt(r['metrics'].iloc[4:].RMSE.max())}。误差与目标同单位。"
            + (
                "测试误差明显高于训练误差，建议检查过拟合或样本分布变化。"
                if t.RMSE > train.RMSE * 1.35
                else ""
            ),
        ),
        (
            "误差回查",
            f"残差按实际值减预测值计算。{len(e)} 条中有 {int((e > 0).sum())} 条被低估，平均残差 {fmt(mean)}。"
            + (f"预测{bias} {fmt(abs(mean))}。" if abs(mean) > 1e-10 else "")
            + f"最大绝对误差出现在分析表第 {int(worst['原行号'])} 行，实际 {fmt(worst['实际值'])}，预测 {fmt(worst['预测值'])}。",
        ),
    ]
    if merge_note:
        report.insert(1, ("数据来源", merge_note))
    target_values = (
        pd.to_numeric(d[y], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    )
    report.insert(
        2,
        (
            "目标分布",
            f"“{y}”的有效观测均值为 {fmt(target_values.mean())}，中位数为 {fmt(target_values.median())}，标准差为 {fmt(target_values.std())}，范围为 {fmt(target_values.min())} 至 {fmt(target_values.max())}。百分号文本按百分点处理，原数值列保留输入单位。",
        ),
    )
    if "系数" in r["coef"]:
        co = r["coef"].iloc[1:].copy()
        co = co.loc[co["系数"].abs().nlargest(4).index]
        unit = (
            "数值项每增加一个训练标准差"
            if method in METHODS[1:3]
            else "数值项每增加一个原始单位"
        )
        report.append(
            (
                "系数解读",
                "部分系数为"
                + "、".join(
                    f"{c} {v:+.4g}"
                    for c, v in co.iloc[:, :2].itertuples(index=False, name=None)
                )
                + "。其他变量固定时，"
                + unit
                + "，模型预测值按对应系数变化。类别项相对于参照组解释。不同单位的系数不能直接比较大小。",
            )
        )
    if time:
        half = len(e) // 2
        report.append(
            (
                "时间稳定性",
                f"测试前 {half} 行的平均残差为 {fmt(e.iloc[:half].mean())}，后 {len(e) - half} 行为 {fmt(e.iloc[half:].mean())}。请结合业务变化检查后段偏移，避免用测试误差反向调整同一批预测。",
            )
        )
    imp = r["importance"]
    positive = imp[imp["RMSE 增量"] > 0].head(3)
    info = "、".join(
        f"{c}（+{fmt(v)}）"
        for c, v in positive.iloc[:, :2].itertuples(index=False, name=None)
    )
    report.append(
        (
            "变量贡献",
            (
                "打乱单列后误差增幅靠前的字段为" + info + "。"
                if info
                else "未观察到稳定的正向误差增量。"
            )
            + f"在 {min(1000, len(det))} 条留出记录中逐列打乱三次，报告 RMSE 的平均增量。相关特征可相互替代，排序不代表因果关系。",
        )
    )
    flags = []
    if len(r["board"]) > 1 and r["board"].iloc[1]["平均 RMSE"] <= 1.01 * cv.RMSE:
        flags.append("前两名验证误差相差不超过 1%，不足以判断一种方法稳定优于另一种。")
    if len(e) < 30:
        flags.append("测试不足 30 行，分数易受个别记录影响。")
    if d.duplicated().any():
        flags.append("保留了整行重复记录，请核对是否造成重复计权或跨集合泄漏。")
    if t["R²"] > 0.98:
        flags.append("拟合度很高，建议排查答案副本与未来信息。")
    if time:
        flags.append("同期变量只能支持条件估计，事前预测需核对发布时间或使用滞后字段。")
    flags.append(
        "自动规则无法识别所有业务含义，请检查目标、标识符、单位及样本独立性。更换模型或调整特征后应使用新样本复核。"
    )
    report.append(("适用范围", "".join(flags)))
    report.append(("处理说明", r["notes"]))
    if r["failures"]:
        report.append(("跳过的候选", "\n".join(r["failures"])))
    return report


def analyze(d, target, time="", dedup=True, merge_note="", features=None):
    z, keep, audit = prepare(d, target, time, dedup)
    if features is not None:
        keep = [c for c in features if c in keep]
        audit.loc[(audit["处理"] == "使用") & ~audit["字段"].isin(keep), "处理"] = (
            "不在共同字段内"
        )
    if not keep:
        raise ValueError("两张表没有共同的可用特征。")
    r = search(z, target, keep, time)
    det = r["detail"].sample(n=min(1000, len(r["detail"])), random_state=42)
    x = design(z.iloc[det["原行号"].to_numpy() - 1], keep, r["nums"])
    pi = permutation_importance(
        r["pipe"],
        x,
        det["实际值"].to_numpy(),
        scoring="neg_root_mean_squared_error",
        n_repeats=3,
        random_state=42,
    )
    r["importance"] = (
        pd.DataFrame(
            {
                "字段": keep,
                "RMSE 增量": pi.importances_mean,
                "重复标准差": pi.importances_std,
            }
        )
        .sort_values("RMSE 增量", ascending=False)
        .reset_index(drop=True)
    )
    r["audit"] = audit
    r["summary"] = explain(z, r, len(d), merge_note)
    return z, r


def html_report(r, full=False):
    parts = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{font-family:"Microsoft YaHei",sans-serif;color:#16354b;margin:24px auto;max-width:960px;padding:0 18px}h2,h3{color:#00796e}p{line-height:1.65}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #d7e6ef;text-align:left}th{background:#e5f3f2}img{width:100%}</style><body>'
    ]
    if full:
        parts.append("<h1>RegDesk 自动回归分析</h1>")
    for name, t in r["summary"]:
        parts.append(
            "<h3>"
            + escape(name)
            + "</h3><p>"
            + escape(t).replace("\n", "<br>")
            + "</p>"
        )
    if full:
        for key, title in [
            ("board", "交叉验证排名"),
            ("metrics", "验证指标"),
            ("importance", "变量贡献"),
            ("coef", "模型参数"),
            ("audit", "字段检查"),
        ]:
            parts.extend(
                [
                    "<h2>" + title + "</h2>",
                    r[key].to_html(
                        index=False, na_rep="—", float_format=lambda x: f"{x:.6g}"
                    ),
                ]
            )
        parts.append('<img src="拟合诊断.png"><img src="误差诊断.png">')
    return "".join(parts) + "</body></html>"
