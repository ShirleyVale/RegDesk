"""建模与验证。所有估计型变换仅拟合当前训练子集。"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

METHODS = [
    "普通最小二乘 OLS",
    "岭回归 Ridge",
    "套索回归 Lasso",
    "随机森林",
    "梯度提升树",
]


def metrics(y, p):
    return [
        r2_score(y, p) if y.nunique() > 1 else np.nan,
        root_mean_squared_error(y, p),
        mean_absolute_error(y, p),
    ]


def design(df, features, nums):
    x = df.loc[:, features].copy()
    for c in features:
        if c in nums:
            x[c] = (
                pd.to_numeric(x[c], errors="raise")
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
            )
        else:
            x[c] = x[c].astype("string").to_numpy(dtype=object, na_value=np.nan)
    return x


def split_data(df, target, time="", percent=20, folds=5, seed=42):
    d = df.copy()
    d.index = np.arange(1, len(d) + 1)
    d[target] = pd.to_numeric(d[target], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    d = d.dropna(subset=[target])
    if len(d) < 20 or d[target].nunique() < 2:
        raise ValueError("至少需要 20 个有效数值标签，且目标不能是常量。")
    if time:
        stamp = pd.to_datetime(d[time].astype(str), errors="coerce", format="mixed")
        if stamp.isna().any() or stamp.duplicated().any():
            raise ValueError("时间列须为可解析且唯一的日期时间，请先清理或聚合。")
        d = d.loc[stamp.sort_values().index]
    y = d[target]
    tr, te = train_test_split(
        np.arange(len(y)),
        test_size=percent / 100,
        shuffle=not time,
        random_state=None if time else seed,
    )
    b = y.iloc[tr]
    if b.nunique() < 2:
        raise ValueError("训练目标恒定，请调整分割。")
    cv = (
        TimeSeriesSplit(folds)
        if time
        else KFold(folds, shuffle=True, random_state=seed)
    )
    if len(b) // (folds + int(bool(time))) < 2:
        raise ValueError("样本过少，请降低折数。")
    return d, tr, te, cv


def fit(
    df,
    target,
    features,
    method=METHODS[0],
    time="",
    percent=20,
    folds=5,
    seed=42,
    alpha=1.0,
    *,
    cv_only=False,
):
    if not features or target in features or time in features or time == target:
        raise ValueError("请选择独立的因变量、自变量和时间列。")
    d, tr, te, cv = split_data(df, target, time, percent, folds, seed)
    nums = [
        c
        for c in features
        if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])
    ]
    cats = [c for c in features if c not in nums]
    y = d[target]
    x = design(d, features, nums)
    a, b = x.iloc[tr], y.iloc[tr]
    if any(a[c].nunique() > 100 for c in cats):
        raise ValueError("类别超过 100 种。请排除标识符，或将数值文本转为数值。")
    width = len(nums) + sum(a[c].nunique() for c in cats)
    if width > 1000 or width * len(x) > 20_000_000:
        raise ValueError("编码后矩阵过大，请减少字段或行。")
    scale = method in METHODS[1:3]
    num = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler() if scale else "passthrough"
    )
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
    )
    pre = ColumnTransformer(
        [("数值", num, nums), ("类别", cat, cats)], verbose_feature_names_out=False
    )
    reg = [
        LinearRegression(),
        Ridge(alpha=alpha),
        Lasso(alpha=alpha, max_iter=20000),
        RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, random_state=seed, n_jobs=1
        ),
        GradientBoostingRegressor(random_state=seed),
    ][METHODS.index(method)]
    pipe = make_pipeline(pre, reg)

    def train(p, u, v):
        if u.isna().all().any():
            raise ValueError("训练子集存在全空字段，请更换变量或调整折数。")
        if not nums and all(u[c].nunique() <= 1 for c in cats):
            raise ValueError("训练子集没有可用特征。")
        return p.fit(u, v)

    scores = []
    with warnings.catch_warnings(record=True) as notes:
        for i, (t, v) in enumerate(cv.split(a)):
            m = train(clone(pipe), a.iloc[t], b.iloc[t])
            scores.append(
                [
                    "第 " + str(i + 1) + " 折",
                    len(t),
                    len(v),
                    *metrics(b.iloc[v], m.predict(a.iloc[v])),
                ]
            )
        if cv_only:
            return pd.DataFrame(
                scores, columns=["样本", "拟合数", "评估数", "R²", "RMSE", "MAE"]
            )
        train(pipe, a, b)
        pred = pipe.predict(x.iloc[te])
    val = y.iloc[te]
    cols = ["样本", "拟合数", "评估数", "R²", "RMSE", "MAE"]
    folds_df = pd.DataFrame(scores, columns=cols)
    table = pd.DataFrame(
        [
            ["测试集", len(b), len(te), *metrics(val, pred)],
            [
                "训练均值基线",
                len(b),
                len(te),
                *metrics(val, np.repeat(b.mean(), len(te))),
            ],
            ["训练集", len(b), len(b), *metrics(b, pipe.predict(a))],
            ["交叉验证均值", None, None, *folds_df[cols[3:]].mean()],
        ]
        + scores,
        columns=cols,
    )
    detail = pd.DataFrame(
        {
            "原行号": val.index,
            "实际值": val.values,
            "预测值": pred,
            "残差": val.values - pred,
        }
    )
    if time:
        detail.insert(1, "时间", d.iloc[te][time].values)
    names = list(pre.get_feature_names_out())
    msgs = [
        f"舍弃无效目标 {len(df) - len(y)} 行。",
        "数值中位数填补，类别众数填补并以首类为参照。",
    ]
    if scale:
        msgs.append("数值系数对应一个训练标准差。")
    if cats:
        enc = pre.named_transformers_["类别"][-1]
        msgs.append(
            "参照组 "
            + "、".join(f"{c}={v[0]}" for c, v in zip(cats, enc.categories_))
            + "。新类别按参照组处理。"
        )
    if hasattr(reg, "coef_"):
        co = pd.DataFrame(
            {"变量": ["常数项"] + names, "系数": np.r_[reg.intercept_, reg.coef_]}
        )
        if method == METHODS[0]:
            z = np.column_stack([np.ones(len(a)), pre.transform(a)])
            if len(a) > z.shape[1] and np.linalg.matrix_rank(z) == z.shape[1]:
                pinv = np.linalg.pinv(z)
                lev = np.einsum("ij,ji->i", z, pinv)
                if lev.max() < 1 - 1e-9:
                    se = np.sqrt(
                        np.sum(
                            (pinv * ((b.to_numpy() - pipe.predict(a)) / (1 - lev)))
                            ** 2,
                            axis=1,
                        )
                    )
                    co["HC3 标准误"] = se
                    co["下限 95%"] = co["系数"] - norm.ppf(0.975) * se
                    co["上限 95%"] = co["系数"] + norm.ppf(0.975) * se
                    msgs.append("HC3 渐近区间未校正序列相关。")
                else:
                    msgs.append("杠杆值接近 1，省略区间。")
            else:
                msgs.append("秩不足或自由度不足，系数不可稳健解释，省略区间。")
    else:
        co = pd.DataFrame(
            {"变量": names, "特征重要性": reg.feature_importances_}
        ).sort_values("特征重要性", ascending=False)
    msgs.extend(dict.fromkeys(str(w.message) for w in notes))
    return dict(
        pipe=pipe,
        nums=nums,
        metrics=table,
        detail=detail,
        coef=co,
        notes=" ".join(msgs),
        config=dict(
            target=target,
            features=features,
            method=method,
            time=time,
            percent=percent,
            folds=folds,
            seed=seed,
            alpha=alpha,
        ),
    )


def predict(result, df):
    f = result["config"]["features"]
    if not set(f) <= set(df):
        raise ValueError("新表缺少 " + ", ".join(sorted(set(f) - set(df))))
    x = design(df, f, result["nums"])
    out = df.copy()
    key = "预测_" + result["config"]["target"]
    while key in out:
        key += "_新"
    out[key] = result["pipe"].predict(x)
    return out
