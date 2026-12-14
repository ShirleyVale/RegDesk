import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
from PySide6.QtTest import QTest

from regdesk.automatic import analyze, html_report, prepare, suggest
from regdesk.compare import (
    compare_fields,
    compare_models,
    key_changes,
    merge_tables,
    preview,
    recommend_keys,
)
from regdesk.data import JOINS, demo
from regdesk.ui import Desk, create_app
from regdesk.workflows import AutoDialog, TablesDialog


class Automatic(unittest.TestCase):
    def setUp(self):
        self.a, self.b = demo()
        self.d = self.a.drop_duplicates().merge(self.b)

    def test_suggest_and_clean(self):
        self.assertEqual(suggest(self.d)[1:], ("组合收益率", ["日期"]))
        self.assertEqual(suggest(self.b)[1], "")
        d = self.d.copy()
        d["编号"] = range(len(d))
        d["常量"] = 1
        d["预测结果"] = d["组合收益率"] + 0.001
        d["重复目标"] = d["组合收益率"]
        d["比例"] = (d["规模因子"] * 10).round(3).astype("string") + "%"
        z, f, check = prepare(d, "组合收益率", "日期")
        self.assertEqual(f, ["市场因子", "规模因子", "比例"])
        self.assertEqual(z["比例"].iloc[0], 15.227)
        self.assertIn("百分数转为百分点", check["类型或转换"].values)
        self.assertTrue(d["比例"].iloc[0].endswith("%"))

    def test_selection_never_uses_holdout_scores(self):
        a = self.d.copy()
        _, r = analyze(a, "组合收益率", "日期")
        a.loc[192:, "组合收益率"] += 100
        _, changed = analyze(a, "组合收益率", "日期")
        pd.testing.assert_frame_equal(r["board"], changed["board"])
        self.assertEqual(r["config"], changed["config"])
        self.assertEqual(len(r["board"]), 9)
        self.assertEqual(r["config"]["method"], "套索回归 Lasso")
        self.assertIn("0.5935", html_report(r))
        self.assertGreater(changed["metrics"].iloc[0].RMSE, 99)

    def test_private_numeric_and_text(self):
        r = np.random.default_rng(11)
        x = r.normal(size=72)
        d = pd.DataFrame(
            {
                "<x>": x,
                "类别": np.where(x > 0, "甲", "乙"),
                "target": x + r.normal(size=len(x)),
            }
        )
        _, out = analyze(d, "target")
        self.assertIn("&lt;x&gt;", html_report(out, True))
        self.assertEqual(len(out["importance"]), 2)
        self.assertIn("随机留出", html_report(out))

    def test_merge(self):
        self.assertEqual(recommend_keys(self.a, self.b), ("日期", "日期"))
        z, note = merge_tables(self.a, self.b, "左连接", "日期", "日期", True)
        self.assertIn("240/240", note)
        self.assertEqual(len(self.a), 241)
        pd.testing.assert_frame_equal(self.d, z)
        with self.assertRaises(ValueError):
            preview(self.a, self.a, "左连接", "日期", "日期")
        with self.assertRaises(ValueError):
            preview(self.a, self.b.assign(日期="x"), "左连接", "日期", "日期")
        self.assertEqual(len(merge_tables(self.a, self.a, list(JOINS)[0])[0]), 482)

    def test_differences(self):
        v = self.d.copy()
        v.loc[0, "组合收益率"] += 1
        v.loc[1, "日期"] = "2025-05-02"
        cmp = key_changes(self.d, v, "日期", "日期")
        self.assertEqual(len(cmp), 3)
        self.assertEqual(set(cmp["差异"]), {"仅左表", "仅右表", "值不同"})
        field = compare_fields(self.d, v)
        self.assertAlmostEqual(field.iloc[1, 4], 1 / 240)

    def test_paired(self):
        result, note, out = compare_models(
            {"甲": self.d.iloc[:120], "乙": self.d.iloc[120:].drop(columns="规模因子")},
            "组合收益率",
            "日期",
            True,
        )
        self.assertEqual(result.shape[0], 2)
        self.assertIn("市场因子", note)
        for r in out.values():
            self.assertEqual(r["config"]["features"], ["市场因子"])

    def test_desktop(self):
        app = create_app()
        w = Desk()
        w.show()
        w.example()
        dlg = TablesDialog(w)
        dlg.finish("auto")
        self.assertEqual(len(dlg.output), 240)
        w.put("合并结果", dlg.output)
        options = AutoDialog(w, w.df)
        self.assertTrue(options.start.isEnabled())
        w.automate(*options.params())
        self.assertTrue(w.job.wait(60000))
        QTest.qWait(200)
        app.processEvents()
        self.assertEqual(w.rtabs.currentIndex(), 3)
        self.assertIn("模型选择", w.summary.toPlainText())
        self.assertEqual(w.method.currentText(), "套索回归 Lasso")
        with TemporaryDirectory() as tmp:
            p = w.bundle(Path(tmp))
            self.assertTrue((p / "自动分析报告.html").is_file())
            self.assertTrue((p / "变量贡献.csv").is_file())
        w.tabs.setCurrentIndex(3)
        w.method.setCurrentIndex(0)
        w.run()
        self.assertTrue(w.job.wait(20000))
        QTest.qWait(150)
        self.assertFalse(w.rtabs.isTabVisible(3))
        self.assertTrue(w.diag.isVisible())
        w.dirty = False
        w.close()
