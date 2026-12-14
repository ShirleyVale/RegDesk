import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from regdesk.data import JOINS, OPS, change, combine, demo, profile, read
from regdesk.model import METHODS, fit, predict


class Workflow(unittest.TestCase):
    def setUp(self):
        self.a, self.b = demo()
        self.d = self.a.drop_duplicates().merge(self.b)
        self.f = ["市场因子", "规模因子"]

    def run_demo(self, d):
        return fit(d, "组合收益率", self.f, time="日期")

    def test_keys(self):
        with self.assertRaises(ValueError):
            combine(self.a, self.b, "左连接", "日期", "日期")
        self.assertEqual(
            len(combine(self.a, self.b, "左连接", "日期", "日期", "m:1")), 241
        )
        for mode in list(JOINS)[1:]:
            pd.testing.assert_frame_equal(
                combine(change(self.a, OPS[0], "日期"), self.b, mode, "日期", "日期"),
                self.d,
            )

    def test_missing_key(self):
        self.b.loc[0, "日期"] = None
        with self.assertRaises(ValueError):
            combine(self.a, self.b, "左连接", "日期", "日期")

    def test_append(self):
        d = combine(self.a, self.b, list(JOINS)[0], None, None)
        self.assertEqual(d.shape, (481, 4))

    def test_io(self):
        with TemporaryDirectory() as tmp:
            for ext in ["csv", "xlsx", "tsv", "json"]:
                path = Path(tmp) / ("数据." + ext)
                if ext == "xlsx":
                    self.b.to_excel(path, index=False)
                elif ext == "json":
                    self.b.to_json(path, orient="records")
                else:
                    self.b.to_csv(
                        path,
                        index=False,
                        encoding="gb18030",
                        sep="\t" if ext == "tsv" else ",",
                    )
                pd.testing.assert_frame_equal(read(path), self.b)

    def test_changes(self):
        d = pd.DataFrame({"x": [1.0, 2.0, 4.0, None], "s": [" a", "b", "c", "d"]})
        for i, k in enumerate(OPS):
            arg = "new" if i in (5, 20) else "1"
            dd = change(d, k, "s" if i == 9 else "x", arg)
            self.assertTrue(len(dd))
        self.assertEqual(change(d, OPS[17], "x").iloc[1, -1], 100.0)
        self.assertEqual(profile(d).iloc[0]["缺失"], 1)
        self.assertTrue(pd.isna(d.iloc[-1, 0]))

    def test_holdout(self):
        r = self.run_demo(self.d.sample(frac=1, random_state=42))
        self.assertAlmostEqual(r["metrics"].iloc[0]["R²"], 0.719153, 6)
        self.assertEqual(r["detail"]["时间"].iloc[0], "2024-09-26")
        self.assertAlmostEqual(r["coef"].iloc[1]["HC3 标准误"], 0.027552, 6)

    def test_no_leak(self):
        a = self.run_demo(self.d)
        self.d.loc[192:, "组合收益率"] += 100
        self.d.loc[192:, "规模因子"] = 10000
        b = self.run_demo(self.d)
        pd.testing.assert_frame_equal(a["coef"], b["coef"])
        pd.testing.assert_frame_equal(a["metrics"].iloc[3:], b["metrics"].iloc[3:])

    def test_all_methods(self):
        self.d["类型"] = np.where(self.d.index % 2, "A", "B")
        for method in METHODS:
            r = fit(
                self.d, "组合收益率", self.f + ["类型"], method, folds=3, alpha=0.01
            )
            self.assertEqual(predict(r, self.d).shape, (240, 6))
            self.assertTrue(r["metrics"].RMSE.notna().all())

    def test_rejections(self):
        for x in ([], ["组合收益率"], ["日期"]):
            with self.assertRaises(ValueError):
                fit(self.d, "组合收益率", x, time="日期")
        self.d.loc[0, "日期"] = self.d.loc[1, "日期"]
        with self.assertRaises(ValueError):
            self.run_demo(self.d)

    def test_rank(self):
        self.d["规模因子"] = self.d["市场因子"]
        self.assertIn("秩不足", self.run_demo(self.d)["notes"])

    def test_ui(self):
        from regdesk.charts import PLOTS
        from regdesk.ui import Desk, create_app

        app = create_app()
        w = Desk()
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialogButtonBox

        w.example()
        for action in (w.process, w.join):
            QTimer.singleShot(
                5,
                lambda: (
                    app.activeModalWidget()
                    .findChild(QDialogButtonBox)
                    .button(QDialogButtonBox.Ok)
                    .click()
                ),
            )
            action()
        pd.testing.assert_frame_equal(w.df, self.d)
        self.assertEqual(w.selected(), self.f)
        for k in PLOTS:
            w.plot.explore(w.df, k, *self.f)
        w.run()
        w.job.wait(30000)
        for _ in range(4):
            app.processEvents()
        self.assertIsNotNone(w.result)
        self.assertTrue(w.grid.model().setData(w.grid.model().index(1, 1), "99"))
        self.assertIsNone(w.result)
        w.undo()
        pd.testing.assert_frame_equal(w.df, self.d)
        w.dirty = False
        w.close()
