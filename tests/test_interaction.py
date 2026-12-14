"""Exercise the same tabs, buttons and dropdowns a desktop user clicks."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLineEdit, QPushButton

from regdesk.charts import line_data
from regdesk.data import OPS, demo
from regdesk.ui import Desk, create_app


class Interactions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()

    def setUp(self):
        self.w = Desk()
        self.w.resize(980, 640)
        self.w.show()
        a, b = demo()
        self.w.put("合并结果", a.drop_duplicates().merge(b))
        self.app.processEvents()

    def tearDown(self):
        self.w.dirty = False
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def press(self, text):
        button = next(
            b
            for b in self.w.findChildren(QPushButton)
            if b.isVisible() and b.text() == text
        )
        self.assertTrue(button.isEnabled())
        QTest.mouseClick(button, Qt.LeftButton)
        self.app.processEvents()

    def tab(self, num, tabs=None):
        tabs = tabs or self.w.tabs
        bar = tabs.tabBar()
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(num).center())
        self.app.processEvents()
        self.assertEqual(tabs.currentIndex(), num)

    def choose(self, combo, text):
        self.assertTrue(combo.isVisible() and combo.isEnabled())
        QTest.mouseClick(combo, Qt.LeftButton)
        self.app.processEvents()
        view = combo.view()
        self.assertTrue(view.isVisible())
        idx = combo.model().index(combo.findText(text), 0)
        view.scrollTo(idx)
        # Move through the popup as a user would, past Qt's opening click guard.
        QTest.qWait(220)
        QTest.mouseMove(view.viewport(), view.visualRect(idx).center())
        QTest.mouseClick(
            view.viewport(), Qt.LeftButton, pos=view.visualRect(idx).center()
        )
        self.app.processEvents()
        self.assertEqual(combo.currentText(), text)

    def dialog(self, button, inspect):
        errors = []

        def visit():
            dlg = self.app.activeModalWidget()
            try:
                inspect(
                    dlg,
                    dlg.findChildren(QComboBox),
                    dlg.findChild(QLineEdit),
                    dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok),
                )
            except Exception as exc:
                errors.append(exc)
            finally:
                if dlg.isVisible():
                    dlg.reject()

        QTimer.singleShot(60, visit)
        self.press(button)
        if errors:
            raise errors[0]

    def test_filter_from_preprocessing(self):
        before = self.w.df.copy()

        def inspect(dlg, boxes, arg, ok):
            op, col, cond = boxes
            self.assertFalse(col.isVisible())
            self.assertFalse(cond.isVisible())
            self.choose(op, "按列筛选")
            self.choose(col, "市场因子")
            self.choose(cond, ">")
            QTest.mouseClick(ok, Qt.LeftButton)
            self.assertTrue(dlg.isVisible())
            QTest.keyClicks(arg, "0")
            QTest.mouseClick(ok, Qt.LeftButton)
            self.assertFalse(dlg.isVisible())

        self.dialog("预处理", inspect)
        pd.testing.assert_frame_equal(
            self.w.df, before.loc[before.市场因子 > 0].reset_index(drop=True)
        )
        self.press("撤销")
        pd.testing.assert_frame_equal(self.w.df, before)

    def test_filter_shortcut_and_conditions(self):
        before = self.w.df.copy()
        for i, cond in enumerate(["=", "≠", ">", "≥", "<", "≤", "包含"]):

            def inspect(dlg, boxes, arg, ok):
                op, col, compare = boxes
                self.assertEqual(op.currentText(), "按列筛选")
                self.choose(col, "日期")
                self.choose(compare, cond)
                QTest.keyClicks(arg, "2024-02" if cond == "包含" else "2024-02-02")
                QTest.mouseClick(ok, Qt.LeftButton)

            self.dialog("按列筛选", inspect)
            date = before.日期
            mask = [
                date == "2024-02-02",
                date != "2024-02-02",
                date > "2024-02-02",
                date >= "2024-02-02",
                date < "2024-02-02",
                date <= "2024-02-02",
                date.str.contains("2024-02"),
            ][i]
            pd.testing.assert_frame_equal(
                self.w.df, before[mask].reset_index(drop=True)
            )
            self.press("撤销")

    def test_all_preprocess_controls(self):
        def inspect(dlg, boxes, arg, ok):
            op, col, cond = boxes
            for i, name in enumerate(OPS):
                op.setCurrentText(name)
                self.app.processEvents()
                self.assertEqual(col.isVisible(), i not in [0, 20], name)
                self.assertEqual(cond.isVisible(), i == 2, name)
                self.assertEqual(arg.isVisible(), i in [2, 5, 13, 20], name)
                for w in (col, cond, arg):
                    if w.isVisible():
                        self.assertTrue(w.isEnabled(), name)

        self.dialog("预处理", inspect)

    def test_results_before_and_after(self):
        w = self.w
        self.tab(4)
        self.assertEqual(w.results_stack.currentIndex(), 0)
        self.press("前往回归建模")
        self.assertEqual(w.tabs.currentIndex(), 3)
        viewport = w.features.viewport()
        y = w.features.visualItemRect(w.features.item(0)).center().y()
        for x, count in [(52, 1), (12, 2), (140, 1), (52, 2)]:
            QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(x, y))
            self.assertEqual(len(w.selected()), count)
        self.press("运行回归")
        self.assertTrue(w.job.wait(20000))
        QTest.qWait(100)
        self.assertEqual(w.tabs.currentIndex(), 4)
        self.assertEqual(w.results_stack.currentIndex(), 1)
        self.assertAlmostEqual(w.result["metrics"].iloc[0]["R²"], 0.719153, 6)
        for i in [1, 2, 0]:
            self.tab(i, w.rtabs)
            self.assertGreater(w.out[i].model().rowCount(), 0)
        self.press("切换诊断图")
        self.assertTrue(w.second)
        self.tab(0)
        self.press("添加行")
        self.tab(4)
        self.assertEqual(w.results_stack.currentIndex(), 0)

    def test_line_reproduction(self):
        w = self.w
        before = w.df.copy()
        self.tab(2)
        self.choose(w.kind, "折线图")
        self.choose(w.x, "规模因子")
        self.choose(w.y, "市场因子")
        QTest.qWait(280)

        def values():
            return w.plot.figure.axes[0].lines[0].get_xdata()

        self.assertEqual(len(values()), 236)
        self.assertTrue((np.diff(values()) >= 0).all())
        self.choose(w.order, "按原行顺序")
        QTest.qWait(280)
        self.assertEqual((np.diff(values()) < 0).sum(), 114)
        self.press("按日期查看")
        self.assertEqual(w.x.currentText(), "日期")
        self.assertEqual(len(values()), 240)
        pd.testing.assert_frame_equal(w.df, before)
        for k in range(6):
            w.kind.setCurrentIndex(k)
            self.assertEqual(w.y.isEnabled(), k in (0, 1))
            self.assertEqual(w.x.isEnabled(), k != 4)
        w.kind.setCurrentIndex(2)
        w.draw()
        self.assertFalse(w.save_plot.isEnabled())
        self.assertFalse(w.plot.figure.axes)

    def test_dates_and_missing(self):
        d = pd.DataFrame(
            {"x": ["2025-10-01", "2025-2-15", "2025-2-14"], "y": [4, np.nan, 7]}
        )
        pts, dates = line_data(d, "x", "y")
        self.assertTrue(dates and pts.x.is_monotonic_increasing)
        self.assertTrue(pd.isna(pts.y.iloc[1]))
        self.assertEqual(list(pts.index), [2, 1, 0])
        d.x = ["10", "2", "2"]
        pts, _ = line_data(d, "x", "y")
        self.assertEqual(list(pts.index), [1, 2, 0])
