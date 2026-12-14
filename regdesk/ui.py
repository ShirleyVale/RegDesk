import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QThread, Signal
from PySide6.QtGui import QColor, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .charts import PLOTS, Canvas
from .data import JOINS, OPS, URL, change, combine, demo, profile, read
from .model import METHODS, fit, predict


def label(t, role="muted"):
    w = QLabel(t)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(role)
    w.setWordWrap(True)
    return w


def btn(t, fn, primary=False):
    w = QPushButton(t)
    if primary:
        w.setObjectName("primary")
    w.clicked.connect(lambda: fn())
    return w


def choice(values=()):
    w = QComboBox()
    w.setMinimumContentsLength(7)
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.addItems(list(values))
    return w


def number(a, b, v):
    w = QSpinBox()
    w.setRange(a, b)
    w.setValue(v)
    return w


def box(parent=None, h=False, pad=0):
    layout = (QHBoxLayout if h else QVBoxLayout)(parent)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(10)
    return layout


def row(owner, *items):
    r = box(h=True)
    for i in items:
        if i is None:
            r.addStretch()
        elif isinstance(i, str):
            r.addWidget(QLabel(i))
        else:
            r.addWidget(i)
    owner.addLayout(r)
    return r


def ask(owner, title, items, hint=""):
    w = QDialog(owner)
    w.setWindowTitle(title)
    w.setMinimumWidth(460)
    v = box(w, pad=20)
    f = QFormLayout()
    f.setSpacing(12)
    v.addLayout(f)
    for k, i in items:
        f.addRow(k, i)
    if hint:
        v.addWidget(label(hint))
    b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    b.button(QDialogButtonBox.Ok).setText("确定")
    b.button(QDialogButtonBox.Cancel).setText("取消")
    b.accepted.connect(w.accept)
    b.rejected.connect(w.reject)
    v.addWidget(b)
    # Keep the form alive until the caller has consumed all field values.
    previous = getattr(owner, "_input_dialog", None)
    if previous is not None:
        previous.deleteLater()
    owner._input_dialog = w
    return w.exec()


class Frame(QAbstractTableModel):
    def __init__(self, d, editor=None):
        super().__init__()
        self.d = d
        self.editor = editor

    def rowCount(self, parent=QModelIndex()):
        return len(self.d)

    def columnCount(self, parent=QModelIndex()):
        return len(self.d.columns)

    def headerData(self, i, o, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return str(self.d.columns[i]) if o == Qt.Horizontal else str(i + 1)

    def data(self, i, role=Qt.DisplayRole):
        if not i.isValid():
            return
        v = self.d.iat[i.row(), i.column()]
        if role == Qt.BackgroundRole and pd.isna(v):
            return QColor("#fff0d5")
        if role in (Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole):
            if pd.isna(v):
                return ""
            if role == Qt.DisplayRole and isinstance(v, float):
                return f"{v:.6g}"
            return str(v)

    def flags(self, i):
        return super().flags(i) | (Qt.ItemIsEditable if self.editor else Qt.NoItemFlags)

    def setData(self, i, v, role=Qt.EditRole):
        if role != Qt.EditRole or not self.editor:
            return False
        return self.editor(i.row(), i.column(), v)


class Grid(QTableView):
    def __init__(self):
        super().__init__()
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.verticalHeader().setDefaultSectionSize(33)
        self.horizontalHeader().setMinimumSectionSize(88)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.setWordWrap(False)

    def showdata(self, d, editor=None):
        self.frame = Frame(d, editor)
        self.setModel(self.frame)
        for i, c in enumerate(d.columns):
            self.setColumnWidth(i, min(320, max(122, len(str(c)) * 15 + 25)))
        self.horizontalHeader().setStretchLastSection(True)


class Job(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:
            self.failed.emit(str(e))


class Desk(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RegDesk   /   通用数据集回归建模与预处理工具")
        self.resize(1280, 810)
        self.setMinimumSize(980, 640)
        self.tables = {}
        self.history = {}
        self.result = None
        self.job = None
        self.current = ""
        self.dirty = False
        root = QWidget()
        self.setCentralWidget(root)
        h = box(root, True)
        h.setSpacing(0)
        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(210)
        h.addWidget(side)
        s = box(side, pad=17)
        s.addWidget(label("RegDesk", "brand"))
        s.addWidget(label("数据预处理与回归建模", "sub"))
        s.addSpacing(14)
        s.addWidget(btn("＋   导入本地文件", self.local, True))
        s.addWidget(btn("↗   从链接下载", self.remote))
        s.addWidget(btn("加载金融示例", self.example))
        s.addSpacing(15)
        s.addWidget(label("工作区数据表", "section"))
        self.list = QListWidget()
        self.list.currentTextChanged.connect(self.select)
        s.addWidget(self.list, 1)
        s.addWidget(btn("合并与连接", self.join))
        s.addWidget(btn("移除当前表", self.remove))
        s.addWidget(btn("使用帮助", self.help))
        panel = QWidget()
        h.addWidget(panel, 1)
        v = box(panel, pad=19)
        self.title = label("新建分析", "title")
        self.status = label("从左侧导入数据，或加载金融示例。")
        row(
            v,
            self.title,
            None,
            btn("撤销", self.undo),
            btn("导出数据", self.export, True),
        )
        v.addWidget(self.status)
        self.tabs = QTabWidget()
        self.welcome = QWidget()
        v.addWidget(self.welcome, 1)
        home = box(self.welcome, pad=32)
        home.addStretch()
        home.addWidget(label("从两张表开始一次回归分析", "title"))
        home.addWidget(
            label(
                "内置示例   /   240 个模拟工作日的组合收益率和市场因子，单位为百分点。"
            )
        )
        preview = Grid()
        a, b = demo()
        preview.showdata(a.head(4).merge(b, on="日期"))
        preview.setFixedHeight(177)
        home.addWidget(preview)
        home.addWidget(
            label(
                "先在组合收益表中删除重复行，再按日期连接市场因子。进入回归建模页，检查变量并运行。"
            )
        )
        row(
            home,
            btn("加载金融示例", self.example, True),
            btn("选择自己的数据", self.local),
            None,
        )
        home.addStretch()
        self.tabs.hide()
        v.addWidget(self.tabs)

        def page(t):
            w = QWidget()
            self.tabs.addTab(w, t)
            return box(w, pad=14)

        p = page("数据表")
        self.grid = Grid()
        row(
            p,
            btn("预处理", self.process, True),
            btn("添加行", self.append),
            btn("删除选中行", self.delete),
            None,
            label("双击编辑，浅黄色表示缺失值"),
        )
        p.addWidget(self.grid)
        p = page("字段概览")
        self.stats = Grid()
        row(
            p,
            label("按字段检查缺失率、数据类型与分布"),
            None,
            btn("导出概览", lambda: self.saveframe(profile(self.df), "概览")),
        )
        p.addWidget(self.stats)
        p = page("探索绘图")
        self.plot = Canvas()
        self.kind = choice(PLOTS)
        self.kind.setMinimumWidth(155)
        self.x, self.y = choice(), choice()
        row(
            p,
            self.kind,
            "X",
            self.x,
            "Y",
            self.y,
            btn("绘制", self.draw, True),
            btn("保存图像", lambda: self.savepic(self.plot)),
        )
        p.addWidget(label("单变量图只读取 X。折线按当前行顺序连接，趋势线仅作描述。"))
        p.addWidget(self.plot, 1)
        p = page("回归建模")
        area = box(h=True)
        p.addLayout(area, 1)
        left = box()
        area.addLayout(left, 4)
        self.target = choice()
        left.addWidget(label("因变量 Y    /    选择数值目标", "score"))
        left.addWidget(self.target)
        left.addWidget(label("自变量 X    /    可多选", "score"))
        self.features = QListWidget()
        left.addWidget(self.features)
        row(
            left,
            btn("全选", lambda: self.check(True)),
            btn("清空", lambda: self.check(False)),
            None,
        )
        area.addSpacing(18)
        right = box()
        area.addLayout(right, 5)
        right.addWidget(label("模型与验证", "score"))
        form = QFormLayout()
        form.setSpacing(10)
        right.addLayout(form)
        self.method = choice(METHODS)
        self.time = choice()
        self.percent = number(10, 40, 20)
        self.folds = number(2, 10, 5)
        self.seed = number(0, 9999999, 42)
        self.alpha = QDoubleSpinBox()
        self.alpha.setDecimals(5)
        self.alpha.setRange(0.00001, 100000)
        self.alpha.setValue(1)
        self.alpha.setEnabled(False)
        self.method.currentIndexChanged.connect(
            lambda i: self.alpha.setEnabled(i in (1, 2))
        )
        for k, i in [
            ("回归方法", self.method),
            ("时间列", self.time),
            ("测试比例 %", self.percent),
            ("交叉验证折数", self.folds),
            ("随机种子", self.seed),
            ("正则强度 α", self.alpha),
        ]:
            form.addRow(k, i)
        right.addWidget(
            label(
                "指定时间列后，按时间先后留出测试集，并在训练段内扩展窗口验证。未指定时采用随机划分和 K 折验证。"
            )
        )
        right.addWidget(
            label("自动处理缺失与类别编码。避免选择 ID、未来信息或目标衍生列。")
        )
        right.addStretch()
        row(right, btn("读取配置", self.loadconfig), btn("运行回归", self.run, True))
        self.target.currentTextChanged.connect(self.refresh_features)
        self.time.currentTextChanged.connect(self.refresh_features)
        p = page("验证结果")
        self.score = label("", "score")
        row(
            p,
            self.score,
            btn("预测其他表", self.score_other),
            btn("导出结果包", self.report, True),
        ).setStretch(0, 1)
        self.rtabs = QTabWidget()
        self.out = []
        for name in ["验证指标", "系数与重要性", "测试明细"]:
            g = Grid()
            self.out.append(g)
            self.rtabs.addTab(g, name)
        self.diag = Canvas()
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.rtabs)
        split.addWidget(self.diag)
        split.setSizes([225, 295])
        p.addWidget(split, 1)
        self.note = label("")
        self.note.setMaximumHeight(54)
        row(
            p,
            self.note,
            btn("切换诊断图", self.flip),
            btn("保存图像", lambda: self.savepic(self.diag)),
        ).setStretch(0, 1)
        p = page("操作记录")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        p.addWidget(self.log)
        p.addWidget(btn("导出记录", self.savelog))
        self.tabs.currentChanged.connect(self.tab)
        self.tabs.setTabEnabled(4, False)
        self.tabs.setEnabled(False)
        self.statusBar().showMessage(
            "就绪    /    Ctrl+O 导入文件     Ctrl+Z 撤销当前表的上一次编辑"
        )
        for key, fn in [
            ("Ctrl+O", self.local),
            ("Ctrl+Z", self.undo),
            ("Ctrl+S", self.export),
        ]:
            QShortcut(key, self, activated=fn)
        sys.excepthook = self.error

    def error(self, typ, e, tb):
        traceback.print_exception(typ, e, tb)
        self.warn(str(e))

    def warn(self, t):
        self.statusBar().showMessage("操作未完成")
        QMessageBox.warning(self, "请检查输入", t)

    def record(self, t):
        self.log.appendPlainText(
            datetime.now().strftime("%H:%M:%S  ") + self.current + "   " + t
        )
        self.statusBar().showMessage(self.score.text() if t.startswith("{") else t)

    @property
    def df(self):
        return self.tables[self.current]

    def put(self, name, d):
        key = name
        i = 1
        while key in self.tables:
            i += 1
            key = f"{name} ({i})"
        self.tables[key] = d
        self.history[key] = []
        self.list.addItem(key)
        self.list.setCurrentRow(self.list.count() - 1)
        self.record(f"载入 {len(d)} 行 × {len(d.columns)} 列")
        return key

    def select(self, key):
        self.current = key
        self.title.setText(key[:45] if key else "新建分析")
        self.tabs.setCurrentIndex(0)
        self.refresh()

    def refresh(self):
        self.tabs.setEnabled(bool(self.current))
        self.tabs.setVisible(bool(self.current))
        self.welcome.setVisible(not self.current)
        self.tabs.setTabEnabled(4, False)
        self.result = None
        self.plot.figure.clear()
        self.plot.draw_idle()
        d = self.df if self.current else pd.DataFrame()
        self.grid.showdata(d, self.edit)
        self.status.setText(
            f"{len(d):,} 行      /      {len(d.columns)} 列      /      {int(d.isna().sum().sum())} 个缺失值      /      {int(d.duplicated().sum())} 条重复记录"
            if self.current
            else "请导入数据。"
        )
        for w in (self.x, self.y, self.target, self.time):
            w.blockSignals(True)
            w.clear()
            if w == self.time:
                w.addItem("不指定（随机划分）")
            w.addItems(list(d.columns))
            w.blockSignals(False)
        if self.current:
            ns = list(d.select_dtypes(include="number"))
            if ns:
                self.target.setCurrentText(ns[0])
                self.x.setCurrentText(ns[min(1, len(ns) - 1)])
                self.y.setCurrentText(ns[0])
            if {"组合收益率", "日期", "市场因子"} <= set(d):
                self.target.setCurrentText("组合收益率")
                self.time.setCurrentText("日期")
            self.features.clear()
            self.refresh_features()
            if self.time.currentIndex() > 0:
                self.check(True)
        self.tab(self.tabs.currentIndex())

    def tab(self, i):
        if i == 1 and self.current:
            self.stats.showdata(profile(self.df))

    def refresh_features(self, *_):
        if not self.current:
            return
        selected = self.selected()
        self.features.clear()
        for c in self.df:
            if c == self.target.currentText() or (
                self.time.currentIndex() > 0 and c == self.time.currentText()
            ):
                continue
            item = QListWidgetItem(c, self.features)
            item.setCheckState(Qt.Checked if c in selected else Qt.Unchecked)

    def selected(self):
        return [
            self.features.item(i).text()
            for i in range(self.features.count())
            if self.features.item(i).checkState() == Qt.Checked
        ]

    def check(self, on):
        for i in range(self.features.count()):
            self.features.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def async_run(self, fn, after):
        if self.job and self.job.isRunning():
            return
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage("正在处理，请稍候…")
        self.job = Job(fn)
        self.job.done.connect(after)
        self.job.failed.connect(self.warn)
        self.job.finished.connect(self.finished)
        self.job.start()

    def finished(self):
        self.centralWidget().setEnabled(True)

    def local(self):
        if not self.centralWidget().isEnabled():
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "导入数据", "", "表格 (*.csv *.tsv *.txt *.xlsx *.json)"
        )
        for f in files:
            try:
                sheet = 0
                if f.lower().endswith(".xlsx"):
                    with pd.ExcelFile(f) as book:
                        names = book.sheet_names
                    if len(names) > 1:
                        sheet, ok = QInputDialog.getItem(
                            self, "Excel", "选择工作表", names, 0, False
                        )
                        if not ok:
                            continue
                self.put(Path(f).stem, read(f, sheet))
            except Exception as e:
                self.warn(Path(f).name + "\n" + str(e))

    def remote(self):
        url, ok = QInputDialog.getText(
            self, "下载数据", "粘贴可信 HTTP(S) 文件直链（上限 30 MB）", text=URL
        )
        if not ok:
            return
        url = url.strip()
        if not url.lower().startswith(("https://", "http://")):
            return self.warn("只接受 HTTP(S) 地址。")
        self.async_run(lambda: read(url), lambda d: self.put("在线数据", d))

    def example(self):
        a, b = demo()
        key = self.put("组合收益", a)
        self.put("市场因子", b)
        self.list.setCurrentRow(list(self.tables).index(key))
        self.record(
            "模拟数据，单位为百分点。请先预处理删除重复行，再按日期一对一左连接市场因子。"
        )

    def remove(self):
        if not self.current:
            return
        if (
            QMessageBox.question(self, "移除", "移除当前表及撤销记录？磁盘文件将保留。")
            == QMessageBox.Yes
        ):
            k = self.current
            self.list.takeItem(self.list.currentRow())
            del self.tables[k], self.history[k]

    def update_table(self, d, why, save=True):
        h = self.history[self.current]
        if save:
            h.append(self.df)
            if len(h) > 10:
                h.pop(0)
        self.tables[self.current] = d.reset_index(drop=True)
        self.dirty = True
        self.refresh()
        self.record(why + f"，现有 {len(d)} 行")

    def undo(self):
        if (
            self.current
            and self.centralWidget().isEnabled()
            and self.history[self.current]
        ):
            self.update_table(self.history[self.current].pop(), "撤销", False)

    def edit(self, i, j, v):
        try:
            d = self.df.copy()
            c = d.columns[j]
            if v == "":
                v = np.nan
            elif pd.api.types.is_bool_dtype(d[c]):
                if v.lower() not in ["true", "false"]:
                    raise ValueError("布尔列请输入 True 或 False。")
                v = v.lower() == "true"
            elif pd.api.types.is_numeric_dtype(d[c]):
                try:
                    v = float(v)
                except ValueError:
                    d[c] = d[c].astype(object)
                else:
                    if pd.api.types.is_integer_dtype(d[c]) and not v.is_integer():
                        d[c] = d[c].astype(float)
            elif pd.api.types.is_datetime64_any_dtype(d[c]):
                v = pd.Timestamp(v)
            d.iat[i, j] = v
            self.update_table(d, f"编辑第 {i + 1} 行 {c}")
            self.grid.setCurrentIndex(self.grid.model().index(i, j))
            return True
        except Exception as e:
            self.warn(str(e))
            return False

    def append(self):
        self.update_table(self.df.reindex(range(len(self.df) + 1)), "追加空行")
        self.grid.scrollToBottom()

    def delete(self):
        idx = {i.row() for i in self.grid.selectedIndexes()}
        if not idx or len(idx) >= len(self.df):
            return self.warn("请选中部分行，至少保留一行。")
        if (
            QMessageBox.question(self, "删除选中行", f"删除 {len(idx)} 行？")
            == QMessageBox.Yes
        ):
            self.update_table(self.df.drop(index=list(idx)), f"删除 {len(idx)} 行")

    def process(self):
        op, c, cond, arg = (
            choice(OPS),
            choice(self.df.columns),
            choice(["=", "≠", ">", "≥", "<", "≤", "包含"]),
            QLineEdit(),
        )
        c.setCurrentIndex(max(0, self.grid.currentIndex().column()))

        def toggle(i):
            cond.setEnabled(i == 2)
            arg.setEnabled(i in (2, 5, 13, 20))
            c.setEnabled(i not in (0, 20))

        op.currentIndexChanged.connect(toggle)
        toggle(0)
        if ask(
            self,
            "数据预处理",
            [("操作", op), ("字段", c), ("筛选条件", cond), ("值或新列名", arg)],
            "类型转换失败会置空。滞后、差分和变化率按当前行顺序计算。建模时推荐保留缺失值，由模型在训练折内填补。",
        ):
            vals = op.currentText(), c.currentText(), arg.text(), cond.currentText()
            self.update_table(
                change(self.df, *vals),
                " ".join(
                    v
                    for v in [
                        vals[0],
                        vals[1] if c.isEnabled() else "",
                        vals[3] if cond.isEnabled() else "",
                        vals[2] if arg.isEnabled() else "",
                    ]
                    if v
                ),
            )

    def join(self):
        names = [x for x in self.tables if x != self.current]
        if not self.current or not names:
            return self.warn("请先加载至少两张表。")
        b, mode, l, r, rule = (
            choice(names),
            choice(JOINS),
            choice(self.df.columns),
            choice(),
            choice(["1:1", "m:1", "1:m"]),
        )

        def keys(k):
            r.clear()
            r.addItems(list(self.tables[k].columns))
            r.setCurrentText(l.currentText())

        b.currentTextChanged.connect(keys)
        keys(names[0])
        mode.currentIndexChanged.connect(
            lambda i: [w.setEnabled(i > 0) for w in (l, r, rule)]
        )
        mode.setCurrentIndex(1)
        if ask(
            self,
            "合并与连接",
            [
                ("右表", b),
                ("合并方式", mode),
                ("左表键", l),
                ("右表键", r),
                ("匹配关系", rule),
            ],
            "1 表示键唯一，m 表示允许重复。结果存为新表，原表保留。",
        ):
            a = self.current
            d = combine(
                self.df,
                self.tables[b.currentText()],
                mode.currentText(),
                l.currentText(),
                r.currentText(),
                rule.currentText(),
            )
            self.put("合并结果", d)
            self.dirty = True
            self.record(
                f"{a} 与 {b.currentText()} "
                + mode.currentText()
                + (
                    " "
                    + l.currentText()
                    + " = "
                    + r.currentText()
                    + " "
                    + rule.currentText()
                    if mode.currentIndex()
                    else ""
                )
            )

    def draw(self):
        self.plot.explore(
            self.df, self.kind.currentText(), self.x.currentText(), self.y.currentText()
        )

    def run(self):
        cfg = dict(
            target=self.target.currentText(),
            features=self.selected(),
            method=self.method.currentText(),
            time=self.time.currentText() if self.time.currentIndex() > 0 else "",
            percent=self.percent.value(),
            folds=self.folds.value(),
            seed=self.seed.value(),
            alpha=self.alpha.value(),
        )
        d = self.df
        self.async_run(lambda: fit(d, **cfg), self.display)

    def display(self, r):
        self.result = r
        for w, k in zip(self.out, ["metrics", "coef", "detail"]):
            w.showdata(r[k])
        t = r["metrics"].iloc[0]
        self.score.setText(
            f"{r['config']['method']}    R²  {t['R²']:.3f}     RMSE  {t.RMSE:.3f}     MAE  {t.MAE:.3f}"
        )
        self.note.setText(r["notes"])
        self.note.setToolTip(r["notes"])
        self.diag.diagnostics(r)
        self.second = False
        self.rtabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(4, True)
        self.tabs.setCurrentIndex(4)
        self.record(
            json.dumps(r["config"], ensure_ascii=False) + "   " + self.score.text()
        )

    def flip(self):
        self.second = not self.second
        (self.diag.errors if self.second else self.diag.diagnostics)(self.result)

    def score_other(self):
        names = [x for x in self.tables if x != self.current]
        if not names:
            return self.warn("请先导入另一张包含相同自变量的表，再在训练表上运行回归。")
        k, ok = QInputDialog.getItem(
            self, "批量预测", "选择含相同自变量的表", names, 0, False
        )
        if ok:
            out = predict(self.result, self.tables[k])
            self.saveframe(out, "预测结果")

    def saveframe(self, d, name):
        f, _ = QFileDialog.getSaveFileName(
            self, "保存", name + ".csv", "CSV (*.csv);;Excel (*.xlsx)"
        )
        if f:
            if f.lower().endswith(".xlsx"):
                d.to_excel(f, index=False)
            else:
                d.to_csv(f, index=False, encoding="utf-8-sig")
            self.record("已导出 " + Path(f).name)

    def export(self):
        if self.current:
            self.saveframe(self.df, "处理后数据")

    def savepic(self, canvas):
        if not canvas.figure.axes:
            return self.warn("请先绘图。")
        f, _ = QFileDialog.getSaveFileName(
            self, "保存图像", "分析图.png", "PNG (*.png);;SVG (*.svg)"
        )
        if f:
            canvas.figure.savefig(f, dpi=180)

    def savelog(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "导出记录", "操作记录.txt", "文本 (*.txt)"
        )
        if f:
            Path(f).write_text(self.log.toPlainText(), encoding="utf-8")

    def report(self):
        dest = QFileDialog.getExistingDirectory(self, "选择存放结果包的目录")
        if dest:
            self.bundle(Path(dest))

    def bundle(self, dest):
        path = dest / datetime.now().strftime("RegDesk_%Y%m%d_%H%M%S_%f")
        path.mkdir()
        r = self.result
        for n, k in zip(
            ["验证指标", "模型参数", "测试明细"], ["metrics", "coef", "detail"]
        ):
            r[k].to_csv(path / (n + ".csv"), index=False, encoding="utf-8-sig")
        (path / "配置.json").write_text(
            json.dumps(r["config"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (path / "记录.txt").write_text(
            r["notes"] + "\n" + self.log.toPlainText(), encoding="utf-8"
        )
        for fn, n in [
            (self.diag.diagnostics, "拟合诊断"),
            (self.diag.errors, "误差诊断"),
        ]:
            fn(r)
            self.diag.figure.savefig(path / (n + ".png"), dpi=165)
        self.diag.diagnostics(r)
        self.second = False
        self.record("结果已保存至 " + str(path))
        return path

    def loadconfig(self):
        f, _ = QFileDialog.getOpenFileName(self, "读取建模配置", "", "配置 (*.json)")
        if not f:
            return
        cfg = json.loads(Path(f).read_text(encoding="utf-8"))
        if not set(
            cfg["features"] + [cfg["target"]] + ([cfg["time"]] if cfg["time"] else [])
        ) <= set(self.df):
            raise ValueError("配置中的字段与当前表不符。")
        self.target.setCurrentText(cfg["target"])
        self.time.setCurrentIndex(0)
        if cfg["time"]:
            self.time.setCurrentText(cfg["time"])
        self.method.setCurrentText(cfg["method"])
        for k in ["alpha", "seed", "percent", "folds"]:
            getattr(self, k).setValue(cfg[k])
        for i in range(self.features.count()):
            item = self.features.item(i)
            item.setCheckState(
                Qt.Checked if item.text() in cfg["features"] else Qt.Unchecked
            )

    def help(self):
        QMessageBox.information(
            self,
            "RegDesk  /  快速开始",
            "1   从本地导入 CSV、TSV、TXT、XLSX 或 JSON，也可下载文件直链。\n\n2   加载金融示例后对组合收益删除重复行，以日期一对一左连接市场因子。收益与因子单位均为百分点，数据为模拟值。\n\n3   在回归建模页指定 Y 和 X。日期用于切分，请勿把当天才知道的变量当作事前预测信息。\n\n4   运行后查看测试指标与残差，可导出结果包。切换表或编辑将清空模型，请先导出。\n\n5   数据仅保存在内存，退出前请导出。请只导入可信文件。",
        )

    def closeEvent(self, e):
        if self.job and self.job.isRunning():
            e.ignore()
            return
        if (
            self.dirty
            and QMessageBox.question(
                self, "退出", "退出会丢弃内存中的数据和处理记录。已导出所需内容并退出？"
            )
            != QMessageBox.Yes
        ):
            e.ignore()


def create_app():
    app = QApplication.instance() or QApplication(sys.argv)
    if app.platformName() == "offscreen" and sys.platform == "win32":
        from PySide6.QtGui import QFont, QFontDatabase

        for face in ["msyh.ttc", "msyhbd.ttc"]:
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + face)
        app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyle("Fusion")
    app.setStyleSheet(Path(__file__).with_name("style.qss").read_text(encoding="utf-8"))
    return app
