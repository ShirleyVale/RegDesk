import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    Qt,
    QThread,
    QTimer,
    Signal,
)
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
    QStackedWidget,
    QStyledItemDelegate,
    QTableView,
    QTabWidget,
    QTextBrowser,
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


def ask(owner, title, items, hint="", setup=None):
    w = QDialog(owner)
    w.setWindowTitle(title)
    w.setMinimumWidth(460)
    v = box(w, pad=20)
    f = QFormLayout()
    f.setSpacing(12)
    v.addLayout(f)
    for k, i in items:
        f.addRow(k, i)
    info = label(hint)
    v.addWidget(info)
    b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    b.button(QDialogButtonBox.Ok).setText("确定")
    b.button(QDialogButtonBox.Cancel).setText("取消")
    if setup:
        setup(w, f, info, b)
    else:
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


class FeatureDelegate(QStyledItemDelegate):
    """Click anywhere on a feature, without double-toggling the indicator."""

    def editorEvent(self, event, model, option, index):
        if (
            event.type()
            in (
                QEvent.MouseButtonPress,
                QEvent.MouseButtonDblClick,
                QEvent.MouseButtonRelease,
            )
            and event.button() == Qt.LeftButton
        ):
            if event.type() == QEvent.MouseButtonRelease and option.rect.contains(
                event.position().toPoint()
            ):
                checked = index.data(Qt.CheckStateRole) == Qt.Checked.value
                return model.setData(
                    index,
                    (Qt.Unchecked if checked else Qt.Checked).value,
                    Qt.CheckStateRole,
                )
            return False
        return super().editorEvent(event, model, option, index)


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
        self.setWindowTitle("RegDesk 1.1.0   /   通用数据集回归建模与预处理工具")
        self.resize(1280, 810)
        self.setMinimumSize(980, 640)
        self.tables = {}
        self.history = {}
        self.origins = {}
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
        self.remove_btn = btn("移除当前表", self.remove)
        s.addWidget(self.remove_btn)
        s.addWidget(btn("使用帮助", self.help))
        panel = QWidget()
        h.addWidget(panel, 1)
        v = box(panel, pad=19)
        self.title = label("新建分析", "title")
        self.status = label("从左侧导入数据，或加载金融示例。")
        self.undo_btn = btn("撤销", self.undo)
        self.export_btn = btn("导出数据", self.export, True)
        self.auto_btn = btn("自动分析", self.auto_dialog, True)
        self.compare_btn = btn("多表对比", self.compare_dialog)
        self.auto_btn.setEnabled(False)
        self.compare_btn.setEnabled(False)
        for button in (self.undo_btn, self.export_btn, self.remove_btn):
            button.setEnabled(False)
        row(
            v,
            self.title,
            None,
            self.auto_btn,
            self.compare_btn,
            self.undo_btn,
            self.export_btn,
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
                "一键体验自动分析，或加载两张表手动操作。导入自己的数据后，可自动选择模型、对比表格和导出中文报告。"
            )
        )
        row(
            home,
            btn("一键分析示例", self.auto_example, True),
            btn("加载金融示例", self.example),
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
            btn("按列筛选", lambda: self.process(filtering=True)),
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
        self.kind.setObjectName("plotKind")
        self.kind.setMinimumWidth(155)
        self.x, self.y = choice(), choice()
        self.save_plot = btn("保存图像", lambda: self.savepic(self.plot))
        self.save_plot.setEnabled(False)
        plot_row = row(
            p,
            self.kind,
            "X",
            self.x,
            "Y",
            self.y,
            btn("绘制", self.draw, True),
            self.save_plot,
        )
        plot_row.setStretch(2, 1)
        plot_row.setStretch(4, 1)
        self.order = choice(["按 X 升序", "按原行顺序"])
        self.order.setMinimumWidth(140)
        self.use_date = btn("按日期查看", self.plot_dates)
        self.plot_hint = label("")
        row(p, self.order, self.use_date, self.plot_hint).setStretch(2, 1)
        self.redraw = QTimer(self)
        self.redraw.setSingleShot(True)
        self.redraw.timeout.connect(self.draw)
        for widget in (self.kind, self.x, self.y, self.order):
            widget.currentIndexChanged.connect(self.plot_changed)
        p.addWidget(self.plot, 1)
        p = page("回归建模")
        area = box(h=True)
        p.addLayout(area, 1)
        left = box()
        area.addLayout(left, 4)
        self.target = choice()
        left.addWidget(label("因变量 Y    /    选择数值目标", "score"))
        left.addWidget(self.target)
        self.feature_hint = label("自变量 X    /    可多选", "score")
        left.addWidget(self.feature_hint)
        self.features = QListWidget()
        self.features.setItemDelegate(FeatureDelegate(self.features))
        self.features.itemChanged.connect(self.feature_count)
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
        self.alpha.setToolTip("仅岭回归和套索回归使用正则强度。")
        self.method.currentIndexChanged.connect(
            lambda i: self.alpha.setEnabled(i in (1, 2))
        )
        for k, i in [
            ("回归方法", self.method),
            ("时间列", self.time),
            ("测试比例 %", self.percent),
            ("交叉验证折数", self.folds),
            ("随机种子", self.seed),
            ("正则强度 α（岭 / 套索）", self.alpha),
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
        result_page = page("验证结果")
        self.results_stack = QStackedWidget()
        result_page.addWidget(self.results_stack)
        empty = QWidget()
        empty_box = box(empty, pad=30)
        empty_box.addStretch()
        empty_box.addWidget(label("当前表还没有验证结果", "title"))
        empty_box.addWidget(
            label("请选择因变量和自变量并运行回归。切换或编辑数据表后需要重新运行。")
        )
        row(
            empty_box,
            btn("前往回归建模", lambda: self.tabs.setCurrentIndex(3), True),
            None,
        )
        empty_box.addStretch()
        self.results_stack.addWidget(empty)
        results = QWidget()
        self.results_stack.addWidget(results)
        p = box(results)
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
        self.summary = QTextBrowser()
        self.rtabs.addTab(self.summary, "分析结论")
        self.extra = []
        for name in ["模型排名", "变量贡献", "字段检查"]:
            g = Grid()
            self.extra.append(g)
            self.rtabs.addTab(g, name)
        self.rtabs.currentChanged.connect(self.result_tab)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.rtabs)
        split.addWidget(self.diag)
        split.setSizes([225, 295])
        p.addWidget(split, 1)
        self.note = label("")
        self.note.setMaximumHeight(54)
        self.flip_btn = btn("切换诊断图", self.flip)
        self.diag_save = btn("保存图像", lambda: self.savepic(self.diag))
        row(
            p,
            self.note,
            self.flip_btn,
            self.diag_save,
        ).setStretch(0, 1)
        p = page("操作记录")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        p.addWidget(self.log)
        p.addWidget(btn("导出记录", self.savelog))
        self.tabs.currentChanged.connect(self.tab)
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
        dlg = QMessageBox(QMessageBox.Warning, "请检查输入", "", QMessageBox.Ok, self)
        dlg.setTextFormat(Qt.PlainText)
        dlg.setText(t)
        dlg.exec()
        dlg.deleteLater()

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
        self.results_stack.setCurrentIndex(0)
        self.undo_btn.setEnabled(bool(self.history.get(self.current)))
        self.auto_btn.setEnabled(bool(self.current))
        self.compare_btn.setEnabled(bool(self.current))
        self.export_btn.setEnabled(bool(self.current))
        self.remove_btn.setEnabled(bool(self.current))
        self.result = None
        self.redraw.stop()
        self.save_plot.setEnabled(False)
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
            self.date_column = next(
                (
                    c
                    for c in d
                    if pd.api.types.is_datetime64_any_dtype(d[c])
                    or c.lower()
                    in ("日期", "时间", "日期时间", "date", "datetime", "timestamp")
                ),
                None,
            )
            self.features.clear()
            self.refresh_features()
            if self.time.currentIndex() > 0:
                self.check(True)
        self.tab(self.tabs.currentIndex())

    def tab(self, i):
        if i == 1 and self.current:
            self.stats.showdata(profile(self.df))
        if i == 2 and self.current:
            self.plot_changed()
        else:
            self.redraw.stop()

    def refresh_features(self, *_):
        if not self.current:
            return
        selected = self.selected()
        self.features.blockSignals(True)
        self.features.clear()
        for c in self.df:
            if c == self.target.currentText() or (
                self.time.currentIndex() > 0 and c == self.time.currentText()
            ):
                continue
            item = QListWidgetItem(c, self.features)
            item.setCheckState(Qt.Checked if c in selected else Qt.Unchecked)
        self.features.blockSignals(False)
        self.feature_count()

    def feature_count(self):
        self.feature_hint.setText(f"自变量 X    /    已勾选 {len(self.selected())} 项")

    def selected(self):
        return [
            self.features.item(i).text()
            for i in range(self.features.count())
            if self.features.item(i).checkState() == Qt.Checked
        ]

    def check(self, on):
        self.features.blockSignals(True)
        for i in range(self.features.count()):
            self.features.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.features.blockSignals(False)
        self.feature_count()
        self.statusBar().showMessage(self.feature_hint.text())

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
            self.origins.pop(k, None)

    def update_table(self, d, why, save=True):
        if save and d.equals(self.df):
            self.record(why + "，数据没有变化")
            return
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
        elif self.centralWidget().isEnabled():
            self.statusBar().showMessage("当前没有可撤销的修改。")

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

    def process(self, filtering=False):
        op, c, cond, arg = (
            choice(OPS),
            choice(self.df.columns),
            choice(["=", "≠", ">", "≥", "<", "≤", "包含"]),
            QLineEdit(),
        )
        c.setCurrentIndex(max(0, self.grid.currentIndex().column()))

        result = None

        def setup(dialog, form, info, buttons):
            def toggle(i):
                needs_value = i in (2, 5, 13, 20)
                form.setRowVisible(c, i not in (0, 20))
                form.setRowVisible(cond, i == 2)
                form.setRowVisible(arg, needs_value)
                arg.clear()
                if needs_value:
                    caption = {2: "筛选值", 13: "填补值"}.get(i, "新列名")
                    form.labelForField(arg).setText(caption)
                    arg.setPlaceholderText("请输入" + caption)
                hints = {
                    0: "按整行内容去重，保留第一条。要设置字段和筛选条件，请将操作切换为“按列筛选”。",
                    1: "只删除所选字段为空的行。",
                    2: "只保留符合条件的行。例如选择市场因子、大于号，填入 0，即可保留市场因子为正的行。",
                    6: "无法转换为数值的单元格会置空。",
                    7: "无法解析的日期会置空。",
                    19: "将删除所选字段，确认后可用撤销恢复。",
                    20: "输入一个尚未使用的列名，在表格右侧添加空列。",
                }
                tip = "选择需要处理的字段，点击确定后应用到当前表。"
                if 10 <= i <= 14:
                    tip = "此操作基于当前表。若要验证模型，建议由训练管道处理缺失和标准化。"
                if i in (16, 17, 18):
                    tip = "按当前行顺序计算。请先按日期排序，确保表内只有一个序列。"
                info.setText(hints.get(i, tip))
                buttons.button(QDialogButtonBox.Ok).setText(
                    "应用筛选" if i == 2 else "确定"
                )
                QTimer.singleShot(0, dialog.adjustSize)

            def apply():
                nonlocal result
                if not arg.isHidden() and not arg.text().strip():
                    info.setText("请先输入" + form.labelForField(arg).text() + "。")
                    arg.setFocus()
                    return
                try:
                    result = change(
                        self.df,
                        op.currentText(),
                        c.currentText(),
                        arg.text(),
                        cond.currentText(),
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    if op.currentIndex() == 2:
                        info.setText(
                            "筛选未应用。请检查字段类型和筛选值，确保至少有一行符合条件。"
                        )
                    else:
                        info.setText("未应用更改。" + str(exc))
                    return
                dialog.accept()

            op.currentIndexChanged.connect(toggle)
            toggle(op.currentIndex())
            buttons.accepted.connect(apply)

        if filtering:
            op.setCurrentText("按列筛选")
        if (
            ask(
                self,
                "数据预处理",
                [("操作", op), ("字段", c), ("筛选条件", cond), ("值或新列名", arg)],
                setup=setup,
            )
            and result is not None
        ):
            self.update_table(
                result,
                " ".join(
                    [op.currentText()]
                    + ([c.currentText()] if not c.isHidden() else [])
                    + ([cond.currentText()] if not cond.isHidden() else [])
                    + ([arg.text()] if not arg.isHidden() else [])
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
            self.origins[self.current] = self.log.toPlainText().splitlines()[-1]

    def auto_example(self):
        from .compare import merge_tables

        self.example()
        a = self.current
        b = list(self.tables)[-1]
        d, note = merge_tables(self.df, self.tables[b], "左连接", "日期", "日期", True)
        self.put("示例分析", d)
        self.origins[self.current] = f"{a} 与 {b} 按日期左连接。" + note
        self.record(self.origins[self.current])
        self.automate("组合收益率", "日期", False)

    def auto_dialog(self):
        from .workflows import AutoDialog

        dialog = AutoDialog(self, self.df)
        if dialog.exec():
            self.automate(*dialog.params())
        elif dialog.next_action == "manual":
            self.tabs.setCurrentIndex(3)
        elif dialog.next_action == "multi":
            QTimer.singleShot(0, self.compare_dialog)
        dialog.deleteLater()

    def automate(self, target, time, dedup):
        from .automatic import analyze

        data = self.df
        source = self.origins.get(self.current, "")
        self.async_run(
            lambda: analyze(data, target, time, dedup, source), self.auto_ready
        )
        self.statusBar().showMessage(
            "正在比较 9 组候选配置、评估留出误差并分析变量贡献，请稍候…"
        )

    def auto_ready(self, output):
        data, r = output
        if not data.equals(self.df):
            name = self.current
            self.put(name + "（分析副本）", data)
            self.origins[self.current] = self.origins.get(name, "")
            self.dirty = True
        self.apply_config(r["config"])
        self.display(r)
        self.record(
            "自动分析完成。可查看模型排名、变量贡献和字段检查，或在回归建模页手动调整。"
        )

    def compare_dialog(self):
        from .compare import compare_models
        from .workflows import AutoDialog, TablesDialog

        if len(self.tables) < 2:
            return self.warn("请先导入另一张表，或加载金融示例。")
        dlg = TablesDialog(self)
        accepted = dlg.exec()
        dlg.deleteLater()
        if not accepted:
            return
        if dlg.action == "pair":
            inputs = {self.current: self.df, dlg.other.currentText(): dlg.b}
            config = AutoDialog(self, self.df, dlg.b)
            if config.exec():
                params = config.params()
                self.async_run(lambda: compare_models(inputs, *params), self.pair_ready)
                self.statusBar().showMessage("正在使用共同字段分别训练两组模型…")
            elif config.next_action == "manual":
                self.tabs.setCurrentIndex(3)
            config.deleteLater()
            return
        self.put("合并结果", dlg.output)
        self.origins[self.current] = dlg.origin
        self.dirty = True
        self.record(dlg.origin)
        if dlg.action == "auto":
            self.auto_dialog()

    def pair_ready(self, out):
        from .workflows import PairReport

        self.record("两表回归对比完成。" + out[1])
        self.pair_window = PairReport(self, out)
        self.pair_window.open()

    def result_tab(self, i):
        for w in (self.diag, self.flip_btn, self.diag_save):
            w.setVisible(i < 3)
        if self.result is not None:
            self.note.setText(
                self.result["notes"]
                if i < 3
                else "导出结果包可获得中文 HTML 报告、模型排名、字段检查和诊断图。切换至验证指标可查看图形。"
            )

    def plot_dates(self):
        if self.date_column:
            self.x.setCurrentText(self.date_column)
            self.order.setCurrentIndex(0)
            self.draw()

    def plot_changed(self):
        if not self.current or self.tabs.currentIndex() != 2:
            return
        k = self.kind.currentIndex()
        self.x.setEnabled(k != 4)
        self.y.setEnabled(k in (0, 1))
        self.order.setVisible(k == 1)
        self.use_date.setVisible(k == 1 and bool(getattr(self, "date_column", None)))
        self.save_plot.setEnabled(False)
        self.plot_hint.setText("正在更新图像…")
        self.redraw.start(120)

    def draw(self):
        self.redraw.stop()
        if not self.current:
            return
        k = self.kind.currentIndex()
        self.save_plot.setEnabled(False)
        try:
            message = self.plot.explore(
                self.df,
                self.kind.currentText(),
                self.x.currentText(),
                self.y.currentText(),
                sort_x=self.order.currentIndex() == 0,
            )
        except (TypeError, ValueError, OverflowError) as e:
            self.plot.figure.clear()
            self.plot.draw_idle()
            self.plot_hint.setText(str(e))
            self.statusBar().showMessage("未绘制，请检查图形和字段类型。")
            return
        hints = [
            "散点图使用两个数值字段，趋势线仅作描述。",
            "",
            "直方图只使用 X，显示数值分布。",
            "箱线图只使用 X，显示中位数与离群点。",
            "热图自动选取前 20 个数值字段，无需指定 X、Y。",
            "频数图只使用 X，显示最常见的 15 类。",
        ]
        self.plot_hint.setText(message or hints[k])
        self.save_plot.setEnabled(True)
        self.statusBar().showMessage(
            "已更新" + self.kind.currentText() + "，更换选项会自动重绘。"
        )

    def run(self):
        if not self.selected():
            return self.warn("请在左侧勾选至少一个自变量，单击变量名称即可勾选。")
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
        auto = "summary" in r
        for i in range(3, 7):
            self.rtabs.setTabVisible(i, auto)
        if auto:
            from .automatic import html_report

            self.summary.setHtml(html_report(r))
            for g, key in zip(self.extra, ["board", "importance", "audit"]):
                g.showdata(r[key])
            self.extra[0].setColumnWidth(0, 180)
            self.extra[2].setColumnWidth(1, 240)
        self.rtabs.setCurrentIndex(3 if auto else 0)
        self.result_tab(self.rtabs.currentIndex())
        self.results_stack.setCurrentIndex(1)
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
            self.record("已保存图像 " + Path(f).name)

    def savelog(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "导出记录", "操作记录.txt", "文本 (*.txt)"
        )
        if f:
            Path(f).write_text(self.log.toPlainText(), encoding="utf-8")
            self.statusBar().showMessage("已保存记录 " + Path(f).name)

    def report(self):
        dest = QFileDialog.getExistingDirectory(self, "选择存放结果包的目录")
        if dest:
            self.bundle(Path(dest))

    def bundle(self, dest):
        path = dest / datetime.now().strftime("RegDesk_%Y%m%d_%H%M%S_%f")
        path.mkdir()
        r = self.result
        if "summary" in r:
            from .automatic import html_report

            for title, key in [
                ("模型排名", "board"),
                ("变量贡献", "importance"),
                ("字段检查", "audit"),
            ]:
                r[key].to_csv(
                    path / (title + ".csv"), index=False, encoding="utf-8-sig"
                )
            (path / "自动分析报告.html").write_text(
                html_report(r, True), encoding="utf-8"
            )
            (path / "分析结论.txt").write_text(
                "\n\n".join(k + "\n" + v for k, v in r["summary"]), encoding="utf-8"
            )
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
        self.apply_config(cfg)
        self.record("配置已读取，请点击“运行回归”更新结果。")

    def apply_config(self, cfg):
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
            "自动分析   导入后点右上角“自动分析”，核对目标和时间列即可开始。可在“回归建模”页继续手动调整。\n\n多表对比   选择左表，点“多表对比”。可分别建模、按键比较差异，或合并后直接分析。\n\n"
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
