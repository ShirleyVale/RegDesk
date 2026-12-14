"""自动回归和多表对比对话框。"""

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QTabWidget,
    QTextBrowser,
)

from .automatic import html_report, prepare, suggest
from .compare import compare_fields, key_changes, merge_tables, preview, recommend_keys
from .data import JOINS
from .ui import Grid, box, btn, choice, label, row


class AutoDialog(QDialog):
    def __init__(self, owner, d, paired=None):
        super().__init__(owner)
        self.setWindowTitle("自动回归分析" if paired is None else "两表分别建模")
        self.resize(820, 550)
        self.data = d
        self.other = paired
        p = box(self, pad=20)
        p.addWidget(label("要解释哪一个数值？", "title"))
        fields, guess, dates = suggest(d)
        if paired is not None:
            other_fields, _, other_dates = suggest(paired)
            fields = [c for c in fields if c in other_fields]
            dates = [c for c in dates if c in other_dates]
        self.goal = choice(["请选择目标"] + fields)
        self.clock = choice(["随机划分"] + dates)
        if guess in fields:
            self.goal.setCurrentText(guess)
        if dates:
            self.clock.setCurrentIndex(1)
        row(p, "目标", self.goal, "时间列", self.clock)
        self.unique = QCheckBox("在分析副本中删除整行重复记录")
        duplicates = int(d.duplicated().sum()) + (
            int(paired.duplicated().sum()) if paired is not None else 0
        )
        self.unique.setChecked(duplicates > 0)
        self.unique.setVisible(duplicates > 0)
        if duplicates:
            self.unique.setText(f"在分析副本中删除整行重复记录（共 {duplicates} 条）")
        p.addWidget(self.unique)
        self.info = label("")
        p.addWidget(self.info)
        self.grid = Grid()
        p.addWidget(self.grid, 1)
        p.addWidget(
            label(
                "本地比较 5 类模型、9 组配置，按训练集五折平均 RMSE 选择。留出 20% 检验选中模型。请确认目标、时间顺序和可用字段。"
            )
        )
        self.start = btn(
            "开始自动分析" if paired is None else "开始两表回归对比", self.accept, True
        )
        self.next_action = ""
        self.multi = btn("先对比和合并", lambda: self.route("multi"))
        self.multi.setVisible(paired is None and len(owner.tables) > 1)
        row(
            p,
            self.multi,
            btn("改用手动建模", lambda: self.route("manual")),
            None,
            btn("取消", self.reject),
            self.start,
        )
        for w in (self.goal, self.clock):
            w.currentIndexChanged.connect(self.update_plan)
        self.unique.toggled.connect(self.update_plan)
        self.update_plan()

    def route(self, action):
        self.next_action = action
        self.reject()

    def params(self):
        return (
            self.goal.currentText(),
            self.clock.currentText() if self.clock.currentIndex() > 0 else "",
            self.unique.isChecked(),
        )

    def update_plan(self):
        self.start.setEnabled(False)
        self.grid.hide()
        if not self.goal.currentIndex():
            if self.goal.count() == 1:
                msg = "没有找到满足要求的连续数值目标（至少 20 个有效值、超过两个不同值）。请检查数据类型和样本量。"
            else:
                msg = (
                    "有多个可能的分析目标，请选择你关心的数值。例如价格、收益率或销量。"
                )
            self.info.setText(msg)
            return
        try:
            z, keep, audit = prepare(self.data, *self.params())
            if self.other is not None:
                _, other, _ = prepare(self.other, *self.params())
                keep = [c for c in keep if c in other]
                if not keep:
                    raise ValueError("没有可用的共同特征。请尝试合并两表后再分析。")
                audit.loc[
                    (audit["处理"] == "使用") & ~audit["字段"].isin(keep), "处理"
                ] = "不在共同字段内"
            self.grid.showdata(audit)
            self.grid.setColumnWidth(1, 215)
            self.grid.show()
            prefix = (
                f"分析副本 {len(z)} 行"
                if self.other is None
                else "两表采用相同字段，分别训练与验证"
            )
            self.info.setText(
                prefix
                + f"，自动选用 {len(keep)} 个解释变量。下表列出"
                + ("左表" if self.other is not None else "")
                + "筛选依据。"
            )
            self.start.setEnabled(True)
        except (ValueError, TypeError) as exc:
            self.info.setText(str(exc))


class TablesDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle("多表对比与合并")
        self.resize(950, 625)
        self.owner = owner
        self.action = ""
        self.output = None
        self.left_name = owner.current
        self.a = owner.df
        p = box(self, pad=18)
        self.other = choice([n for n in owner.tables if n != owner.current])
        self.other.setMinimumWidth(220)
        self.title = label("", "score")
        row(p, label("左表   " + owner.current, "score"), None, "对比右表", self.other)
        p.addWidget(self.title)
        self.tabs = QTabWidget()
        self.fields, self.diff = Grid(), Grid()
        self.tabs.addTab(self.fields, "字段与分布")
        self.tabs.addTab(self.diff, "逐键差异")
        p.addWidget(self.tabs, 1)
        self.explanation = label("")
        p.addWidget(self.explanation)
        self.mode = choice(JOINS)
        self.mode.setMinimumWidth(185)
        self.lk, self.rk = choice(), choice()
        self.unique = QCheckBox("两表分别去重")
        self.unique.setToolTip("仅移除整行完全相同的记录。原表不变。")
        row(p, self.mode, "左键", self.lk, "右键", self.rk, self.unique)
        self.status = label("")
        p.addWidget(self.status)
        self.merge = btn("仅合并", lambda: self.finish("merge"))
        self.run = btn("合并后分析", lambda: self.finish("auto"), True)
        self.pair = btn("两表分别建模", lambda: self.finish("pair"))
        row(
            p,
            btn("导出当前对比", self.save),
            self.pair,
            None,
            btn("取消", self.reject),
            self.merge,
            self.run,
        )
        self.other.currentIndexChanged.connect(self.change_right)
        self.tabs.currentChanged.connect(self.hint)
        for w in [self.mode, self.lk, self.rk]:
            w.currentIndexChanged.connect(self.update_preview)
        self.unique.toggled.connect(self.update_preview)
        self.change_right()

    def change_right(self):
        self.b = self.owner.tables[self.other.currentText()]
        a, b = self.a, self.b
        self.field_data = compare_fields(a, b)
        self.fields.showdata(self.field_data)
        common = len(a.columns.intersection(b.columns))
        self.title.setText(
            f"左表 {len(a)} 行 × {len(a.columns)} 列，右表 {len(b)} 行 × {len(b.columns)} 列。共有 {common} 列，左侧独有 {len(a.columns) - common} 列，右侧独有 {len(b.columns) - common} 列。"
        )
        left, right = recommend_keys(a, b)
        for w, cols, k in [(self.lk, a.columns, left), (self.rk, b.columns, right)]:
            w.blockSignals(True)
            w.clear()
            w.addItems(["请选择"] + list(cols))
            if k:
                w.setCurrentText(k)
            w.blockSignals(False)
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(0 if set(a.columns) == set(b.columns) else 1)
        self.mode.blockSignals(False)
        self.unique.blockSignals(True)
        self.unique.setChecked(
            bool(
                left
                and self.mode.currentIndex()
                and (a.duplicated().any() or b.duplicated().any())
            )
        )
        self.unique.blockSignals(False)
        self.update_preview()

    def args(self):
        return (
            self.a,
            self.b,
            self.mode.currentText(),
            self.lk.currentText() if self.lk.currentIndex() else "",
            self.rk.currentText() if self.rk.currentIndex() else "",
            self.unique.isChecked(),
        )

    def hint(self):
        if self.tabs.currentIndex():
            self.explanation.setText(self.diff_note)
        else:
            self.explanation.setText(
                "上表比较两张输入表的全量数据。均值差按右表减左表计算。请先核对单位。分期数据可以纵向追加，互补字段可按键连接。"
            )

    def update_preview(self):
        a, b, mode, k, t, drop = self.args()
        self.changes = None
        self.diff_note = "请指定两侧各自唯一且无缺失的键，例如日期或编号。"
        self.diff.showdata(self.field_data.iloc[:0, :0])
        if k and t:
            x, y = (a.drop_duplicates(), b.drop_duplicates()) if drop else (a, b)
            if (
                x[k].is_unique
                and y[t].is_unique
                and not x[k].isna().any()
                and not y[t].isna().any()
            ):
                self.changes = key_changes(x, y, k, t)
                self.diff.showdata(self.changes)
                self.diff_note = f"共 {len(self.changes)} 条差异。未匹配的键各计一次，共有键下每个不同的同名字段各计一次。"
        self.hint()
        try:
            *_, msg = preview(*self.args())
            enabled = True
        except (ValueError, TypeError) as e:
            enabled = False
            msg = str(e)
        self.status.setText(msg)
        self.merge.setEnabled(enabled)
        self.run.setEnabled(enabled)

    def save(self):
        d = self.changes if self.tabs.currentIndex() else self.field_data
        if d is None:
            return self.owner.warn(self.diff_note)
        self.owner.saveframe(d, "数据集对比")

    def finish(self, action):
        if action != "pair":
            try:
                self.output, note = merge_tables(*self.args())
            except (ValueError, TypeError) as e:
                self.status.setText(str(e))
                return
            _, _, mode, k, t, _ = self.args()
            self.origin = (
                f"左表 {self.left_name} 与右表 {self.other.currentText()}，{mode}"
                + (f"（{k} 对 {t}）" if self.mode.currentIndex() else "")
                + "。"
                + note
            )
        self.action = action
        self.accept()


class PairReport(QDialog):
    def __init__(self, owner, out):
        super().__init__(owner)
        self.setWindowTitle("两表回归对比")
        self.resize(1080, 650)
        self.out = out
        table, note, reports = out
        p = box(self, pad=16)
        p.addWidget(label("同一目标下的两表回归结果", "score"))
        grid = Grid()
        grid.showdata(table)
        for j, width in enumerate([110, 170, 90, 90, 115, 116, 102, 95, 114]):
            grid.setColumnWidth(j, width)
        grid.setFixedHeight(138)
        p.addWidget(grid)
        p.addWidget(label(note))
        tabs = QTabWidget()
        for name, r in reports.items():
            doc = QTextBrowser()
            doc.setHtml(html_report(r))
            tabs.addTab(doc, name)
        p.addWidget(tabs)
        row(p, None, btn("导出对比报告", self.save, True), btn("关闭", self.accept))

    def save(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "保存两表对比", "回归对比.html", "HTML (*.html)"
        )
        if not f:
            return
        from html import escape

        table, note, reports = self.out
        s = (
            "<meta charset=utf-8><style>body{font:16px/1.65 'Microsoft YaHei',sans-serif;max-width:1024px;margin:40px auto;color:#16354b}h2,h3{color:#00796e}table{border-collapse:collapse}th,td{padding:8px;border:1px solid #d1dee4}</style><h1>两表回归对比</h1>"
            + table.round(5).to_html(index=False)
            + "<p>"
            + escape(note)
            + "</p>"
        )
        for name, r in reports.items():
            s += (
                "<h2>"
                + escape(name)
                + "</h2>"
                + html_report(r).split("<body>")[1].split("</body>")[0]
            )
            for key in ["board", "importance", "audit"]:
                s += r[key].round(6).to_html(index=False, na_rep="—")
        Path(f).write_text(s, encoding="utf-8")
        self.setWindowTitle("已保存至 " + f)
