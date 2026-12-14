import os
import sys

if "--self-test" in sys.argv:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"


def main():
    from regdesk.ui import Desk, create_app

    app = create_app()
    window = Desk()
    window.show()
    if "--self-test" in sys.argv:
        from pathlib import Path

        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialogButtonBox, QComboBox, QLineEdit

        folder = Path(sys.argv[sys.argv.index("--self-test") + 1])
        folder.mkdir(exist_ok=True, parents=True)

        def snap(n):
            for _ in range(4):
                app.processEvents()
            if not window.grab().save(str(folder / (n + ".png"))):
                raise OSError(n)

        window.example()
        snap("data")
        for action in (window.process, window.join):
            QTimer.singleShot(
                50,
                lambda: (
                    app.activeModalWidget()
                    .findChild(QDialogButtonBox)
                    .button(QDialogButtonBox.Ok)
                    .click()
                ),
            )
            action()

        def filter_rows():
            dlg = app.activeModalWidget()
            _, field, condition = dlg.findChildren(QComboBox)
            field.setCurrentText("市场因子")
            condition.setCurrentText(">")
            dlg.findChild(QLineEdit).setText("0")
            dlg.grab().save(str(folder / "filter.png"))
            dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()

        expected = int((window.df["市场因子"] > 0).sum())
        QTimer.singleShot(100, filter_rows)
        window.process(filtering=True)
        assert 0 < len(window.df) == expected < 240
        window.undo()
        assert len(window.df) == 240
        window.tabs.setCurrentIndex(4)
        assert window.results_stack.currentIndex() == 0
        snap("before")
        window.tabs.setCurrentIndex(2)
        window.draw()
        snap("plot")
        window.kind.setCurrentText("折线图")
        window.x.setCurrentText("规模因子")
        window.y.setCurrentText("市场因子")
        window.draw()
        xs = window.plot.figure.axes[0].lines[0].get_xdata()
        assert len(xs) == 236 and (xs[1:] >= xs[:-1]).all()
        snap("line")
        window.use_date.click()
        assert window.x.currentText() == "日期"
        snap("date")
        window.tabs.setCurrentIndex(3)
        snap("model")
        window.run()
        assert window.job.wait(60000)
        snap("result")
        assert (
            window.tabs.currentIndex() == 4 and window.results_stack.currentIndex() == 1
        )
        r = window.result
        window.bundle(folder)
        assert abs(r["metrics"].iloc[0]["R²"] - 0.719153) < 0.00001
        # Exercise the packaged comparison and automatic workflows through Qt.
        window.list.setCurrentRow(0)

        def confirm_auto():
            dlg = app.activeModalWidget()
            dlg.grab().save(str(folder / "auto-plan.png"))
            dlg.start.click()

        def confirm_merge():
            dlg = app.activeModalWidget()
            dlg.grab().save(str(folder / "comparison.png"))
            QTimer.singleShot(120, confirm_auto)
            dlg.run.click()

        QTimer.singleShot(100, confirm_merge)
        window.compare_dialog()
        assert window.job.wait(120000)
        snap("automatic")
        assert window.rtabs.currentIndex() == 3
        assert len(window.result["board"]) == 9
        assert window.result["config"]["method"] == "套索回归 Lasso"
        output = window.bundle(folder)
        assert (output / "自动分析报告.html").is_file()
        window.rtabs.setCurrentIndex(4)
        snap("ranking")
        # Two independent time windows share a schema but have different samples.
        merged = window.df
        window.put("前半段", merged.iloc[:120].reset_index(drop=True))
        window.put("后半段", merged.iloc[120:].reset_index(drop=True))

        def compare_windows():
            dlg = app.activeModalWidget()
            dlg.other.setCurrentText("前半段")
            QTimer.singleShot(120, confirm_auto)
            dlg.pair.click()

        QTimer.singleShot(100, compare_windows)
        window.compare_dialog()
        assert window.job.wait(120000)
        for _ in range(5):
            app.processEvents()
        assert window.pair_window.isEnabled() and window.pair_window.isVisible()
        window.pair_window.grab().save(str(folder / "paired.png"))
        assert len(window.pair_window.out[0]) == 2
        window.pair_window.accept()
        (folder / "OK.txt").write_text("RegDesk self-test passed")
        return 0
    return app.exec()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback

        if "--self-test" in sys.argv:
            from pathlib import Path

            Path(sys.argv[-1], "error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        raise
