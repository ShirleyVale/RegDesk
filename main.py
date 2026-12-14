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
            QTimer.singleShot(50, lambda: app.activeModalWidget().accept())
            action()
        window.tabs.setCurrentIndex(2)
        window.draw()
        snap("plot")
        window.tabs.setCurrentIndex(3)
        snap("model")
        window.run()
        assert window.job.wait(60000)
        snap("result")
        r = window.result
        window.bundle(folder)
        assert abs(r["metrics"].iloc[0]["R²"] - 0.719153) < 0.00001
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
