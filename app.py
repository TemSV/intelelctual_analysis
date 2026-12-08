"""Run the three SOC assignments in a single Taipy application."""

import argparse
import sys
from pathlib import Path

import taipy.gui.builder as tgb
from taipy.gui import Gui

from task_1 import app as task1
from task_2 import app as task2
from task_3 import app as task3

ROOT = Path(__file__).resolve().parent
NAVIGATION = [
    ("/task-1", "1. Карточки SOC"),
    ("/task-2", "2. Качество прогнозов"),
    ("/task-3", "3. Объяснение модели"),
]


with tgb.Page() as navigation:
    with tgb.part(class_name="assignment-navigation"):
        tgb.navbar(lov=NAVIGATION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Дашборд SOC · три задания")
    parser.add_argument("--port", type=int, default=5011)
    parser.add_argument("--task1-data", type=Path, default=task1.DEFAULT_DATA)
    parser.add_argument("--task2-data", type=Path)
    parser.add_argument("--task3-data", type=Path, default=task3.DEFAULT_DATA)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    gui = Gui(page=navigation, css_file="dashboard.css")
    gui.on_exception = task1.on_exception
    gui.add_page(
        "task-1",
        task1.initialize(args.task1_data),
        style=(ROOT / "task_1/app.css").read_text(encoding="utf-8"),
    )
    gui.add_page(
        "task-2",
        task2.initialize(args.task2_data),
        style=(ROOT / "task_2/styles.css").read_text(encoding="utf-8"),
    )
    gui.add_page(
        "task-3",
        task3.initialize(args.task3_data),
        style=(ROOT / "task_3/styles.css").read_text(encoding="utf-8"),
    )
    gui.run(
        host="127.0.0.1",
        port=args.port,
        title="Дашборд аналитика SOC",
        dark_mode=False,
        use_reloader=False,
        run_browser=False,
        watermark="",
        margin="0px",
        stylekit=False,
    )
