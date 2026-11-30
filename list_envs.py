"""Print all registered mjlab Extreme Parkour tasks."""

from prettytable import PrettyTable

import parkour_tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks


def main() -> None:
    table = PrettyTable(["No.", "Task ID"])
    table.title = "Registered mjlab Parkour Tasks"
    table.align["Task ID"] = "l"
    for idx, task_id in enumerate(list_tasks(), start=1):
        if "Parkour" in task_id:
            table.add_row([idx, task_id])
    print(table)


if __name__ == "__main__":
    main()
