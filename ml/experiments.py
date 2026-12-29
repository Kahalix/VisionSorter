"""Record sequential runs in the shared experiment log."""

import csv
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from time import perf_counter

LOG = Path(__file__).resolve().parents[1] / "experiments.csv"


@contextmanager
def experiment(**settings):
    with LOG.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    number = max((int(row["id"].removeprefix("EXP-")) for row in rows), default=0) + 1
    run = dict(settings, id=f"EXP-{number:03}", date=date.today(), status="RUNNING")
    rows.append(run)

    def save():
        temp = LOG.with_suffix(".tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(LOG)

    save()
    start = perf_counter()
    try:
        yield run
    except BaseException as error:
        run["status"] = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        run["notes"] = " / ".join(filter(None, (run.get("notes"), type(error).__name__)))
        raise
    else:
        run["status"] = "COMPLETED"
    finally:
        run["duration_s"] = round(perf_counter() - start, 3)
        save()
