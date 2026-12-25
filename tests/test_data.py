from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from absenteeism import (
    APPOINTMENT,
    DIAGNOSIS,
    PERSONAL,
    UNJUSTIFIED,
    absences,
    employees,
    read_records,
    refile,
)
from absenteeism.data import COLUMNS, ensure_files, sha256

HEADER = (
    "ID;Reason for absence;Month of absence;Day of the week;Seasons;Transportation expense;"
    "Distance from Residence to Work;Service time;Age;Work load Average/day ;Hit target;"
    "Disciplinary failure;Education;Son;Social drinker;Social smoker;Pet;Weight;Height;"
    "Body mass index;Absenteeism time in hours\n"
)
# Two invented employees: 1 is 30 years old, 2 is 50.
FIRST = "1;{reason};{month};2;1;100;10;5;30;240.5;95;0;1;0;0;0;0;70;170;24;{hours}\n"
SECOND = "2;{reason};{month};3;1;200;20;9;50;240.5;95;0;1;2;1;0;1;80;180;25;{hours}\n"


def records(*rows: str) -> pd.DataFrame:
    return read_records(io.StringIO(HEADER + "".join(rows)))


def test_columns_are_renamed_and_every_change_of_the_month_starts_a_new_period() -> None:
    frame = records(
        FIRST.format(reason=13, month=11, hours=8),
        FIRST.format(reason=23, month=12, hours=2),
        SECOND.format(reason=23, month=12, hours=2),
        FIRST.format(reason=23, month=11, hours=2),  # November again, a year later
    )

    assert list(frame.columns) == [*COLUMNS, "period"]
    assert frame["workload"].tolist() == [240.5] * 4
    assert frame["period"].tolist() == [1, 2, 2, 3]


def test_an_unknown_reason_or_a_missing_column_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown reason codes"):
        records(FIRST.format(reason=99, month=1, hours=1))
    with pytest.raises(ValueError, match="expected 21 columns"):
        read_records(io.StringIO("ID;Age\n1;30\n"))


def test_a_record_with_the_attributes_of_a_colleague_is_moved_to_the_colleague() -> None:
    misfiled = SECOND.format(reason=0, month=1, hours=0).replace("2;", "1;", 1)
    raw = records(
        FIRST.format(reason=23, month=1, hours=2),
        FIRST.format(reason=23, month=1, hours=2),
        SECOND.format(reason=23, month=1, hours=2),
        SECOND.format(reason=23, month=1, hours=2),
        misfiled,
    )
    with pytest.raises(ValueError, match="vary within an employee"):
        employees(raw)

    fixed, count = refile(raw)

    assert count == 1
    assert fixed["employee"].tolist() == [1, 1, 2, 2, 2]
    assert raw["employee"].tolist() == [1, 1, 2, 2, 1]  # the input is left as it was
    people = employees(fixed)
    assert people.index.tolist() == [1, 2]
    assert list(people.columns) == PERSONAL
    assert people["age"].tolist() == [30, 50]


def test_a_record_that_matches_nobody_is_refused() -> None:
    stranger = FIRST.format(reason=23, month=1, hours=2).replace(";30;", ";31;")
    usual = [FIRST.format(reason=23, month=1, hours=2)] * 2

    with pytest.raises(ValueError, match="matches no employee"):
        refile(records(*usual, stranger))


def test_absences_have_hours_a_kind_and_a_length_on_a_log_scale() -> None:
    frame = absences(
        records(
            FIRST.format(reason=0, month=1, hours=0),
            FIRST.format(reason=13, month=1, hours=8),
            FIRST.format(reason=28, month=1, hours=2),
            SECOND.format(reason=26, month=1, hours=4),
        )
    )

    assert frame["kind"].tolist() == [DIAGNOSIS, APPOINTMENT, UNJUSTIFIED]
    assert frame["log_hours"].tolist() == [3.0, 1.0, 2.0]
    assert frame.index.tolist() == [0, 1, 2]


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return buffer.getvalue()


class FakeServer:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.content = archive(files)
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.content


def test_files_are_downloaded_once_checked_and_then_taken_from_the_cache(tmp_path: Path) -> None:
    server = FakeServer({"a.csv": b"content", "readme": b"not asked for"})
    checksums = {"a.csv": sha256(b"content")}

    paths = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)
    again = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)

    assert server.calls == 1
    assert paths == again
    assert paths["a.csv"].read_bytes() == b"content"
    assert not (tmp_path / "readme").exists()


def test_a_corrupted_cache_file_is_downloaded_again(tmp_path: Path) -> None:
    server = FakeServer({"a.csv": b"content"})
    (tmp_path / "a.csv").write_bytes(b"tampered")

    ensure_files(tmp_path, "https://example.org/x.zip", {"a.csv": sha256(b"content")}, server)

    assert server.calls == 1
    assert (tmp_path / "a.csv").read_bytes() == b"content"


def test_a_download_with_the_wrong_checksum_is_refused_and_not_written(tmp_path: Path) -> None:
    server = FakeServer({"a.csv": b"changed upstream"})

    with pytest.raises(ValueError, match="SHA-256"):
        ensure_files(tmp_path, "https://example.org/x.zip", {"a.csv": sha256(b"content")}, server)

    assert not (tmp_path / "a.csv").exists()
