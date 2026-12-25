"""Download, check, read and tidy the UCI "Absenteeism at work" records.

The data are not part of the repository. They are downloaded once from the UCI Machine
Learning Repository, checked against a SHA-256 checksum, and cached in ``data/``. A file
whose checksum does not match is never written, so a changed or corrupted download stops
the notebook instead of silently changing its numbers.

One row of the raw file is one record, not one person: 740 records belong to 36 employees.
:func:`employees` and :func:`absences` give the two tables that can be analysed.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/445/absenteeism+at+work.zip"
FILE = "Absenteeism_at_work.csv"

# SHA-256 of the file inside the archive. The archive itself is not checked: it can be
# repacked without its content changing.
CHECKSUMS = {FILE: "41930631aa5b14f91fde29ae595cefad2beac464ddf837bf8150487e40038320"}

COLUMNS = [
    "employee",
    "reason",
    "month",
    "weekday",
    "season",
    "transport_expense",
    "distance",
    "service_time",
    "age",
    "workload",
    "hit_target",
    "disciplinary",
    "education",
    "children",
    "social_drinker",
    "social_smoker",
    "pets",
    "weight",
    "height",
    "bmi",
    "hours",
]

# The columns that describe the person rather than the record.
PERSONAL = [
    "transport_expense",
    "distance",
    "service_time",
    "age",
    "education",
    "children",
    "pets",
    "weight",
    "height",
    "bmi",
    "social_drinker",
    "social_smoker",
]

# Codes 1-21 are chapters of the International Classification of Diseases (ICD), 22-28 are
# the categories the source adds "without CID". Code 0 stands for no absence.
REASONS = {
    1: "Infectious and parasitic diseases",
    2: "Neoplasms",
    3: "Diseases of the blood and immune system",
    4: "Endocrine, nutritional and metabolic diseases",
    5: "Mental and behavioural disorders",
    6: "Diseases of the nervous system",
    7: "Diseases of the eye",
    8: "Diseases of the ear",
    9: "Diseases of the circulatory system",
    10: "Diseases of the respiratory system",
    11: "Diseases of the digestive system",
    12: "Diseases of the skin",
    13: "Diseases of the musculoskeletal system",
    14: "Diseases of the genitourinary system",
    15: "Pregnancy and childbirth",
    16: "Conditions of the perinatal period",
    17: "Congenital conditions",
    18: "Symptoms and abnormal findings",
    19: "Injury and poisoning",
    20: "External causes",
    21: "Contact with health services",
    22: "Patient follow-up",
    23: "Medical consultation",
    24: "Blood donation",
    25: "Laboratory examination",
    26: "Unjustified absence",
    27: "Physiotherapy",
    28: "Dental consultation",
}

DIAGNOSIS, APPOINTMENT, UNJUSTIFIED = "Diagnosis", "Appointment", "Unjustified"


def sha256(content: bytes) -> str:
    """Hex SHA-256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        content: bytes = response.read()
    return content


def ensure_files(
    directory: Path,
    url: str,
    checksums: Mapping[str, str],
    download: Callable[[str], bytes] = _download,
) -> dict[str, Path]:
    """Make sure every file in ``checksums`` is in ``directory`` with the right content.

    Files already there with the right checksum are used as they are. Otherwise the zip
    archive at ``url`` is downloaded and the files are extracted from it. A file whose
    checksum does not match raises ``ValueError`` and is not written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / name for name in checksums}
    stale = [
        name
        for name, path in paths.items()
        if not path.is_file() or sha256(path.read_bytes()) != checksums[name]
    ]
    if not stale:
        return paths

    with zipfile.ZipFile(io.BytesIO(download(url))) as archive:
        for name in stale:
            content = archive.read(name)
            actual = sha256(content)
            if actual != checksums[name]:
                raise ValueError(
                    f"{name} from {url} has SHA-256 {actual}, expected {checksums[name]}"
                )
            paths[name].write_bytes(content)
    return paths


def read_records(source: Path | io.StringIO) -> pd.DataFrame:
    """Read the raw file, name its columns and number its months.

    The file gives the calendar month but no year. It is in chronological order, so every
    change of the month starts a new ``period``: 1 is July 2007, 37 is July 2010.
    """
    frame = pd.read_csv(source, sep=";")
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"expected {len(COLUMNS)} columns, found {frame.shape[1]}")
    frame.columns = pd.Index(COLUMNS)
    unknown = set(frame["reason"].unique()) - {0, *REASONS}
    if unknown:
        raise ValueError(f"unknown reason codes: {sorted(unknown)}")
    frame["period"] = frame["month"].ne(frame["month"].shift()).cumsum()
    return frame


def refile(records: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Move records filed under the wrong employee to the right one, and count them.

    Personal attributes never change within an employee, so a record that differs from the
    employee's usual attributes is misfiled. It is moved to the one employee it matches in
    every attribute; if there is no such employee, ``ValueError`` is raised.
    """
    profile = records[PERSONAL].apply(tuple, axis=1)
    usual = profile.groupby(records["employee"]).agg(lambda values: values.mode().iloc[0])
    owner = {attributes: employee for employee, attributes in usual.items()}
    if len(owner) != len(usual):
        raise ValueError("two employees share the same attributes")
    misfiled = profile != records["employee"].map(usual)
    if not profile[misfiled].isin(list(owner)).all():
        raise ValueError("a record matches no employee")
    fixed = records.copy()
    fixed.loc[misfiled, "employee"] = profile[misfiled].map(owner).astype(int)
    return fixed, int(misfiled.sum())


def load_records(directory: Path = Path("data")) -> pd.DataFrame:
    """The 740 records of the source, downloaded if needed, before any correction."""
    return read_records(ensure_files(directory, URL, CHECKSUMS)[FILE])


def employees(records: pd.DataFrame) -> pd.DataFrame:
    """One row per employee: the personal attributes, which do not vary between records."""
    distinct = records[["employee", *PERSONAL]].drop_duplicates()
    if distinct["employee"].duplicated().any():
        raise ValueError("personal attributes vary within an employee; call refile() first")
    return distinct.set_index("employee").sort_index()


def absences(records: pd.DataFrame) -> pd.DataFrame:
    """One row per absence of at least an hour, with the kind of its reason.

    Records with zero hours (disciplinary entries and placeholders for employees without any
    absence) are left out. ``kind`` groups the reason codes the way the source does:
    diagnoses coded by the ICD (1-21), appointments (22-25, 27, 28) and unjustified absences
    (26). ``log_hours`` is the length on a log scale, where 1 to 2 hours is as far as 8 to 16.
    """
    frame = records.loc[records["hours"] > 0].reset_index(drop=True)
    if (frame["reason"] == 0).any():
        raise ValueError("an absence without a reason")
    frame["kind"] = np.select(
        [frame["reason"] == 26, frame["reason"] >= 22], [UNJUSTIFIED, APPOINTMENT], DIAGNOSIS
    )
    frame["log_hours"] = np.log2(frame["hours"])
    return frame
