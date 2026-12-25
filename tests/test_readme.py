"""The README quotes numbers from results/summary.json, which the notebook writes.

Each expected snippet below is built from the results file, so a rerun of the notebook that
changes a number makes this test fail until the README says the same.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results" / "summary.json").read_text("utf-8"))

ALGORITHMS = ["k-medoids", "k-means", "Ward"]
MUSCULOSKELETAL, INJURY = "Diseases of the musculoskeletal system", "Injury and poisoning"


def p_values(rows: str, reference: str) -> list[float]:
    tests = RESULTS[rows]["tests"][reference]
    return [tests[name]["p_value"] for name in ALGORITHMS]


def cluster_row(name: str, key: str) -> str:
    c = RESULTS["absences"]["clusters"][key]
    return (
        f"| {name} | {c['absences']} | {c['appointments']} | {c['diagnoses']} | "
        f"{c['unjustified']} | {c['median_hours']:.0f} hours | {c['day_or_more']:.0%} |"
    )


def snippets() -> list[str]:
    data, records, staff = RESULTS["data"], RESULTS["records"], RESULTS["employees"]
    events, who = RESULTS["absences"], RESULTS["concentration"]
    reasons, attributes = RESULTS["reasons"], RESULTS["attributes"]

    shuffled = p_values("employees", "Shuffled columns")
    cloud = p_values("employees", "Correlated, one group")
    event_shuffled = p_values("absences", "Shuffled columns")
    event_within = p_values("absences", "Shuffled within each employee")
    power, lineup = staff["power"], staff["lineup"]
    silhouettes = lineup["silhouettes"].values()
    personal = records["personal"]
    both, lengths, longer = (
        events["in_both_clusters"],
        events["length_shares"],
        who["long_absences"],
    )
    appointment, diagnosis = (events["day_or_more"][k] for k in ("Appointment", "Diagnosis"))
    half, share, chance = (
        who[k] for k in ("employees_for_half", "their_share", "their_share_by_chance")
    )
    lasting = who["persistence"]["absences"]
    first, second, two = (
        reasons["shares"][MUSCULOSKELETAL],
        reasons["shares"][INJURY],
        reasons["top_two"],
    )
    transport, children = (
        attributes["clear_by_employee"][k] for k in ("transport_expense", "children")
    )
    n, absences = data["employees"], data["absences"]

    return [
        # Data
        f"The data hold {data['records']} records, but only {n} employees",
        f"Of the {data['records']} records, {absences} are absences of at least an hour",
        f"{data['disciplinary_entries']} disciplinary entries and "
        f"{data['other_records_without_hours']} others",
        f'"{data["records"]} records"',
        f'"{n} employees<br/>',
        f'"{absences} absences<br/>',
        # In short
        f"it jumps to {events['surplus']['2'] * 100:.1f} percentage points with two clusters",
        f"(p-values from {min(shuffled + cloud):.2f} to {max(shuffled + cloud):.2f})",
        f"would have been found in {power['1.0']:.0%} of the trials",
        f"appointments of about {events['clusters']['short']['median_hours']:.0f} hours",
        f"{both['with_five_or_more']} of the {both['all_with_five_or_more']} employees with at "
        "least five absences have both",
        f"**{half['value']} of the {n} employees account for half of the hours** "
        f"(95% interval: {half['low']} to {half['high']})",
        f"the {longer['share_of_absences']:.0%} that last more than two working days make up "
        f"{longer['share_of_hours']:.0%} of the hours",
        f"gives intervals {attributes['times_wider']:.1f} times as wide for the links",
        # Finding 1
        f"climbs from {personal['2']['silhouette']:.2f} with two clusters to "
        f"{personal['36']['silhouette']:.2f} with 36",
        f"{records['between_employees']:.0%} of the variance still lies between employees",
        f"up to an adjusted Rand index of {records['all_columns_best_agreement']:.2f}",
        f"the agreement reaches {records['all_columns_best_agreement']:.2f}",
        # Finding 2
        f"(The real one is {lineup['real']}.)",
        f"silhouette scores between {min(silhouettes):.2f} and {max(silhouettes):.2f}",
        "| Employees, shuffled columns | " + " | ".join(f"{p:.2f}" for p in shuffled) + " |",
        "| Employees, one correlated cloud | " + " | ".join(f"{p:.2f}" for p in cloud) + " |",
        "| Absences, shuffled columns | "
        + " | ".join(f"**{p:.3f}**" for p in event_shuffled)
        + " |",
        "| Absences, shuffled within each employee | "
        + " | ".join(f"**{p:.3f}**" for p in event_within)
        + " |",
        f"it raises the alarm in {power['1.0']:.0%} of the trials",
        # Finding 3
        cluster_row("Short", "short"),
        cluster_row("Long", "long"),
        f"{lengths['up_to_4']:.1%} of the absences last up to 4 hours, "
        f"{lengths['8_or_more']:.1%} a working day of 8 hours or more, and "
        f"{lengths['5_to_7']:.1%} something in between",
        f"only {lengths['5_to_7'] * absences:.0f} of {absences} absences last between 5 and 7",
        f"{appointment['value']:.0%} take a day or more (95% interval: {appointment['low']:.0%} "
        f"to {appointment['high']:.0%})",
        f"with a diagnosis {diagnosis['value']:.0%} ({diagnosis['low']:.0%} to "
        f"{diagnosis['high']:.0%})",
        f"with an agreement of {events['stability']['2']:.2f}, three with "
        f"{events['stability']['3']:.2f}",
        # Finding 4
        f"hold {share['value']:.0%} of the {data['hours']:,} hours",
        f"the top seven would hold about {chance['value']:.0%}",
        f"{half['value']} employees account for {share['value']:.0%}, far above the grey band of "
        f"{chance['low']:.0%} to {chance['high']:.0%}",
        f"(rank correlation {lasting['value']:.2f}, 95% interval {lasting['low']:.2f} to "
        f"{lasting['high']:.2f})",
        f"the {longer['count']} that exceed two working days are "
        f"{longer['share_of_absences']:.1%} of all absences and {longer['share_of_hours']:.1%} of "
        f"the hours, spread over {longer['employees']} employees",
        # Finding 5
        f"({first['value']:.1%} of the hours) and injuries ({second['value']:.1%}) come first, "
        f"together {two['value']:.1%} with a 95% interval from {two['low']:.1%} to "
        f"{two['high']:.1%}",
        f"lead in {reasons['first_leads']:.0%} of the resamples",
        f"musculoskeletal system {first['value']:.0%}, injury and poisoning "
        f"{second['value']:.0%}, medical consultation "
        f"{reasons['shares']['Medical consultation']['value']:.0%}",
        # Finding 6
        f"transport expense ({transport['value']:.2f}, from {transport['low']:.2f} to "
        f"{transport['high']:.2f}) and children ({children['value']:.2f}, from "
        f"{children['low']:.2f} to {children['high']:.2f})",
        f"the strongest correlation is {attributes['strongest_with_total_hours']:.2f}, and chance "
        f"alone gives one that strong in {attributes['joint_p_value']:.0%} of the cases",
        # Limits
        f"found in {power['0.5']:.0%} of the trials, hardly more than the false alarms "
        f"({power['0.0']:.0%})",
    ]


@pytest.mark.parametrize("snippet", snippets())
def test_the_readme_quotes_the_results_of_the_notebook(snippet: str) -> None:
    assert snippet in README


def test_the_words_of_the_readme_follow_from_the_results() -> None:
    employees, absences = RESULTS["employees"]["tests"], RESULTS["absences"]["tests"]
    # "The 36 employees show no groups", for every algorithm and reference.
    assert all(t["clusters"] == 1 for tests in employees.values() for t in tests.values())
    # "K-means also stops at two clusters. Ward's method stops at three."
    for tests in absences.values():
        assert [tests[name]["clusters"] for name in ALGORITHMS] == [2, 2, 3]
    # "The first split brings the whole surplus."
    surplus = RESULTS["absences"]["surplus"]
    assert surplus["2"] == max(surplus.values())
    # "many of the shuffled tables have clusters that are at least as stable as the real ones"
    stability = RESULTS["employees"]["stability"].values()
    assert all(row["at_least_as_stable"] >= 0.2 for row in stability)
    # "Seven employees", "four attributes", "Two links remain", "One record"
    assert RESULTS["concentration"]["employees_for_half"]["value"] == 7
    assert RESULTS["attributes"]["clear_if_independent"] == 4
    assert len(RESULTS["attributes"]["clear_by_employee"]) == 2
    assert RESULTS["data"]["misfiled"] == 1


def test_no_reason_is_named_for_fewer_than_five_employees() -> None:
    other = [name for name in RESULTS["reasons"]["shares"] if "fewer than 5 employees" in name]
    assert len(other) == 1


def test_every_chart_of_the_readme_exists_and_every_chart_is_used() -> None:
    shown = set(re.findall(r"\(images/([\w-]+\.png)\)", README))
    assert shown == {path.name for path in (ROOT / "images").glob("*.png")}
