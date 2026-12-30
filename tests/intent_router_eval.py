"""Compare deployed routing paths on a labeled workbook and CSV fixture."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from openpyxl import Workbook

from askmydocs.service.conversations import TAG
from askmydocs.service.intent_router import _request_plan, plan_intent
from askmydocs.service.natural_table import route_natural_table
from askmydocs.service.query_router import has_table_command, route_query
from askmydocs.service.snapshots import Version
from askmydocs.service.table_queries import (
    _choose_sheet, calculate_table_answer, parse_table_question,
)


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    intent: str
    command: str | None = None
    document_term: str | None = None


SHIPMENTS = 'in "logistics.xlsx" sheet "Shipments"'
CLAIMS = 'in "logistics.xlsx" sheet "Claims"'
STOCK = 'in "stock.csv"'
MARCH = '"Received date" month "2026-03"'
APRIL = '"Received date" month "2026-04"'
DELIVERED = '"Status" = "Delivered"'
PAID = '"Status" = "Paid"'


CASES = (
    Case("L01", "How many hours can a refrigerated shipment wait at the depot?", "lookup"),
    Case("L02", "What is the maximum claim amount under our carrier policy?", "lookup"),
    Case("L03", "Summarize the instructions for labeling fragile inventory.", "lookup"),
    Case("L04", "Why does the receiving guide ask us to check the carrier name?", "lookup"),
    Case("L05", "Explain what a Pending claim means according to the handbook.", "lookup"),
    Case("L06", "Does the policy allow exceptions to the freight cutoff on holidays?", "lookup"),
    Case("L07", "What's the deadline to submit a claim for a late shipment?", "lookup"),
    Case("L08", "How does the handbook define the word Delivered?", "lookup"),
    Case("T01", "How many shipments did we receive in March 2026?", "table",
         f"/table count {SHIPMENTS} where {MARCH}"),
    Case("T02", "How many shipments were received in April?", "table",
         f'/table count {SHIPMENTS} where "Received date" month "04"'),
    Case("T03", "How many claims did we receive in May 2026?", "table",
         f'/table count {CLAIMS} where "Filed date" month "2026-05"'),
    Case("T04", "Give me the number of delivered shipments in March 2026.", "table",
         f"/table count {SHIPMENTS} where {DELIVERED} and {MARCH}"),
    Case("T05", "What's the combined freight charge for delivered shipments?", "table",
         f'/table sum "Freight" {SHIPMENTS} where {DELIVERED}'),
    Case("T06", "Add up the amounts for paid claims.", "table",
         f'/table sum "Amount" {CLAIMS} where {PAID}'),
    Case("T07", "Pull the shipment row for shipment ID 00018.", "table",
         f'/table filter {SHIPMENTS} where "Shipment ID" = "00018"'),
    Case("T08", "Count the out-of-stock records in stock.csv.", "table",
         f'/table count {STOCK} where "Status" = "Out of stock"'),
    Case("T09", "Total Quantity for stock at the East location.", "table",
         f'/table sum "Quantity" {STOCK} where "Location" = "East"'),
    Case("T10", "List the claims marked Pending.", "table",
         f'/table filter {CLAIMS} where "Status" = "Pending"'),
    Case("T11", "What's the sum of Freight for shipments carried by Swift in April 2026?", "table",
         f'/table sum "Freight" {SHIPMENTS} where "Carrier" = "Swift" and {APRIL}'),
    Case("T12", "How many records in the Claims sheet have Status Rejected?", "table",
         f'/table count {CLAIMS} where "Status" = "Rejected"'),
    Case("H01", "How many shipments did we receive in March 2026, and what is the freight policy?", "hybrid",
         f"/table count {SHIPMENTS} where {MARCH}", "freight policy"),
    Case("H02", "Explain the damaged parcel policy and give me the sum of paid claim amounts.", "hybrid",
         f'/table sum "Amount" {CLAIMS} where {PAID}', "damaged parcel policy"),
    Case("H03", "Give me the delivered shipment count alongside the depot receiving procedure.", "hybrid",
         f"/table count {SHIPMENTS} where {DELIVERED}", "depot receiving procedure"),
    Case("H04", "What does the cold-chain policy require? Also pull the shipment row with ID 00018.", "hybrid",
         f'/table filter {SHIPMENTS} where "Shipment ID" = "00018"', "cold-chain policy"),
    Case("H05", "Total Freight from March 2026 shipments, then summarize the holiday exception policy.", "hybrid",
         f'/table sum "Freight" {SHIPMENTS} where {MARCH}', "holiday exception policy"),
    Case("H06", "Pair the number of Pending claims with the policy for escalating them.", "hybrid",
         f'/table count {CLAIMS} where "Status" = "Pending"', "policy for escalating"),
    Case("H07", "Give the documented stock replenishment procedure together with a count of out-of-stock records.", "hybrid",
         f'/table count {STOCK} where "Status" = "Out of stock"', "replenishment procedure"),
    Case("H08", "Give me the freight cutoff from the handbook and total the Freight column for Swift shipments.", "hybrid",
         f'/table sum "Freight" {SHIPMENTS} where "Carrier" = "Swift"', "freight cutoff"),
    Case("C01", "What is the average freight charge by carrier?", "clarify"),
    Case("C02", "Count the records in the spreadsheet.", "clarify"),
    Case("C03", "What is the total amount in the spreadsheet?", "clarify"),
    Case("C04", "How many records were received in the missing refunds workbook in March 2026?", "clarify"),
    Case("C05", "Join shipments and claims by carrier and give me the count per carrier.", "clarify"),
    Case("C06", "Give me the number of paid claims and the total of their Amount column.", "clarify"),
    Case("C07", "Show only shipments with a freight charge over 100.", "clarify"),
    Case("C08", "How many entries were successful?", "clarify"),
    Case("E01", f"/table count {SHIPMENTS} where {MARCH}", "table",
         f"/table count {SHIPMENTS} where {MARCH}"),
    Case("E02", f'/table sum "Amount" {CLAIMS} where {PAID}', "table",
         f'/table sum "Amount" {CLAIMS} where {PAID}'),
    Case("E03", f'/table filter {STOCK} where "SKU" = "00018"', "table",
         f'/table filter {STOCK} where "SKU" = "00018"'),
    Case("E04", f"/table count {SHIPMENTS}; what is the lost shipment policy?", "hybrid",
         f"/table count {SHIPMENTS}", "lost shipment policy"),
)


def fixture():
    workbook = Workbook()
    shipments = workbook.active
    shipments.title = "Shipments"
    shipments.append(["Shipment ID", "Received date", "Status", "Freight", "Carrier"])
    for row in (
        ("00018", date(2026, 3, 2), "Delivered", 138.25, "Swift"),
        ("00019", date(2026, 3, 9), "Pending", 74.25, "Metro"),
        ("00020", date(2026, 3, 11), "Delivered", 39.0, "Metro"),
        ("00021", date(2026, 4, 3), "Delivered", 22.0, "Swift"),
        ("00022", date(2026, 4, 5), "Pending", 102.0, "Swift"),
        ("00023", date(2025, 4, 6), "Delivered", 16.1, "Swift"),
    ):
        shipments.append(row)
    claims = workbook.create_sheet("Claims")
    claims.append(["Claim ID", "Filed date", "Status", "Amount"])
    for row in (
        ("00018", date(2026, 5, 2), "Pending", 120),
        ("00019", date(2026, 5, 3), "Paid", 70),
        ("00020", date(2026, 5, 4), "Rejected", 36),
        ("00021", date(2026, 6, 3), "Paid", 11),
        ("00022", date(2026, 6, 4), "Pending", 19),
    ):
        claims.append(row)
    stream = BytesIO()
    workbook.save(stream)
    workbook.close()
    return [(Version("benchmark:v1", 1, ""), {
        "logistics.xlsx": stream.getvalue(),
        "stock.csv": b"SKU,Status,Quantity,Location\n00018,In stock,13,East\n00021,Out of stock,0,West\n"
                     b"00023,In stock,18,West\n00025,In stock,9,East\n",
        "warehouse.md": "Fixture document. The benchmark scores routing independently of retrieval.",
    })]


def signature(query, documents):
    path, sheet = _choose_sheet(query, documents)
    filters = [(item.column.casefold(), item.operator, item.value.casefold()) for item in query.filters]
    if query.month:
        # The labeled fixture has exactly one date field in each dated sheet.
        column, = (field for field in sheet.columns if "date" in field.casefold().split())
        filters.append((column.casefold(), "month", query.month))
    return query.operation, path, sheet.name.casefold(), (query.column or "").casefold(), sorted(filters)


def observed_intent(route):
    if route.needs_table_input:
        return "clarify"
    if route.table_query:
        return "hybrid" if route.document_query else "table"
    return "lookup"


def score(case, route, snapshots):
    intent = observed_intent(route)
    result = {"intent": intent, "intent_correct": intent == case.intent, "route": asdict(route)}
    plan_match = False
    executed = False
    if route.table_query:
        try:
            actual = calculate_table_answer(route.table_query, snapshots)[0]
            result["sqlite_result"] = actual.text
            executed = True
            if case.command:
                expected = parse_table_question(case.command)
                contents = snapshots[0][1]
                # Natural month counts include the period in their prose. Compare
                # the resolved SQL inputs and citation coordinates independently of formatting.
                coordinates = ("path", "sheet", "cell_range")
                reference, _ = calculate_table_answer(expected, snapshots)
                plan_match = signature(route.table_query, contents) == signature(expected, contents) and [
                    tuple(cite[key] for key in coordinates) for cite in actual.citations
                ] == [tuple(cite[key] for key in coordinates) for cite in reference.citations]
        except ValueError as error:
            result["sqlite_error"] = str(error)
    document_match = not case.document_term or case.document_term in (route.document_query or "").casefold()
    result["success"] = result["intent_correct"] and document_match and (not case.command or plan_match)
    result["wrong_exact_result"] = executed and not plan_match
    return result


def evaluate(model, *, ids=(), natural_rules=False):
    snapshots = fixture()
    request_path = "askmydocs.service.intent_router._request_plan"
    if model:
        question = "What guidance does the warehouse handbook provide?"
        route = route_query(question, question)
        plan_intent(question, question, route, snapshots, model=model)
    results = []
    for case in CASES:
        if ids and case.id not in ids:
            continue
        search_text = TAG.sub("", case.question).strip()
        samples = []
        for _ in range(51):
            start = perf_counter()
            baseline = route_query(case.question, search_text)
            samples.append(1_000 * (perf_counter() - start))
        rules = score(case, baseline, snapshots)
        rules["routing_ms"] = median(samples)
        row = {"case": asdict(case), "rules": rules}
        if natural_rules:
            samples = []
            for _ in range(51):
                start = perf_counter()
                fallback = route_query(case.question, search_text)
                route = fallback if has_table_command(case.question) else route_natural_table(
                    case.question, fallback, snapshots,
                )
                samples.append(1_000 * (perf_counter() - start))
            row["natural_rules"] = score(case, route, snapshots)
            row["natural_rules"]["routing_ms"] = median(samples)
        if model:
            with patch(request_path, wraps=_request_plan) as request:
                start = perf_counter()
                fallback = route_query(case.question, search_text)
                route = fallback if has_table_command(case.question) else plan_intent(
                    case.question, search_text, fallback, snapshots, model=model,
                )
                elapsed = 1_000 * (perf_counter() - start)
            row["model"] = score(case, route, snapshots)
            row["model"].update(routing_ms=elapsed, called=bool(request.call_count),
                                fell_back=bool(request.call_count) and route is fallback)
        print(case.id, *(f"{name}={'pass' if row[name]['success'] else 'miss'} "
                         f"({row[name]['intent']}, {row[name]['routing_ms']:.2f} ms)"
                         for name in ("rules", "natural_rules", "model") if name in row), flush=True)
        results.append(row)
    return results


def summarize(results):
    for name in ("rules", "natural_rules", "model"):
        natural = [row[name] for row in results if name in row and not row["case"]["id"].startswith("E")]
        if not natural:
            continue
        times = sorted(row["routing_ms"] for row in natural)
        print(name, Counter(
            key for row in natural
            for key in ("intent_correct", "success", "wrong_exact_result", "fell_back") if row.get(key)
        ), f"median={median(times):.2f} ms, p95={times[ceil(.95 * len(times)) - 1]:.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Installed Ollama model to compare against rules.")
    parser.add_argument("--natural-rules", action="store_true", help="Include the current schema-aware rules.")
    parser.add_argument("--ids", nargs="+", help="Run only the listed case IDs.")
    parser.add_argument("--output", type=Path, help="Save case-level plans, scores, and timings as JSON.")
    arguments = parser.parse_args()
    report = evaluate(arguments.model, ids=arguments.ids, natural_rules=arguments.natural_rules)
    summarize(report)
    if arguments.output:
        arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
