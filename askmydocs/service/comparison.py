"""Compare immutable source files directly. Retrieval is for explaining the diff."""

from difflib import SequenceMatcher
from hashlib import sha256
import json
from itertools import zip_longest
import re

from askmydocs.pdf import pdf_pages
from askmydocs.service.rag import citation
from askmydocs.service.snapshots import Documents
from askmydocs.tables import cell_text, is_table, read_tables


def classified(before: Documents, after: Documents):
    for path in sorted(before.keys() | after.keys()):
        if path not in before:
            yield path, "added"
        elif path not in after:
            yield path, "removed"
        elif before[path] != after[path]:
            yield path, "modified"


def line_list(text: str) -> list[str]:
    return re.split(r"\r\n|\r|\n", text) if text else []


def table_lines(sheet):
    if sheet is None:
        return []
    size = sheet.rows[-1].number if sheet.rows else sheet.header_row
    lines = [""] * size
    lines[sheet.header_row - 1] = json.dumps(sheet.columns, ensure_ascii=False)
    for row in sheet.rows:
        lines[row.number - 1] = json.dumps([cell_text(value) for value in row.values], ensure_ascii=False)
    return lines


def paired_sections(path, before, after):
    if is_table(path):
        old = {sheet.name: sheet for sheet in read_tables(before, path)} if before else {}
        new = {sheet.name: sheet for sheet in read_tables(after, path)} if after else {}
        for name in sorted(old.keys() | new.keys()):
            left, right = old.get(name), new.get(name)
            yield table_lines(left), table_lines(right), None, left, right
    elif isinstance(before, bytes) or isinstance(after, bytes):
        old = pdf_pages(before, path) if isinstance(before, bytes) else ()
        new = pdf_pages(after, path) if isinstance(after, bytes) else ()
        for page, (left, right) in enumerate(zip_longest(old, new, fillvalue=""), start=1):
            yield line_list(left), line_list(right), page, None, None
    else:
        yield line_list(before), line_list(after), None, None, None


def diff_citation(version, path, text, first, last, page, sheet):
    if version is None or first == last:
        return None
    token = f"lines-{first + 1}-{last}"
    if page is not None:
        token = f"page-{page}-{token}"
    metadata = {}
    if sheet is not None:
        key = sha256(sheet.name.encode()).hexdigest()[:12]
        token = f"sheet-{key}-{token}"
        metadata = {"sheet": sheet.name, "cell_range": sheet.address(first + 1, last)}
    return citation(version, path, text, first + 1, last, token=token, page=page, **metadata)


def file_changes(before, after, earlier=None, later=None, preferred=()):
    changes = []
    preview_budget = 12_000
    preferred = set(preferred)
    ordered = sorted(classified(before, after), key=lambda entry: (entry[0] not in preferred, entry[0]))
    for path, kind in ordered:
        change = {"path": path, "kind": kind, "hunks": [], "truncated": False}
        changes.append(change)
        if preview_budget <= 0:
            change["truncated"] = True
            continue
        for old, new, page, old_sheet, new_sheet in paired_sections(path, before.get(path, ""), after.get(path, "")):
            if old == new:
                continue
            if len(change["hunks"]) == 8 or preview_budget <= 0:
                change["truncated"] = True
                break
            if len(old) + len(new) > 20_000:
                change["truncated"] = True
                continue
            for op, a, b, c, d in SequenceMatcher(None, old, new).get_opcodes():
                if op == "equal":
                    continue
                if len(change["hunks"]) == 8 or preview_budget <= 0:
                    change["truncated"] = True
                    break
                old_text = "\n".join(old[a:b])
                new_text = "\n".join(new[c:d])
                old_excerpt = old_text[:min(1_600, preview_budget)]
                preview_budget -= len(old_excerpt) + 100
                new_excerpt = new_text[:min(1_600, max(0, preview_budget))]
                preview_budget -= len(new_excerpt) + 100
                if len(old_text) > len(old_excerpt) or len(new_text) > len(new_excerpt):
                    change["truncated"] = True
                change["hunks"].append({
                    "before": old_excerpt, "after": new_excerpt,
                    "earlier": diff_citation(earlier, path, old_excerpt, a, b, page, old_sheet),
                    "later": diff_citation(later, path, new_excerpt, c, d, page, new_sheet),
                })
    return changes


def compare_snapshots(snapshots, preferred=()):
    ordered = sorted(snapshots, key=lambda pair: pair[0].number)
    return [
        {"before": earlier.label, "after": later.label,
         "files": file_changes(before, after, earlier, later, preferred)}
        for (earlier, before), (later, after) in zip(ordered, ordered[1:])
    ]


def model_diff(comparisons):
    return [
        {"before": pair["before"], "after": pair["after"], "paths": [
            {"path": file["path"], "kind": file["kind"], "changes": [
                {"before": hunk["before"][:400], "after": hunk["after"][:400]}
                for hunk in file["hunks"][:2]
            ]} for file in pair["files"][:4]
        ]} for pair in comparisons[:3]
    ]


def changed_evidence(comparisons, maximum=12):
    unique = {}
    for pair in comparisons:
        for file in pair["files"]:
            for hunk in file["hunks"]:
                for item in (hunk["earlier"], hunk["later"]):
                    if item:
                        unique.setdefault(item["id"], item)
                        if len(unique) >= maximum:
                            return list(unique.values())
    return list(unique.values())
