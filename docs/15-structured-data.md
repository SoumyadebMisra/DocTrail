# Excel and CSV

DocTrail imports text-native `.xlsx` workbooks and comma-delimited UTF-8 `.csv` files from folders and ZIPs. Members can add or replace a table file to create a new saved version. Each snapshot keeps the original file. The preview selects a sheet and displays the original row numbers. A citation such as `Returns!A12:D12` opens that range in its saved version.

Use one table per worksheet, with distinct column names in the first nonblank row. Blank data rows retain their position in the preview. Store identifiers such as `00123` as text in Excel to preserve the leading zeros. DocTrail reads cached Excel formula results. A cell without a cached result shows **Formula result unavailable**. [openpyxl loading options](https://openpyxl.readthedocs.io/en/stable/tutorial.html#loading-from-a-file)

## Ask questions

Plain-language lookup uses the existing hybrid index. Each indexed table passage groups complete rows and repeats the column names alongside values.

Ask for calculations in ordinary language. The router recognizes counts, sums, and exact filters and checks the file, sheet, columns, and filter values against the selected versions. SQLite evaluates the whole selected sheet and returns a cited result. Use **Ask about this table** in a spreadsheet preview to prefill a question with its file and sheet. You can edit the question before sending.

Try these questions with a spreadsheet that has matching sheet and column names.

```text
How many approved returns did we receive in March 2026?
Add up the Amount column for approved returns.
Show the Returns row with Order ID 00123.
Count approved returns and explain the return policy.
```

If the target or filter is unclear, DocTrail asks for the missing detail in chat. **Edit question** brings the original wording back to the composer. Exact filters can use matching values from the sheet, such as `Approved` in `Status`. The router asks for clarification when a term matches more than one column or the request needs an unsupported operation.

The `/table` command is also available for explicit control over the file, sheet, and filters.

```text
@v1 /table count in "orders.xlsx" sheet "Returns"
@v1 /table count in "orders.xlsx" sheet "Returns" where "Received date" month "2026-03"
@v1 /table sum "Amount" in "orders.xlsx" sheet "Returns" where "Status" = "Approved"
@v1 /table filter in "orders.csv" where "Order ID" = "00123"
```

For files with multiple sheets, specify the sheet by name. Join up to five filters with `and`. Equality matches text case-insensitively. Month filters use ISO dates and accept `YYYY-MM` or `MM`. For a uniquely named sheet with one recognized date column, a question like “How many returns did we receive in March?” counts March rows across all years. Include the year to restrict it. Sums use decimal arithmetic and report an error when a matching value is nonnumeric or a formula result is unavailable. Filters show up to five matching rows under **Retrieved evidence**. Aggregate citations open the span of matching rows.

## Combine documents and tables

Ask `@v1 How many returns did we receive in March 2026, and what does the return policy say?` to use both retrieval paths. The router separates the calculation from the policy question. Hybrid search retrieves Markdown, text, and PDF passages for the policy question. SQLite computes the count over the selected workbook. Both use the same authorized version.

```mermaid
flowchart LR
    question[Question + saved versions] --> router[Query router]
    router --> documents[Hybrid document retrieval]
    router --> tables[Structured SQLite retrieval]
    documents --> evidence[Combined cited evidence]
    tables --> evidence
    evidence --> answer[Grounded answer]
```

Mixed requests pack evidence from both paths before calling the answer model once. Each source keeps its original citation location. If a calculation cannot be resolved, DocTrail explains the gap and can still answer the document part. With no answer model or no answer citing both branches, chat shows the exact result and the available document passages. Use `;` to join a `/table` command with a prose question, for example `@v1 /table count in "orders.xlsx" sheet "Returns"; what does the return policy say?` For formulas beyond the supported natural wording, use the explicit table command.

## Optional model routing

Set `ASK_DOCS_ROUTER_MODEL` to an installed local Ollama model, such as `llama3`, and restart the server to experiment with model routing for requests that the rules leave on ordinary retrieval. This setting is independent of the answer model and works with `ASK_DOCS_BACKEND=search`. Exact routes and clarifications from the rules take precedence. Explicit `/table` commands always use the existing parser.

The router sends the question and the selected snapshots' shared file names, sheet names, and column names to local Ollama. Table rows and document passages stay out of the routing prompt. The model proposes a lookup, a table operation, or both. The backend checks the table and column references before handing a supported count, sum, or filter to SQLite. If the request is ambiguous, specify the sheet and columns with `/table`. If the model is unavailable or returns malformed output, the existing rule-based router handles the request.

Rules remain the default for exact results. The [routing benchmark](17-intent-routing-evaluation.md) compares coverage, incorrect exact results, and latency for the two modes.

## Server path

Read-only `openpyxl` handles Excel and Python's `csv` reader handles CSV. The upload path validates the table before publishing the snapshot. The indexer uses the original row values to build search passages. Calculations accept the defined operations and pass filter values as bound SQLite parameters. Existing upload budgets apply, with additional limits of 12 sheets, 5,000 rows per sheet, 40 columns, and 30,000 cells per file. [openpyxl read-only mode](https://openpyxl.readthedocs.io/en/stable/optimized.html) · [SQLite parameter binding](https://docs.python.org/3/library/sqlite3.html#how-to-use-placeholders-to-bind-values-in-sql-queries)

Run `python -m unittest tests.test_table_workspace tests.test_query_router -v`. The fixtures cover two sheets, a blank row, leading-zero IDs, uncached formulas, exact calculations, and historical workbook citations after a replacement.
