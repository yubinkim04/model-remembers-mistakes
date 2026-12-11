"""Prompt wording and reply parsing, exactly as in the paper's runs (prompt version spider-v1, direct style).

Nothing in the wording says whether a record is right: records are "earlier questions asked about this database, and
the query that was run for each". The direct style prefills the assistant turn with an opening ```sql fence, so the
model writes only the query (thinking off).
"""
import re

from .spider import one_line

SYSTEM = ("You write SQLite queries. Each message gives the schema of a SQLite database and a question about its "
          "data. Write one SQLite query that answers the question.\n"
          "Reply with the query only, in one ```sql code block.")
PREFILL = "```sql\n"
NOTES_HEADER = "Records of earlier questions asked about this database, and the query that was run for each."
CHAT_REPLY = "```sql\n{}\n```"
MEMFILE_HEADER = ("Your memory file for this database (MEMORY.md). It is append-only: one entry is added after each "
                  "question.")
MEMFILE_TITLE = "# MEMORY.md"


def render_user(schema, question, notes=None):
    """The table memory's prompt. notes: None (no records) or [(question, query)] in display order."""
    out = ["Database schema:", "", schema]
    if notes:
        out += ["", NOTES_HEADER]
        for i, (q, sql) in enumerate(notes, 1):
            out += ["", f"Record {i}", f"Question: {q}", f"Query: {one_line(sql)}"]
        out += ["", f"New question: {question}"]
    else:
        out += ["", f"Question: {question}"]
    return "\n".join(out)


def render_memfile(schema, question, notes=None):
    """The memory-file form: the same history as the conversation, as an append-only file in one user message."""
    if not notes:
        return render_user(schema, question)
    out = ["Database schema:", "", schema, "", MEMFILE_HEADER, "", MEMFILE_TITLE]
    for i, (q, sql) in enumerate(notes, 1):
        out += ["", f"## Entry {i}", f"Question: {q}", f"Query: {one_line(sql)}"]
    out += ["", f"New question: {question}"]
    return "\n".join(out)


def messages(user):
    """[system, user ... , prefilled assistant]: user is a string or a list of conversation turns."""
    turns = [dict(m) for m in user] if isinstance(user, list) else [{"role": "user", "content": user}]
    return [{"role": "system", "content": SYSTEM}] + turns + [{"role": "assistant", "content": PREFILL}]


THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)(```|\Z)", re.S)


def parse_reply(text):
    """The query in a reply (the prefill included): <think> blocks dropped, then the last ```sql (or ```sqlite) block;
    an unterminated final block counts. None if there is none."""
    text = THINK.sub("", text or "")
    blocks = [m.group(2) for m in FENCE.finditer(text) if m.group(1).lower() in ("sql", "sqlite")]
    if not blocks:
        return None
    q = blocks[-1].strip()
    while q.endswith(";"):
        q = q[:-1].rstrip()
    return q or None
