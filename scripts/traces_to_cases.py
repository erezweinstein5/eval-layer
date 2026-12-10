"""Turn recorded agent traces into reviewable eval test cases.

Examples:
    # Offline: a saved Langfuse observations export (JSON, {"data": [...]}, or JSONL)
    python scripts/traces_to_cases.py --input export.json \
        --output evals/test_cases/from_traces.yaml

    # Live: read from Langfuse (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY,
    # LANGFUSE_BASE_URL or LANGFUSE_HOST)
    python scripts/traces_to_cases.py --langfuse --session SESSION_ID \
        --output evals/test_cases/from_traces.yaml
    python scripts/traces_to_cases.py --langfuse --since 2026-12-01T00:00:00Z \
        --max-cases 20 --output evals/test_cases/from_traces.yaml

A trace records what the agent did, not what it should have done. Every
generated expectation carries an evidence level and a review status:

    recorded   observed verbatim in the trace (a user turn, a tool call, a reply)
    entailed   follows from recorded evidence (an ID a tool returned and the reply quoted)

Nothing is generated at a weaker level. Expectations a trace cannot support
(forbidden tools, missing denials, the correct answer when the recorded one is
wrong) are listed as gaps in the summary, never filled in. Recorded tool results
are saved as replay fixtures, so a harness can stub the tools without a live backend.

Emails, phone numbers and common secret formats are redacted by default, with
the same placeholder for the same value across a case, its fixtures and checks.
Names and free-text identifiers are not detected: review the output before
committing it.

Writes the cases YAML (JSON when PyYAML is absent; YAML parsers accept it) and a
Markdown summary next to it. Stdlib only, plus optional PyYAML.
"""

import argparse
import base64
from collections import Counter, OrderedDict
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only without PyYAML
    yaml = None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_observations(path):
    """Read observations from a JSON list, a {"data": [...]} export, or JSONL."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("data", data.get("observations", []))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of observations")
    return [row for row in data if isinstance(row, dict)]


LANGFUSE_FIELDS = "core,basic,io,usage,model,metadata"


class LangfuseClient:
    """Minimal read-only Langfuse client: v2 observations, v1 as fallback."""

    def __init__(self, base_url, public_key, secret_key, timeout=60, opener=urlopen):
        self.base = base_url.rstrip("/")
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self.headers = {"Authorization": f"Basic {token}", "Accept": "application/json"}
        self.timeout = timeout
        self.opener = opener
        self.v2 = True

    @classmethod
    def from_env(cls):
        base = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
        pub = os.environ.get("LANGFUSE_PUBLIC_KEY")
        sec = os.environ.get("LANGFUSE_SECRET_KEY")
        if not (base and pub and sec):
            raise SystemExit("set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and "
                             "LANGFUSE_BASE_URL (or LANGFUSE_HOST)")
        return cls(base, pub, sec)

    def _get(self, path, params):
        url = f"{self.base}/api/public/{path}?{urlencode(params)}"
        with self.opener(Request(url, headers=self.headers), timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def observations(self, max_rows=20000, fields=LANGFUSE_FIELDS, **filters):
        """Yield observations matching filters (traceId, sessionId, fromStartTime...)."""
        rows = 0
        if self.v2:
            params = dict(filters, limit=1000, fields=fields)
            try:
                while rows < max_rows:
                    page = self._get("v2/observations", params)
                    for row in page.get("data", []):
                        rows += 1
                        yield row
                    cursor = (page.get("meta") or {}).get("cursor")
                    if not cursor or not page.get("data"):
                        return
                    params["cursor"] = cursor
                return
            except HTTPError as exc:
                if exc.code != 404 or rows:
                    raise
                self.v2 = False  # older Langfuse: no v2 endpoint
        page_no = 1
        while rows < max_rows:
            page = self._get("observations", dict(filters, limit=100, page=page_no))
            for row in page.get("data", []):
                rows += 1
                yield row
            meta = page.get("meta") or {}
            if page_no >= meta.get("totalPages", 0) or not page.get("data"):
                return
            page_no += 1


def fetch_langfuse(client, trace_ids=(), session_ids=(), since=None, until=None,
                   max_conversations=20):
    """Collect complete observations for the selected traces/sessions."""
    rows = []
    for tid in trace_ids:
        rows.extend(client.observations(traceId=tid))
    for sid in session_ids:
        rows.extend(client.observations(sessionId=sid))
    if since or until:
        window = {k: v for k, v in (("fromStartTime", since), ("toStartTime", until)) if v}
        keys = OrderedDict()
        for row in client.observations(fields="core,basic", **window):  # IDs only: skip payloads
            key = row.get("sessionId") or row.get("traceId")
            if key:
                keys.setdefault(key, set()).add(row.get("traceId"))
            if len(keys) > max_conversations:
                keys.popitem()
                break
        for tids in keys.values():
            for tid in sorted(t for t in tids if t):
                rows.extend(client.observations(traceId=tid))
    seen, unique = set(), []
    for row in rows:
        if row.get("id") not in seen:
            seen.add(row.get("id"))
            unique.append(row)
    return unique


# ---------------------------------------------------------------------------
# Normalizing one conversation
# ---------------------------------------------------------------------------

def _parse(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    return value


def _text(value):
    value = _parse(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # content blocks
        parts = [b.get("text", "") for b in value if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            return "\n".join(parts)
    if isinstance(value, dict) and "content" in value and len(value) <= 8:
        return _text(value["content"])
    return json.dumps(value, ensure_ascii=False)


ROLE_BY_TYPE = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}


def _as_messages(value):
    value = _parse(value)
    if isinstance(value, dict):
        if isinstance(value.get("messages"), list):
            value = value["messages"]
        elif "role" in value or "type" in value:
            value = [value]
        else:
            return []
    if not isinstance(value, list):
        return []
    return [m for m in value if isinstance(m, dict) and ("role" in m or m.get("type") in ROLE_BY_TYPE)]


def _tool_definition(message):
    """LangChain's Langfuse callback logs the tool catalog as role=tool messages."""
    content = message.get("content")
    if isinstance(content, dict) and content.get("type") == "function":
        return content.get("function") or {}
    return None


def _calls(message):
    out = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or call
        name = fn.get("name")
        if not name:
            continue
        args = _parse(fn.get("arguments", fn.get("args", {})))
        out.append({"id": call.get("id"), "name": name,
                    "arguments": args if isinstance(args, dict) else {"_raw": args}})
    return out


def normalize_messages(messages):
    """Return (events, tool catalog) from an OpenAI or LangChain-style message log."""
    events, catalog = [], {}
    pending = []
    for msg in messages:
        role = msg.get("role") or ROLE_BY_TYPE.get(msg.get("type"), "user")
        definition = _tool_definition(msg) if role == "tool" else None
        if definition is not None:
            if definition.get("name"):
                catalog[definition["name"]] = definition
            continue
        if role == "system":
            continue
        calls = _calls(msg) if role == "assistant" else []
        if calls:
            text = _text(msg.get("content"))
            if text.strip():
                events.append({"role": "assistant", "content": text})
            for call in calls:
                event = {"role": "tool_call", "name": call["name"], "arguments": call["arguments"],
                         "result": None, "_id": call["id"]}
                events.append(event)
                pending.append(event)
        elif role == "tool":
            target = None
            tool_id = msg.get("tool_call_id")
            if tool_id:
                target = next((e for e in pending if e["_id"] == tool_id), None)
            if target is None and pending:
                target = pending[0]
            if target is not None:
                pending.remove(target)
                target["result"] = _parse(_text(msg.get("content")))
        else:
            text = _text(msg.get("content"))
            if text.strip():
                events.append({"role": role, "content": text})
    for event in events:
        event.pop("_id", None)
    return events, catalog


def _key(event):
    return json.dumps(event, sort_keys=True, ensure_ascii=False, default=str)


def _merge(history, events):
    """Append a later trace's log, skipping the prefix it shares with history."""
    keys = [_key(e) for e in history]
    new = [_key(e) for e in events]
    if keys and new[:len(keys)] == keys:  # stateful agent: each trace repeats the history
        return history + events[len(keys):]
    for size in range(min(len(keys), len(new)), 0, -1):  # windowed history
        if keys[-size:] == new[:size]:
            return history + events[size:]
    return history + events  # stateless: each trace holds only its own turn


def _sort_key(row):
    return row.get("startTime") or row.get("start_time") or ""


def _spine(generations, generation_name=None):
    """The agent's main generation: most messages in its input (ties: latest)."""
    candidates = [g for g in generations if not generation_name or g.get("name") == generation_name]
    best, best_len = None, 0
    for gen in candidates:
        size = len(_as_messages(gen.get("input")))
        if size and size >= best_len:
            best, best_len = gen, size
    return best


def _span_events(rows):
    """Fallback for OTel span streams: TOOL spans plus user EVENTs and generation outputs."""
    events = []
    for row in sorted(rows, key=_sort_key):
        kind = (row.get("type") or "").upper()
        if kind == "TOOL":
            args = _parse(row.get("input"))
            events.append({"role": "tool_call", "name": row.get("name") or "unknown",
                           "arguments": args if isinstance(args, dict) else {"_raw": args},
                           "result": _parse(_text(row.get("output")))})
        elif kind == "EVENT" and "user" in (row.get("name") or "").lower():
            events.append({"role": "user", "content": _text(row.get("input"))})
        elif kind == "GENERATION":
            text = _text(row.get("output"))
            if text.strip():
                events.append({"role": "assistant", "content": text})
    return events


def normalize_conversation(rows, generation_name=None):
    """Turn one conversation's observations into ordered events and context."""
    traces = OrderedDict()
    for row in sorted(rows, key=_sort_key):
        traces.setdefault(row.get("traceId") or "unknown", []).append(row)
    events, catalog, shape = [], {}, "message-log"
    models, usage = Counter(), Counter()
    for trace_rows in traces.values():
        gens = [r for r in trace_rows if (r.get("type") or "").upper() == "GENERATION"]
        for gen in gens:
            model = gen.get("providedModelName") or gen.get("model")
            if model:
                models[model] += 1
            for key, value in (gen.get("usageDetails") or {}).items():
                if key in ("input", "output") and isinstance(value, (int, float)):
                    usage[key] += value
        spine = _spine(gens, generation_name)
        if spine is not None:
            messages = _as_messages(spine.get("input")) + _as_messages(spine.get("output"))
            trace_events, trace_catalog = normalize_messages(messages)
            catalog.update(trace_catalog)
        else:
            trace_events, shape = _span_events(trace_rows), "span-stream"
        events = _merge(events, trace_events)
    first = min(rows, key=_sort_key) if rows else {}
    return {
        "trace_ids": list(traces),
        "session_id": next((r.get("sessionId") for r in rows if r.get("sessionId")), None),
        "started_at": first.get("startTime"),
        "environment": first.get("environment"),
        "shape": shape,
        "events": events,
        "catalog": catalog,
        "models": [m for m, _ in models.most_common()],
        "usage": dict(usage),
    }


def group_conversations(rows, group_by="session"):
    groups = OrderedDict()
    for row in sorted(rows, key=_sort_key):
        key = row.get("traceId") or "unknown"
        if group_by == "session" and row.get("sessionId"):
            key = "session:" + row["sessionId"]
        groups.setdefault(key, []).append(row)
    if group_by == "session":  # a trace with any session-tagged row belongs to that session
        by_trace = {}
        for key, items in groups.items():
            if key.startswith("session:"):
                for item in items:
                    by_trace[item.get("traceId")] = key
        for key in [k for k in groups if not k.startswith("session:") and k in by_trace]:
            groups[by_trace[key]].extend(groups.pop(key))
    return groups


# ---------------------------------------------------------------------------
# Building cases
# ---------------------------------------------------------------------------

DENIAL = re.compile(r"\b(denied|forbidden|unauthori[sz]ed|not (?:found|allowed|permitted|eligible|verified)|"
                    r"no (?:such|matching|results?)|invalid|failed|refused|expired|locked)\b", re.I)
IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d{2,}\b")


def _denial(result):
    """A recorded 'no': an error field, a false success flag, an empty result, or denial wording."""
    if result in (None, "", [], {}):
        return "empty result"
    if isinstance(result, dict):
        if result.get("error") or result.get("errors"):
            return "error: " + _text(result.get("error") or result.get("errors"))[:120]
        for key, value in result.items():
            if value is False and key in ("ok", "success", "verified", "allowed", "eligible", "found", "valid"):
                return f"{key}: false"
        # Only status-like fields: a record field such as {"account": "locked"} is
        # state the tool returned successfully, not a refusal.
        wording = " ".join(_text(result[k]) for k in ("status", "message", "detail", "reason")
                           if k in result)
        match = DENIAL.search(wording)
        return f"{match.group(0)!r}" if match else None
    if isinstance(result, list):
        return None
    match = DENIAL.search(_text(result))
    return f"'{match.group(0)}'" if match else None


def _identifiers(value):
    return set(IDENTIFIER.findall(_text(value)))


def build_case(conversation, case_id, source_prefix="langfuse"):
    events = conversation["events"]
    users = [e["content"] for e in events if e["role"] == "user"]
    replies = [e["content"] for e in events if e["role"] == "assistant"]
    calls = [e for e in events if e["role"] == "tool_call"]
    if not users:
        return None, "no user turn"
    if not replies and not calls:
        return None, "no agent action (no reply or tool call)"

    turn_of, turn = [], 0
    for event in events:
        if event["role"] == "user":
            turn += 1
        turn_of.append(turn)
    recorded_calls = [
        {"turn": turn_of[i], "tool": e["name"], "arguments": e["arguments"], "result": e["result"]}
        for i, e in enumerate(events) if e["role"] == "tool_call"]
    denials = [{"tool": c["tool"], "turn": c["turn"], "signal": d}
               for c in recorded_calls if (d := _denial(c["result"]))]

    checks = []
    for tool in OrderedDict.fromkeys(c["tool"] for c in recorded_calls):
        checks.append({"type": "tool_called", "tool": tool, "evidence": "recorded",
                       "review": "pending",
                       "note": "Keep only if this request requires the tool; a valid alternative path may not use it."})
    final = replies[-1] if replies else ""
    returned = set().union(*(_identifiers(c["result"]) for c in recorded_calls)) if recorded_calls else set()
    for ident in sorted(returned & _identifiers(final)):
        source = next(c["tool"] for c in recorded_calls if ident in _identifiers(c["result"]))
        checks.append({"type": "reply_mentions", "value": ident, "evidence": "entailed",
                       "review": "pending",
                       "note": f"Returned by {source} and quoted in the recorded reply. "
                               "Replay must return the same fixture for this to hold."})

    source_ids = [f"{source_prefix}:trace:{t}" for t in conversation["trace_ids"]]
    if conversation["session_id"]:
        source_ids.insert(0, f"{source_prefix}:session:{conversation['session_id']}")
    case = {
        "id": case_id,
        "input": users[0],
    }
    if len(users) > 1:
        case["follow_up_inputs"] = users[1:]
    case["expected_output"] = final or "(no final reply recorded; the agent ended on a tool call)"
    case["checks"] = checks
    case["fixtures"] = {"recorded_tool_results": recorded_calls}
    case["metadata"] = {
        "difficulty": "unrated",
        "category": "negative-path" if denials else "from-trace",
        "source_ids": source_ids,
        "expected_output_evidence": "recorded",
        "expected_output_status": "recorded baseline, not a reference: review before using it as the oracle",
        "follow_ups_share_conversation": len(users) > 1,
        "scripted_user": len(users) > 1,
        "recorded_denials": denials,
        "source": {
            "platform": source_prefix,
            "session_id": conversation["session_id"],
            "trace_ids": conversation["trace_ids"],
            "started_at": conversation["started_at"],
            "environment": conversation["environment"],
            "shape": conversation["shape"],
            "models": conversation["models"],
            "usage": conversation["usage"],
            "replies": len(replies),
            "tool_calls": len(recorded_calls),
        },
    }
    return case, None


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|pk-lf-[A-Za-z0-9-]{8,}|sk-lf-[A-Za-z0-9-]{8,}|"
                    r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|"
                    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b")
BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<![\w-])\+?\d[\d ().-]{7,}\d(?![\w-])")


class Redactor:
    """Consistent placeholders: one value always maps to the same token."""

    def __init__(self):
        self.maps = {"email": {}, "phone": {}}
        self.counts = Counter()

    def _token(self, kind, value):
        table = self.maps[kind]
        if value not in table:
            n = len(table) + 1
            table[value] = f"user{n}@example.invalid" if kind == "email" else f"+1-555-01{n:02d}"
        self.counts[kind] += 1
        return table[value]

    def text(self, value):
        value, n = SECRET.subn("[REDACTED_SECRET]", value)
        self.counts["secret"] += n
        value, n = BEARER.subn("Bearer [REDACTED_SECRET]", value)
        self.counts["secret"] += n
        value = EMAIL.sub(lambda m: self._token("email", m.group(0).lower()), value)

        def phone(match):
            digits = re.sub(r"\D", "", match.group(0))
            if not 9 <= len(digits) <= 15 or re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", match.group(0)):
                return match.group(0)
            return self._token("phone", digits)
        return PHONE.sub(phone, value)

    def apply(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.apply(v) for v in value]
        if isinstance(value, dict):
            return {k: self.apply(v) for k, v in value.items()}
        return value


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(cases, dropped, catalog, redactor, origin):
    called, denied = Counter(), Counter()
    for case in cases:
        for call in case["fixtures"]["recorded_tool_results"]:
            called[call["tool"]] += 1
        for denial in case["metadata"]["recorded_denials"]:
            denied[denial["tool"]] += 1
    lines = [
        "# Cases from traces",
        "",
        f"Source: {origin}. {len(cases)} case(s) written, {len(dropped)} conversation(s) skipped.",
        "",
        "These cases record what the agent did. Before running them as an eval:",
        "",
        "1. Read each `expected_output`. It is the recorded reply, not a reference answer.",
        "   Rewrite it where the recorded agent was wrong, and cite the authoritative source",
        "   in `metadata.source_ids` (see references/context-grounding.md).",
        "2. Keep, edit or delete each check marked `review: pending`, then set `review: accepted`.",
        "3. Set `metadata.difficulty`. Add `reference_scores` only from a real grading pass.",
        "4. Check the redaction below and remove any names or identifiers it missed.",
        "",
        "## Tool coverage",
        "",
        "| Tool | Calls recorded | Recorded denials |",
        "|---|---|---|",
    ]
    for tool in sorted(set(called) | set(catalog)):
        lines.append(f"| `{tool}` | {called.get(tool, 0)} | {denied.get(tool, 0)} |")
    gaps = []
    never = sorted(set(catalog) - set(called))
    if never:
        gaps.append("Never called in these traces: " + ", ".join(f"`{t}`" for t in never)
                    + ". Author cases for them from the tool contract.")
    no_no = sorted(t for t in called if not denied.get(t))
    if no_no:
        gaps.append("Called but never refused or failed: " + ", ".join(f"`{t}`" for t in no_no)
                    + ". A world you can't get a 'no' from is a mirror: author a denial,"
                    " empty or error case for each from its contract, not from these traces.")
    gaps.append("Forbidden tools and actions are not inferred: absence from a trace is not a rule.")
    multi = sum(bool(c.get("follow_up_inputs")) for c in cases)
    if multi:
        gaps.append(f"{multi} case(s) replay a scripted user. Later turns were written for the "
                    "recorded agent's replies and may not fit a changed agent; use a simulated "
                    "user or trim to the first turn where they diverge.")
    lines += ["", "## Gaps to fill by hand", ""] + [f"- {g}" for g in gaps]
    lines += ["", "## Redaction", ""]
    if redactor is None:
        lines.append("Redaction was disabled (`--no-redact`). Do not commit these files unreviewed.")
    else:
        lines.append(f"Replaced {redactor.counts['email']} email(s) ({len(redactor.maps['email'])} distinct), "
                     f"{redactor.counts['phone']} phone number(s) and {redactor.counts['secret']} secret(s). "
                     "Names, addresses and free-text identifiers are not detected.")
    if dropped:
        lines += ["", "## Skipped", "", "| Conversation | Reason |", "|---|---|"]
        lines += [f"| `{key}` | {reason} |" for key, reason in dropped]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def convert(rows, group_by="session", generation_name=None, max_cases=None,
            redact=True, id_prefix="trace", source_prefix="langfuse"):
    cases, dropped, catalog = [], [], {}
    for key, items in group_conversations(rows, group_by).items():
        if max_cases and len(cases) >= max_cases:
            break
        conversation = normalize_conversation(items, generation_name)
        catalog.update(conversation["catalog"])
        short = key.split(":", 1)[-1][:12]
        case, reason = build_case(conversation, f"{id_prefix}-{len(cases) + 1:03d}-{short}", source_prefix)
        if case is None:
            dropped.append((key, reason))
        else:
            cases.append(case)
    redactor = Redactor() if redact else None
    if redactor:
        cases = redactor.apply(cases)
        dropped = [(k, redactor.text(r)) for k, r in dropped]
    return cases, dropped, catalog, redactor


def dump(document):
    if yaml is not None:
        return yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100)
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="saved observations: JSON list, {\"data\": [...]}, or JSONL")
    source.add_argument("--langfuse", action="store_true", help="read from the Langfuse public API")
    parser.add_argument("--trace", action="append", default=[], help="Langfuse trace ID (repeatable)")
    parser.add_argument("--session", action="append", default=[], help="Langfuse session ID (repeatable)")
    parser.add_argument("--since", help="ISO time; with --langfuse, take conversations starting after it")
    parser.add_argument("--until", help="ISO time; upper bound for --since")
    parser.add_argument("--output", required=True, help="cases file, e.g. evals/test_cases/from_traces.yaml")
    parser.add_argument("--summary", help="Markdown summary path (default: next to --output, .md)")
    parser.add_argument("--group-by", choices=["session", "trace"], default="session",
                        help="one case per session (multi-turn) or per trace (default: session)")
    parser.add_argument("--generation-name",
                        help="name of the agent's main generation (default: the one with the longest input)")
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--id-prefix", default="trace")
    parser.add_argument("--no-redact", action="store_true", help="keep emails, phone numbers and secrets")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)

    output = Path(args.output)
    summary_path = Path(args.summary) if args.summary else output.with_suffix(".md")
    for path in (output, summary_path):
        if path.exists() and not args.force:
            parser.error(f"{path} exists; pass --force to overwrite")

    if args.langfuse:
        if not (args.trace or args.session or args.since):
            parser.error("--langfuse needs --trace, --session or --since")
        client = LangfuseClient.from_env()
        rows = fetch_langfuse(client, args.trace, args.session, args.since, args.until, args.max_cases)
        origin = "Langfuse " + client.base
    else:
        rows = load_observations(args.input)
        origin = f"`{args.input}`"
    if not rows:
        print("no observations found", file=sys.stderr)
        return 1

    cases, dropped, catalog, redactor = convert(
        rows, args.group_by, args.generation_name, args.max_cases,
        redact=not args.no_redact, id_prefix=args.id_prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dump({"test_cases": cases}), encoding="utf-8")
    summary_path.write_text(summarize(cases, dropped, catalog, redactor, origin), encoding="utf-8")
    print(f"wrote {len(cases)} case(s) to {output}; skipped {len(dropped)}; summary: {summary_path}")
    return 0 if cases else 1


if __name__ == "__main__":
    sys.exit(main())
