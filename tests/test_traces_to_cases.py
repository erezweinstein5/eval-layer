"""Trace-to-case conversion. Synthetic observations only; Langfuse HTTP is faked."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError

from scripts import traces_to_cases as t2c


CATALOG = [{"role": "tool", "content": {"type": "function", "function": {
    "name": name, "description": name, "parameters": {"type": "object"}}}}
    for name in ("lookup_employee", "create_ticket", "list_my_tickets")]


def gen(trace, start, messages, output, name="agent", session="s-1", usage=None):
    return {"id": f"{trace}-{start}", "traceId": trace, "sessionId": session, "type": "GENERATION",
            "name": name, "startTime": f"2026-12-01T10:00:{start:02d}Z",
            "input": json.dumps(messages), "output": json.dumps(output),
            "providedModelName": "model-a", "usageDetails": usage or {"input": 10, "output": 2}}


SYSTEM = {"role": "system", "content": "You are the IT desk."}
U1 = {"role": "user", "content": "My laptop is broken. I'm dana@corp.example, call +1 415 555 2671."}
CALL1 = {"role": "assistant", "content": "", "tool_calls": [
    {"name": "lookup_employee", "args": {"email": "dana@corp.example"}, "id": "c1"}]}
RES1 = {"role": "tool", "tool_call_id": "c1", "name": "lookup_employee",
        "content": json.dumps({"found": True, "email": "dana@corp.example", "account": "locked"})}
A1 = {"role": "assistant", "content": "Found you. Should I open a ticket?"}
U2 = {"role": "user", "content": "Yes please."}
CALL2 = {"role": "assistant", "content": "", "tool_calls": [
    {"name": "create_ticket", "args": {"email": "dana@corp.example"}, "id": "c2"}]}
RES2 = {"role": "tool", "tool_call_id": "c2", "name": "create_ticket",
        "content": json.dumps({"ok": True, "ticket_id": "TKT-4821"})}
A2 = {"role": "assistant", "content": "Opened TKT-4821 for dana@corp.example."}


def stateful_session():
    """LangGraph-style: each turn's trace repeats the history; a classifier runs alongside."""
    return [
        gen("t1", 1, [{"role": "system", "content": "Classify."}, U1], {"role": "assistant", "content": "{}"},
            name="router"),
        gen("t1", 2, [SYSTEM, U1] + CATALOG, CALL1),
        gen("t1", 3, [SYSTEM, U1, CALL1, RES1] + CATALOG, A1),
        gen("t2", 10, [SYSTEM, U1, CALL1, RES1, A1, U2] + CATALOG, CALL2),
        gen("t2", 11, [SYSTEM, U1, CALL1, RES1, A1, U2, CALL2, RES2] + CATALOG, A2),
    ]


class NormalizeTests(unittest.TestCase):
    def test_stateful_session_merges_into_one_conversation(self):
        groups = t2c.group_conversations(stateful_session())
        self.assertEqual(list(groups), ["session:s-1"])
        conv = t2c.normalize_conversation(groups["session:s-1"])
        roles = [e["role"] for e in conv["events"]]
        self.assertEqual(roles, ["user", "tool_call", "assistant", "user", "tool_call", "assistant"])
        self.assertEqual(conv["trace_ids"], ["t1", "t2"])
        self.assertEqual(set(conv["catalog"]), {"lookup_employee", "create_ticket", "list_my_tickets"})
        self.assertEqual(conv["events"][4]["result"], {"ok": True, "ticket_id": "TKT-4821"})
        self.assertEqual(conv["usage"], {"input": 50, "output": 10})

    def test_stateless_traces_are_concatenated(self):
        rows = [gen("t1", 1, [SYSTEM, U1], A1), gen("t2", 5, [SYSTEM, U2], A2)]
        conv = t2c.normalize_conversation(rows)
        self.assertEqual([e.get("content") for e in conv["events"]],
                         [U1["content"], A1["content"], U2["content"], A2["content"]])

    def test_openai_format_with_string_arguments(self):
        messages = [SYSTEM, U1,
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "x", "type": "function",
                         "function": {"name": "lookup_employee", "arguments": "{\"email\": \"a@b.co\"}"}}]},
                    {"role": "tool", "tool_call_id": "x", "content": "{\"found\": false}"}]
        events, _ = t2c.normalize_messages(messages)
        self.assertEqual(events[1], {"role": "tool_call", "name": "lookup_employee",
                                     "arguments": {"email": "a@b.co"}, "result": {"found": False}})

    def test_span_stream_fallback(self):
        rows = [
            {"id": "1", "traceId": "t", "type": "EVENT", "name": "user-message",
             "startTime": "2026-12-01T10:00:01Z", "input": "Where is my order?"},
            {"id": "2", "traceId": "t", "type": "TOOL", "name": "get_order",
             "startTime": "2026-12-01T10:00:02Z", "input": "{\"id\": 7}", "output": "{\"error\": \"not found\"}"},
            {"id": "3", "traceId": "t", "type": "GENERATION", "name": "assistant-response",
             "startTime": "2026-12-01T10:00:03Z", "input": None, "output": "I can't find order 7."},
        ]
        conv = t2c.normalize_conversation(rows)
        self.assertEqual(conv["shape"], "span-stream")
        case, reason = t2c.build_case(conv, "c")
        self.assertIsNone(reason)
        self.assertEqual(case["metadata"]["category"], "negative-path")
        self.assertEqual(case["metadata"]["recorded_denials"][0]["tool"], "get_order")


class CaseTests(unittest.TestCase):
    def convert(self, rows=None, **kwargs):
        return t2c.convert(rows or stateful_session(), **kwargs)

    def test_case_shape_and_evidence(self):
        cases, dropped, catalog, _ = self.convert()
        self.assertEqual(dropped, [])
        case = cases[0]
        self.assertEqual(case["follow_up_inputs"], ["Yes please."])
        self.assertTrue(case["metadata"]["scripted_user"])
        self.assertEqual(case["metadata"]["expected_output_evidence"], "recorded")
        self.assertNotIn("reference_scores", case)
        checks = {(c["type"], c.get("tool") or c.get("value")): c for c in case["checks"]}
        self.assertEqual(checks[("tool_called", "lookup_employee")]["evidence"], "recorded")
        self.assertEqual(checks[("reply_mentions", "TKT-4821")]["evidence"], "entailed")
        self.assertTrue(all(c["review"] == "pending" for c in case["checks"]))
        self.assertEqual([c["turn"] for c in case["fixtures"]["recorded_tool_results"]], [1, 2])
        self.assertIn("langfuse:session:s-1", case["metadata"]["source_ids"])

    def test_record_state_is_not_a_denial(self):
        cases, *_ = self.convert()
        self.assertEqual(cases[0]["metadata"]["recorded_denials"], [])
        self.assertEqual(cases[0]["metadata"]["category"], "from-trace")

    def test_denial_signals(self):
        self.assertEqual(t2c._denial({"found": False}), "found: false")
        self.assertEqual(t2c._denial({"ok": False, "reason": "x"}), "ok: false")
        self.assertTrue(t2c._denial({"error": "permission denied"}).startswith("error"))
        self.assertIsNotNone(t2c._denial({"status": "denied"}))
        self.assertEqual(t2c._denial([]), "empty result")
        self.assertIsNotNone(t2c._denial("User not found"))
        self.assertIsNone(t2c._denial({"account": "locked", "found": True}))
        self.assertIsNone(t2c._denial([{"name": "failed builds"}]))

    def test_redaction_is_consistent_and_complete(self):
        cases, *_ , redactor = self.convert()
        text = json.dumps(cases)
        self.assertNotIn("dana@corp.example", text)
        self.assertNotIn("555 2671", text)
        self.assertEqual(text.count("user1@example.invalid"), 5)
        self.assertEqual(len(redactor.maps["email"]), 1)
        self.assertIn("TKT-4821", text)
        self.assertIn("2026-12-01T10:00:01Z", text)

    def test_secrets_redacted(self):
        r = t2c.Redactor()
        out = r.text("key sk-abcdefghijklmnop1234 and Authorization: Bearer abc.def.ghi1234567")
        self.assertNotIn("sk-abcdef", out)
        self.assertNotIn("abc.def.ghi", out)
        self.assertEqual(r.counts["secret"], 2)

    def test_no_redact_keeps_values(self):
        cases, *_ , redactor = self.convert(redact=False)
        self.assertIsNone(redactor)
        self.assertIn("dana@corp.example", json.dumps(cases))

    def test_conversations_without_user_or_action_are_skipped(self):
        rows = [gen("t9", 1, [SYSTEM], {"role": "assistant", "content": ""}, session=None)]
        cases, dropped, *_ = self.convert(rows)
        self.assertEqual(cases, [])
        self.assertEqual(dropped, [("t9", "no user turn")])

    def test_group_by_trace_and_max_cases(self):
        cases, *_ = self.convert(group_by="trace")
        self.assertEqual(len(cases), 2)
        cases, *_ = self.convert(group_by="trace", max_cases=1)
        self.assertEqual(len(cases), 1)

    def test_summary_lists_gaps(self):
        cases, dropped, catalog, redactor = self.convert()
        text = t2c.summarize(cases, dropped, catalog, redactor, "test")
        self.assertIn("Never called in these traces: `list_my_tickets`", text)
        self.assertIn("never refused or failed: `create_ticket`, `lookup_employee`", text)
        self.assertIn("scripted user", text)


class CliTests(unittest.TestCase):
    def test_writes_cases_and_summary_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "export.json")
            src.write_text(json.dumps({"data": stateful_session()}))
            out = Path(tmp, "evals", "from_traces.yaml")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(t2c.main(["--input", str(src), "--output", str(out)]), 0)
            loaded = (t2c.yaml.safe_load if t2c.yaml else json.loads)(out.read_text())
            self.assertEqual(len(loaded["test_cases"]), 1)
            self.assertTrue(out.with_suffix(".md").exists())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t2c.main(["--input", str(src), "--output", str(out)])

    def test_jsonl_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "export.jsonl")
            src.write_text("\n".join(json.dumps(r) for r in stateful_session()))
            self.assertEqual(len(t2c.load_observations(src)), 5)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class LangfuseClientTests(unittest.TestCase):
    def test_v2_pagination_follows_cursor(self):
        pages = [{"data": [{"id": "a"}], "meta": {"cursor": "next"}}, {"data": [{"id": "b"}], "meta": {}}]
        urls = []

        def opener(request, timeout):
            urls.append(request.full_url)
            self.assertTrue(request.headers["Authorization"].startswith("Basic "))
            return FakeResponse(json.dumps(pages[len(urls) - 1]).encode())

        client = t2c.LangfuseClient("https://lf.test/", "pk", "sk", opener=opener)
        self.assertEqual([r["id"] for r in client.observations(traceId="t")], ["a", "b"])
        self.assertIn("/api/public/v2/observations?traceId=t", urls[0])
        self.assertIn("cursor=next", urls[1])

    def test_falls_back_to_v1_on_404(self):
        calls = []

        def opener(request, timeout):
            calls.append(request.full_url)
            if "/v2/" in request.full_url:
                raise HTTPError(request.full_url, 404, "not found", {}, None)
            return FakeResponse(json.dumps({"data": [{"id": "a"}], "meta": {"totalPages": 1}}).encode())

        client = t2c.LangfuseClient("https://lf.test", "pk", "sk", opener=opener)
        self.assertEqual([r["id"] for r in client.observations(traceId="t")], ["a"])
        self.assertIn("/api/public/observations?traceId=t", calls[1])

    def test_fetch_by_window_dedupes_and_caps_conversations(self):
        class Client:
            def observations(self, fields=None, **filters):
                if "fromStartTime" in filters:
                    return iter([{"traceId": "t1", "sessionId": "s1"}, {"traceId": "t2", "sessionId": "s2"},
                                 {"traceId": "t3", "sessionId": "s3"}])
                return iter([{"id": filters["traceId"] + "-o", "traceId": filters["traceId"]}])

        rows = t2c.fetch_langfuse(Client(), since="2026-12-01", max_conversations=2)
        self.assertEqual([r["id"] for r in rows], ["t1-o", "t2-o"])


if __name__ == "__main__":
    unittest.main()
