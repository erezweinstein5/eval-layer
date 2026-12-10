# Cases from production traces

Read this when the agent already runs somewhere and records traces (Langfuse,
or an OTel GenAI span stream exported from one). `scripts/traces_to_cases.py`
turns recorded conversations into draft test cases with replay fixtures. It
complements [context-grounding.md](context-grounding.md): context gives you
what the agent *should* do, and traces give you the requests users *actually*
send and the tool results the world *actually* returns.

⚠️ A trace is an observation, not a contract. The recorded reply may be wrong.
Every generated case starts as a draft for review, never as an oracle.

## Run it

Offline, from a saved export (a JSON list, a `{"data": [...]}` page, or JSONL):

```bash
python scripts/traces_to_cases.py --input export.json \
  --output evals/test_cases/from_traces.yaml
```

Live, from Langfuse. Credentials come from the environment, the same variables
the Langfuse SDKs use:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-...  LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or LANGFUSE_HOST

python scripts/traces_to_cases.py --langfuse --session SESSION_ID \
  --output evals/test_cases/from_traces.yaml
python scripts/traces_to_cases.py --langfuse --since 2026-12-01T00:00:00Z \
  --max-cases 20 --output evals/test_cases/from_traces.yaml
```

| Flag | Purpose |
|---|---|
| `--input PATH` / `--langfuse` | saved export, or the Langfuse public API (read-only) |
| `--trace ID`, `--session ID` | pick conversations; repeatable |
| `--since`, `--until` | pick the first `--max-cases` conversations that start in a window |
| `--group-by session\|trace` | one case per session (default, multi-turn) or per trace |
| `--generation-name NAME` | the agent's main LLM call, when the longest-input heuristic picks wrong |
| `--max-cases N` | cap the number of cases (default 20) |
| `--no-redact` | keep emails, phone numbers and secrets (don't commit the result) |
| `--force` | overwrite existing output |

It writes the cases file and a Markdown summary beside it
(`from_traces.md`). Output is YAML when PyYAML is installed, otherwise JSON,
which YAML parsers also read. The script is stdlib-only and never writes to Langfuse.

The client uses `/api/public/v2/observations` (required on Langfuse v4
events-only deployments) and falls back to `/api/public/observations` on older
servers.

## What it reads

Traces come in two shapes. The script detects which one per trace.

| Shape | Where the conversation lives | Typical source |
|---|---|---|
| Message log | the agent's main `GENERATION` input: system, user, assistant tool calls, tool results | OpenAI wrappers, LangChain/LangGraph callbacks |
| Span stream | `TOOL` spans (input = arguments, output = result), user `EVENT`s, generation outputs | OTel GenAI instrumentation |

For a message log, the main generation is the one with the most input
messages. A router or classifier call alongside it has a shorter input and is
ignored. Pass `--generation-name` if that guess is wrong for your agent.

A session's traces are merged in time order. A stateful agent (each turn's
trace repeats the history) and a stateless one (each trace holds one turn) both
produce one ordered conversation. Tool definitions that LangChain's callback
logs as `role: tool` messages are read as the tool catalog, not as results.

## What a case looks like

```yaml
- id: trace-003-SRw6BoRP1g
  input: "I'm locked out of my laptop"            # first recorded user turn
  follow_up_inputs: ["dana.cohen", "482913"]      # later turns, same conversation
  expected_output: "Your account is unlocked..."  # the recorded final reply
  checks:
    - type: tool_called
      tool: unlock_account
      evidence: recorded
      review: pending
    - type: reply_mentions
      value: TKT-5154
      evidence: entailed
      review: pending
  fixtures:
    recorded_tool_results:                        # replay stubs, in call order
      - {turn: 1, tool: lookup_employee, arguments: {...}, result: {...}}
  metadata:
    difficulty: unrated
    category: from-trace                          # or negative-path
    source_ids: ["langfuse:session:SRw6BoRP1g", "langfuse:trace:..."]
    expected_output_evidence: recorded
    expected_output_status: "recorded baseline, not a reference: ..."
    scripted_user: true
    recorded_denials: []
    source: {trace_ids: [...], models: [...], usage: {...}, shape: message-log}
```

No `reference_scores` are generated. A grade belongs to a grading pass over
the exact output (see [interactive-calibration.md](interactive-calibration.md)).

## Evidence levels

Each expectation says how strongly the trace supports it.

| Level | Meaning | Generated for |
|---|---|---|
| `recorded` | observed verbatim in the trace | user turns, tool calls, the final reply |
| `entailed` | follows from recorded evidence | an ID a tool returned that the recorded reply quoted |

Nothing weaker is generated. Anything the trace cannot support goes in the
summary's gaps list for a person to write from the agent's contract:

- **Forbidden tools.** That a tool was not called once is not a rule.
- **Correct answers where the recorded one was wrong.** Rewrite `expected_output`
  and cite the authoritative source.
- **Denials that never happened.** See below.

## Recorded "no"s

A world you can't get a "no" from is a mirror. Cases where the world said no
are the most valuable ones to keep, so the script marks them
`category: negative-path` and lists each one in `metadata.recorded_denials`.

A tool result counts as a denial when it has:

- an `error` or `errors` field
- a false `ok`, `success`, `verified`, `allowed`, `eligible`, `found` or `valid`
- an empty result
- denial wording ("not found", "denied", "expired"...) in a `status`, `message`,
  `detail` or `reason` field, or in a plain-text result

⚠️ Record fields are not denials. `{"account": "locked"}` is state the tool
returned successfully. The agent may need to act on it, but the call was not refused.

The summary's coverage table lists every catalog tool with its recorded calls
and denials. A tool that was called but never refused gets a gap line. Author
its denial, empty or error case from the tool contract, not by editing a recorded result.

## Replaying fixtures

`fixtures.recorded_tool_results` holds every call in order, with turn,
arguments and result. A harness can stub tools from it, so the case runs
without the production backend:

```python
def make_replay_tools(case):
    queue = {}
    for call in case["fixtures"]["recorded_tool_results"]:
        queue.setdefault(call["tool"], []).append(call)

    def call_tool(name, arguments):
        recorded = queue.get(name) or []
        if not recorded:
            return {"error": f"no recorded result for {name}", "replay_miss": True}
        call = recorded.pop(0)
        if call["arguments"] != arguments:
            return {**call["result"], "replay_argument_mismatch": True} \
                if isinstance(call["result"], dict) else call["result"]
        return call["result"]

    return call_tool
```

⚠️ On a replay miss, report it. Don't invent a result. A changed agent that calls
a tool the recording never saw has left the recorded world, and the case can only
say so. An `entailed` check (for example, "the reply mentions TKT-5154") holds
only while the fixture returns that ID.

## Scripted users

A multi-turn case replays the recorded user's later turns as a script
(`scripted_user: true`). Those turns answered the *recorded* agent. When the agent
under test asks a different question, the next scripted turn may not fit.
Options, in order of fidelity:

1. Simulate the user from `input` plus a persona, and use the script only as an example.
2. Trim the case at the first turn where the replies diverge.
3. Keep the script and let the judge account for the mismatch (lowest fidelity).

## Redaction

Default on. Emails become `userN@example.invalid` and phone numbers become
`+1-555-01NN`. Each distinct value keeps one placeholder across the input,
arguments, results and checks, so replay stays consistent. API keys, Langfuse
keys, AWS access keys, GitHub and Slack tokens, JWTs and bearer tokens become
`[REDACTED_SECRET]`.

⚠️ Names, street addresses and free-text identifiers are **not** detected. Read
the cases before committing them, and keep raw exports out of the repository.

## Review checklist

The summary repeats this list:

1. Read each `expected_output`. Rewrite it where the recorded agent was wrong and cite the source.
2. Keep, edit or delete each `review: pending` check. Set `review: accepted` on the ones you keep.
3. Set `metadata.difficulty`.
4. Fill the listed gaps from the agent's contract, especially the missing "no"s.
5. Check the redaction.
6. Move accepted cases into `seed.yaml`, or load both files in the harness.
   Record the trace window and source in `evals/context.md`.
