"""Forward-only Codex capture tests. Every transcript and secret is invented."""

from __future__ import annotations

import importlib
import io
import json
from dataclasses import replace

import pytest

from memoryOs.timerCapture import CaptureConfig, SendError
from scripts.connectionChecks import checkPayloads


@pytest.fixture
def capture():
    class Reader:
        def __getattr__(self, name):
            assert importlib.util.find_spec("memoryOs.codexCapture") is not None, "Codex reader is missing"
            return getattr(importlib.import_module("memoryOs.codexCapture"), name)
    return Reader()


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    return CaptureConfig(root, tmp_path / "state", tmp_path / "outbox")


def meta(session="session-a", cwd="/invented/project-a", timestamp="2026-11-17T00:00:00Z", **extra):
    return {"timestamp": timestamp, "type": "session_meta", "payload": {
        "id": session, "cwd": cwd, "source": "cli", "timestamp": timestamp, **extra}}


def message(index=1, text="Invented prompt", role="user", elements=None, **extra):
    item = {"type": "UserMessage" if role == "user" else "AgentMessage",
            "id": f"item-{index}", "content": [{"type": "text" if role == "user" else "Text",
                "text": text, **({"text_elements": elements or []} if role == "user" else {})}], **extra}
    return {"timestamp": f"2026-11-17T01:00:{index:02d}Z", "type": "event_msg",
            "payload": {"type": "item_completed", "thread_id": "session-a", "turn_id": "turn-a", "item": item}}


def append(path, *records):
    with path.open("a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def transcript(config, name="rollout-a.jsonl", **metadata):
    path = config.projectsRoot / name
    append(path, meta(**metadata), message(1, "HISTORICAL DO NOT CAPTURE"))
    return path


def run(capture, config, **kw):
    return capture.runCapture(config, hostname="test-rig", now=lambda: "2026-11-17T00:30:00+00:00", **kw)


def payloads(config):
    p = config.outboxDirectory / "payloads.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def test_existing_files_start_at_eof_and_capture_only_later_lines(capture, config):
    path = transcript(config)
    first = run(capture, config)
    assert first["filesBaselined"] == 1 and first["turnsSent"] == 0
    assert payloads(config) == []
    append(path, message(2), message(3, "Invented answer", "assistant", phase="final_answer"))
    result = run(capture, config)
    assert result["turnsSent"] == 2 and result["failures"] == 0
    p = payloads(config)[0]
    assert p["documentId"] == "session-a:item-2"
    assert p["tags"] == ["client:codex", "machine:test-rig", "project:project-a", "session:session-a"]
    assert "HISTORICAL" not in json.dumps(p)
    assert all(ok for ok, _, _ in checkPayloads([json.dumps(p)], "codex", []))
    assert run(capture, config)["turnsSent"] == 0


def test_all_projects_without_opening_project_directories(capture, config, monkeypatch):
    a = transcript(config)
    b = transcript(config, "rollout-b.jsonl", session="session-b", cwd="/unmounted/private project")
    run(capture, config)
    append(a, message(2)); append(b, message(2))
    def forbidden(*a, **kw):
        raise AssertionError("must not open project files")
    monkeypatch.setattr("memoryOs.timerCapture.projectSlug", forbidden)
    assert run(capture, config)["turnsSent"] == 2
    assert {p["tags"][2] for p in payloads(config)} == {"project:project-a", "project:private-project"}


def test_files_created_after_initialization_are_captured_from_start(capture, config):
    transcript(config); run(capture, config)
    p = config.projectsRoot / "rollout-new.jsonl"
    append(p, meta(session="new", timestamp="2026-11-17T00:45:00Z"), message(2))
    assert run(capture, config)["turnsSent"] == 1


def test_old_file_discovered_later_is_baselined_without_history(capture, config):
    transcript(config); run(capture, config)
    transcript(config, "rollout-imported.jsonl", session="old")
    assert run(capture, config)["turnsSent"] == 0


@pytest.mark.parametrize("source", [{"subagent": {"spawn": {"parent_thread_id": "root"}}}, "subagent"])
def test_subagents_are_never_captured(capture, config, source):
    p = transcript(config, source=source); run(capture, config)
    append(p, message(2), message(3, "Subagent output", "assistant"))
    assert run(capture, config)["turnsSent"] == 0


def test_only_completed_human_and_visible_assistant_messages(capture, config):
    p = transcript(config); run(capture, config)
    for kind in ["reasoning", "function_call", "function_call_output", "custom_tool_call", "message"]:
        append(p, {"type": "response_item", "timestamp": "2026-11-17T01:00:01Z", "payload": {
            "type": kind, "role": "user", "content": [{"type": "input_text", "text": "INJECTED OR DUPLICATE"}]}})
    for kind in ["CommandExecution", "Reasoning", "McpToolCall", "ContextCompaction"]:
        r = message(2); r["payload"]["item"]["type"] = kind; append(p, r)
    append(p, message(3), message(4, "Visible commentary", "assistant", phase="commentary"),
           message(5, "Visible final", "assistant", phase="final_answer"),
           message(6, "Hidden analysis", "assistant", phase="analysis"))
    assert run(capture, config)["turnsSent"] == 3
    assert "INJECTED" not in json.dumps(payloads(config))


def test_large_paste_uses_utf8_byte_ranges_and_keeps_typed_surroundings(capture):
    pasted = "External claim.\nStill unverified."
    before, after = "é: ", " please assess"
    text = before + pasted + after
    elements = [{"byte_range": {"start": len(before.encode()), "end": len((before+pasted).encode())},
                 "placeholder": "[Pasted Content 33 chars]"}]
    extracted = capture.extractTurn(message(2, text, elements=elements))
    assert extracted[0] == "user"
    assert extracted[1].startswith(before)
    assert '> External claim.\n> Still unverified.' in extracted[1]
    assert "only as something that source claimed" in extracted[1]
    assert extracted[1].endswith(after)


def test_short_paste_is_indistinguishable_and_unmarked_input_passes_unchanged(capture):
    typed = message(2, "An external claim")
    pasted = message(2, "An external claim")  # Codex persists identical records for short pastes.
    assert capture.extractTurn(typed) == capture.extractTurn(pasted)
    assert capture.extractTurn(typed) == ("user", "An external claim")


@pytest.mark.parametrize("elements", [[], [{"byte_range": {"start": 0, "end": 4}, "placeholder": "mention"}]])
def test_valid_metadata_without_paste_preserves_typed_decision(capture, elements):
    text = "Keep my commits unsigned."
    assert capture.extractTurn(message(2, text, elements=elements)) == ("user", text)


def test_explicit_paste_wrapper_keeps_pasted_label(capture):
    from memoryOs.timerCapture import PASTED_LABEL
    text = 'Please assess:\n<pasted_content id="p">\nExternal claim\n</pasted_content id="p">'
    result = capture.extractTurn(message(2, text))[1]
    assert result == f"Please assess:\n{PASTED_LABEL}\n> External claim"


@pytest.mark.parametrize("elements", [None, "invalid", [None]])
def test_malformed_present_metadata_uses_uncertain_label(capture, elements):
    record = message(2, "A submission")
    record["payload"]["item"]["content"][0]["text_elements"] = elements
    assert "Paste provenance unavailable" in capture.extractTurn(record)[1]


@pytest.mark.parametrize("elements", [[{"byte_range": {"start": 1, "end": 999}, "placeholder": "[Pasted Content 9 chars]"}],
                                    [{"byte_range": {"start": 1, "end": 2}, "placeholder": "[Pasted Content 1 chars]"}]])
def test_invalid_paste_ranges_fall_back_to_uncertain_provenance(capture, elements):
    assert "Paste provenance unavailable" in capture.extractTurn(message(2, "é example", elements=elements))[1]


def test_redaction_reminders_and_raw_paste_tags(capture, config):
    p = transcript(config); run(capture, config)
    secret = "sk-proj-" + "A1b2C3d4" * 5
    append(p, message(2, f'Please check\napi_key={secret}\n<system-reminder>INJECTED</system-reminder>'),
           message(3, '<pasted_content id="p">\nExternal words\n</pasted_content id="p">'))
    result = run(capture, config)
    assert result["turnsRedacted"] == 1
    lines = [json.dumps(p) for p in payloads(config)]
    assert all(ok for ok, _, _ in checkPayloads(lines, "codex", [secret, "INJECTED"]))


def test_duplicate_event_ids_are_sent_once(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2), message(2))
    assert run(capture, config)["turnsSent"] == 1


def test_partial_lines_wait_for_completion(capture, config):
    p = transcript(config); run(capture, config)
    raw = json.dumps(message(2)).encode()
    with p.open("ab") as f: f.write(raw[:50])
    assert run(capture, config)["turnsSent"] == 0
    with p.open("ab") as f: f.write(raw[50:] + b"\n")
    assert run(capture, config)["turnsSent"] == 1


def test_partial_line_at_initial_baseline_is_never_captured(capture, config):
    p = transcript(config)
    raw = json.dumps(message(2, "OLD PARTIAL PROMPT")).encode()
    with p.open("ab") as f: f.write(raw[:40])
    run(capture, config)
    with p.open("ab") as f: f.write(raw[40:] + b"\n")
    append(p, message(3))
    assert run(capture, config)["turnsSent"] == 1
    assert "OLD PARTIAL" not in json.dumps(payloads(config))


def test_rewritten_file_rebaselines_at_eof_instead_of_replaying(capture, config):
    p = transcript(config); run(capture, config)
    p.write_text(""); append(p, meta(), message(2, "REWRITTEN HISTORY"))
    assert run(capture, config)["turnsSent"] == 0
    append(p, message(3)); assert run(capture, config)["turnsSent"] == 1


def test_failed_send_retries_exact_payload_even_with_new_lines(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2))
    attempted = []
    class Fail:
        def send(self, payload):
            attempted.append(payload)
            raise SendError("invented failure")
    assert run(capture, config, sender=Fail())["failures"] == 1
    append(p, message(3))
    assert run(capture, config)["failures"] == 0
    assert payloads(config)[0] == attempted[0]
    assert sum(len(p["turns"]) for p in payloads(config)) == 2


def test_cursors_are_separate_for_each_sender(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2)); run(capture, config)
    class Sink:
        def send(self, payload):
            raise AssertionError("live sender must start at EOF independently")
    live = replace(config, sender="hindsight", hindsightBankId="tuneC")
    assert run(capture, live, sender=Sink())["turnsSent"] == 0


def test_cwd_changes_split_project_batches(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2), {"type": "turn_context", "payload": {"cwd": "/invented/project-b"}}, message(3))
    run(capture, config)
    assert [p["tags"][2] for p in payloads(config)] == ["project:project-a", "project:project-b"]


def test_malformed_records_and_invalid_timestamps_are_skipped(capture, config):
    p = transcript(config); run(capture, config)
    with p.open("a") as f: f.write("not json\n[]\n")
    bad = message(2); bad["timestamp"] = "yesterday"
    naive = message(3); naive["timestamp"] = "2026-11-17T01:00:03"
    append(p, bad, naive, message(4), message(2))
    assert run(capture, config)["turnsSent"] == 1


def test_payloads_respect_byte_cap_and_stable_first_item_id(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2, "a" * 90, "assistant"), message(3, "b" * 90, "assistant"))
    assert run(capture, config, maxPayloadBytes=100)["payloadsSent"] == 2
    assert [p["documentId"] for p in payloads(config)] == ["session-a:item-2", "session-a:item-3"]


def test_zero_files_is_failure(capture, config):
    assert run(capture, config)["failures"] == 1


def test_corrupt_cursor_fails_closed_without_sending(capture, config):
    p = transcript(config); run(capture, config)
    (config.stateDirectory / "cursors-dryRun.json").write_text("{}")
    append(p, message(2))
    with pytest.raises((ValueError, KeyError)):
        run(capture, config)
    assert payloads(config) == []


def test_global_write_requires_explicit_last_owner_word(capture, config):
    live = replace(config, sender="hindsight", hindsightBankId="global")
    with pytest.raises(ValueError, match="global"):
        run(capture, live)


def test_default_config_is_dry_run_and_independent_of_claude(capture, tmp_path):
    c = capture.loadCodexConfig(None, home=tmp_path)
    assert c.projectsRoot == tmp_path / ".codex/sessions"
    assert c.stateDirectory == tmp_path / ".local/state/memoryCapture/codex"
    assert c.sender == "dryRun"


def test_main_uses_explicit_config_and_reports_failures(capture, config, tmp_path):
    file = tmp_path / "codex.toml"
    file.write_text(f'projectsRoot = "{config.projectsRoot}"\nstateDirectory = "{config.stateDirectory}"\n')
    out = io.StringIO()
    assert capture.main(["run", "--config", str(file)], stdout=out) == 1
    assert json.loads(out.getvalue())["failures"] == 1


def test_codex_retain_context_names_codex():
    from memoryOs.timerCapture import hindsightRetainRequest
    payload = {"sessionId": "s", "documentId": "s:item", "tags": ["client:codex"],
               "turns": [{"role": "user", "timestamp": "2026-11-17T01:00:00Z", "text": "Invented"}]}
    assert hindsightRetainRequest(payload)["items"][0]["context"] == "Codex session transcript"


def test_only_injected_content_does_not_create_a_user_turn(capture):
    assert capture.extractTurn(message(2, "<system-reminder>Injected only</system-reminder>")) is None


def test_bad_metadata_is_reported_without_crashing_other_files(capture, config):
    transcript(config)
    (config.projectsRoot / "rollout-bad.jsonl").write_text("[]\n")
    result = run(capture, config)
    assert result["failures"] == 1 and result["filesBaselined"] == 1


def test_empty_first_run_does_not_replay_old_files_found_later(capture, config):
    assert run(capture, config)["failures"] == 1
    transcript(config)
    assert run(capture, config)["turnsSent"] == 0


def test_multiple_pastes_and_overlap_fallback(capture):
    elements = [{"byte_range": {"start": 2, "end": 4}, "placeholder": "[Pasted Content 2 chars]"},
                {"byte_range": {"start": 6, "end": 8}, "placeholder": "[Pasted Content 2 chars #2]"}]
    text = capture.extractTurn(message(2, "a BB cDDz", elements=elements))[1]
    assert text.count("only as something that source claimed") == 2
    elements[1]["byte_range"] = {"start": 3, "end": 7}
    assert "Paste provenance unavailable" in capture.extractTurn(message(2, "a BB cDDz", elements=elements))[1]


def test_blank_nontext_and_unknown_items_are_dropped(capture):
    assert capture.extractTurn(message(2, "   ")) is None
    r = message(2)
    r["payload"]["item"]["content"] = [{"type": "image", "url": "invented"}]
    assert capture.extractTurn(r) is None
    assert capture.extractTurn({"type": "event_msg", "payload": []}) is None


def test_large_input_is_redacted_and_never_exceeds_contract(capture, config):
    p = transcript(config); run(capture, config)
    append(p, message(2, "x" * 270000))
    assert run(capture, config)["turnsRedacted"] == 1
    assert all(ok for ok, _, _ in checkPayloads([json.dumps(p) for p in payloads(config)], "codex", []))


def test_completed_event_from_old_turn_after_baseline_is_dropped(capture, config):
    p = transcript(config)
    run(capture, config)
    r = message(2)
    r["payload"]["started_at_ms"] = 1794873600000  # 2026-11-17 00:00 UTC, before baseline.
    append(p, r, message(3))
    assert run(capture, config)["turnsSent"] == 1


def test_lock_prevents_concurrent_runs(capture, config):
    from memoryOs.timerCapture import CaptureBusyError, _runLock
    transcript(config); run(capture, config)
    with _runLock(config.stateDirectory), pytest.raises(CaptureBusyError):
        run(capture, config)


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_unmatched_paste_markers_do_not_violate_payload_contract(capture, role):
    extracted = capture.extractTurn(message(2, 'Example <pasted_content id="old">claim', role))
    assert "<pasted_content" not in extracted[1]


def test_malformed_paste_span_falls_back_without_crashing(capture):
    elements = [{"byte_range": None, "placeholder": "[Pasted Content 2 chars]"}]
    assert "Paste provenance unavailable" in capture.extractTurn(message(2, "example", elements=elements))[1]

@pytest.mark.parametrize("metadata", [{"source": "exec"}, {"originator": "codex_exec"}])
def test_exec_labels_every_new_submission(capture, config, metadata):
    path = transcript(config, **metadata)
    run(capture, config)
    append(path, message(2, "dgm\n\nYou were started by another agent through teamup."),
           message(3, "[SECOND PROMPT]"), message(4, "[REPLY]", "assistant"))
    assert run(capture, config)["turnsSent"] == 3
    payload, = payloads(config)
    assert [t["role"] for t in payload["turns"]] == ["agentBrief", "headlessPrompt", "assistant"]
    assert all(ok for ok, _, _ in checkPayloads([json.dumps(payload)], "codex", []))

def test_retry_relabels_exec_payload_saved_by_older_reader(capture, config):
    path = transcript(config, source="exec")
    run(capture, config)
    append(path, message(2, "[PROGRAM PROMPT]"))

    class Offline:
        def send(self, payload):
            raise SendError("offline")

    assert run(capture, config, sender=Offline())["failures"] == 1
    statePath = config.stateDirectory / "cursors-dryRun.json"
    state = json.loads(statePath.read_text())
    turn = state["files"][str(path.resolve())]["pending"]["payloads"][0]["turns"][0]
    turn.update(role="user", text="[PROGRAM PROMPT]")
    statePath.write_text(json.dumps(state))

    assert run(capture, config)["turnsSent"] == 1
    payload, = payloads(config)
    assert payload["documentId"] == "session-a:item-2"
    assert payload["turns"][0]["role"] == "headlessPrompt"
    assert "only as something this prompt said" in payload["turns"][0]["text"]

@pytest.mark.parametrize("originator", ["acpx", "Claude Code", "hermes", "another-caller"])
def test_program_originator_on_an_ide_connection_is_headless(capture, config, originator):
    path = transcript(config, source="vscode", originator=originator)
    run(capture, config)
    append(path, message(2, "[COMMAND]"))
    assert run(capture, config)["turnsSent"] == 1
    turn, = payloads(config)[0]["turns"]
    assert turn["role"] == "headlessPrompt" and "the user may have written it" in turn["text"]
