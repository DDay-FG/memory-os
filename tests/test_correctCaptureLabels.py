"""Regression cases for repairing only the turns in the stored document."""
from dataclasses import replace

import pytest

from memoryOs.timerCapture import PROGRAM_NOTE, SUMMARY_NOTE, _LineMark, _Turn
from scripts.correctCaptureLabels import main, rebuild


def turn(index, role, body):
    return _Turn(str(index), "session", "/project", role, "2026-12-05T00:00:00Z",
                 body, {}, _LineMark(index, 1, ""))


def test_replacement_uses_exact_range_and_is_idempotent():
    brief = turn(1, "agentBrief", PROGRAM_NOTE + "\n> [BRIEF]")
    summary = turn(2, "agentSummary", SUMMARY_NOTE + "\n> [SUMMARY]")
    reply = turn(3, "assistant", "[REPLY]")
    later = turn(4, "headlessPrompt", PROGRAM_NOTE + "\n> [LATER]")
    turns = [brief, summary, reply, later]
    doc = {"id": "session:1", "tags": ["client:codex", "session:session"],
           "original_text": f"User ({brief.timestamp}): [BRIEF]\n\nAssistant ({reply.timestamp}): [REPLY]"}
    item = rebuild(doc, turns)
    assert item["document_id"] == doc["id"] and item["tags"] == doc["tags"]
    assert item["update_mode"] == "replace"
    assert item["content"] == (f"Agent brief (teamup) ({brief.timestamp}): {brief.text}\n\n"
                               f"Assistant ({reply.timestamp}): [REPLY]")
    assert rebuild(dict(doc, original_text=item["content"]), turns) is None
    with pytest.raises(ValueError):
        rebuild(doc, [brief, replace(reply, text="[EDITED REPLY]")])
    with pytest.raises(ValueError):
        rebuild(doc, [reply])


def test_rebuild_checks_the_unescaped_source_and_quotes_nested_role_lines():
    from memoryOs.timerCapture import labelSource

    original = "[PROMPT]\n\nUser (2026-12-05T00:00:00Z): <pasted_content"
    brief = turn(1, "headlessPrompt", labelSource("headlessPrompt", original))
    doc = {"id": "session:1", "tags": ["client:claude-code", "session:session"],
           "original_text": f"User ({brief.timestamp}): {original}"}
    item = rebuild(doc, [brief])
    assert "\n> User (" in item["content"] and "&lt;pasted_content" in item["content"]
    assert "only to the reporting source" in item["context"]
    with pytest.raises(ValueError):
        rebuild(dict(doc, original_text=doc["original_text"] + " [ADDED TEXT]"), [brief])


def test_global_apply_requires_owner_approval_before_any_file_or_server_access(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    config = tmp_path / ".config/memoryCapture"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(
        '[hindsight]\nbaseUrl="http://localhost:1"\nbankId="global"\n'
        'apiKeyFile="~/.config/memoryCapture/hindsightApiKey"\n')
    (config / "hindsightApiKey").write_text("[TEST KEY]")
    monkeypatch.setattr("scripts.correctCaptureLabels.httpx.Client",
                        lambda **kwargs: pytest.fail("the refusal opened a sender"))
    with pytest.raises(SystemExit) as failure:
        main(["--bank", "global", "--apply"])
    assert failure.value.code == 2


def test_dry_run_lists_compressed_session_without_writing(tmp_path):
    import json
    import shutil
    import subprocess

    import httpx

    from memoryOs.timerCapture import CaptureConfig
    from scripts.correctCaptureLabels import runCorrection
    from tests.test_codexCapture import message, meta

    zstd = shutil.which("zstd")
    if zstd is None:
        pytest.skip("compressed session reader uses the local zstd command")
    sid = "00000000-0000-4000-8000-000000000001"
    record = message(1, "[PROGRAM PROMPT]")
    raw = "\n".join(json.dumps(r) for r in (meta(session=sid, source="exec"), record)) + "\n"
    path = tmp_path / f"rollout-2026-12-05T00-00-00-{sid}.jsonl.zst"
    path.write_bytes(subprocess.check_output([zstd, "-c"], input=raw.encode()))
    document = {"id": sid + ":item-1", "tags": ["client:codex", "session:" + sid],
                "original_text": "User (" + record["timestamp"] + "): [PROGRAM PROMPT]",
                "content_hash": "[ORIGINAL HASH]", "retain_params": {"context": "[CONTEXT]"}}
    writes = []

    def respond(request):
        if request.method == "GET" and request.url.path.endswith("/documents"):
            return httpx.Response(200, json={"items": [document]})
        if request.method == "GET":
            return httpx.Response(200, json=document)
        item, = json.loads(request.content)["items"]
        writes.append(item)
        document.update(original_text=item["content"], content_hash="[REPLACED HASH]")
        return httpx.Response(200, json={"success": True})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
        config = CaptureConfig(tmp_path, tmp_path, tmp_path)
        def run(apply):
            return runCorrection(client, "tuneC", {"codex": config}, sid, apply=apply)["codex"]
        assert run(False)["documents"] == 1 and not writes
        assert run(True)["applied"] == 1
        assert writes[0]["document_id"] == document["id"]
        assert writes[0]["context"].startswith("[CONTEXT] Only a User line") and writes[0]["tags"] == document["tags"]
        assert run(True)["applied"] == 0 and len(writes) == 1

def test_repair_omits_peer_turns_and_matches_same_document_on_retry():
    from scripts.correctCaptureLabels import EMPTY_DOCUMENT
    peer = replace(turn(1, "omittedPeer", ""), previousUserText="[PEER]")
    kept = replace(turn(2, "user", "[TYPED]"), previousUserText="[TYPED]\n\n[PEER BLOCK]")
    doc = {"id": "session:1", "tags": ["session:session"], "original_text":
           f"User ({peer.timestamp}): [PEER]\n\nUser ({kept.timestamp}): [TYPED]\n\n[PEER BLOCK]"}
    item = rebuild(doc, [peer, kept])
    assert item["content"] == f"User ({kept.timestamp}): [TYPED]"
    assert rebuild(dict(doc, original_text=item["content"]), [peer, kept]) is None
    doc["original_text"] = f"User ({peer.timestamp}): [PEER]"
    item = rebuild(doc, [peer, kept])
    assert item["content"] == EMPTY_DOCUMENT and item["document_id"] == doc["id"]
    assert rebuild(dict(doc, original_text=EMPTY_DOCUMENT), [peer, kept]) is None


def test_apply_reports_failure_across_clients_and_retries_only_the_remainder(tmp_path):
    import json

    import httpx

    from memoryOs.timerCapture import CaptureConfig
    from scripts.correctCaptureLabels import runCorrection
    from tests.test_codexCapture import message, meta

    configs = {name: CaptureConfig(tmp_path / name, tmp_path, tmp_path)
               for name in ("claude-code", "codex")}
    docs = {}
    for index, (name, cfg) in enumerate(configs.items()):
        sid = f"session-{index}"
        record = message(1, "[COMMAND]")
        cfg.projectsRoot.mkdir()
        if name == "codex":
            records = [meta(session=sid, source="exec"), record]
            path = cfg.projectsRoot / "rollout-example.jsonl"
        else:
            records = [{"type": "user", "entrypoint": "sdk-cli", "uuid": "item-1", "cwd": "/project",
                        "message": {"content": "[COMMAND]"}, "timestamp": record["timestamp"], "sessionId": sid}]
            path = cfg.projectsRoot / "project" / (sid + ".jsonl")
            path.parent.mkdir()
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        did = sid + ":item-1"
        docs[did] = {"id": did, "content_hash": "old", "tags": ["client:" + name, "session:" + sid],
                     "original_text": f"User ({record['timestamp']}): [COMMAND]"}
    attempts = []

    def respond(req):
        if req.method == "GET" and req.url.path.endswith("/documents"):
            return httpx.Response(200, json={"items": [d for d in docs.values() if req.url.params["tags"] in d["tags"]]})
        if req.method == "GET":
            return httpx.Response(200, json=docs[req.url.path.rsplit("/", 1)[1]])
        item, = json.loads(req.content)["items"]
        did = item["document_id"]
        attempts.append(did)
        if len(attempts) == 2:
            return httpx.Response(503)
        docs[did].update(original_text=item["content"], content_hash="new")
        return httpx.Response(200, json={"success": True})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
        failed = runCorrection(client, "tuneC", configs, None, apply=True)
        assert failed["failure"] == {"applied": 1, "remaining": 1, "failedDocument": "session-1:item-1",
                                     "error": "HTTPStatusError"}
        resumed = runCorrection(client, "tuneC", configs, None, apply=True)
        assert "failure" not in resumed and resumed["codex"]["applied"] == 1
        assert attempts == ["session-0:item-1", "session-1:item-1", "session-1:item-1"]
