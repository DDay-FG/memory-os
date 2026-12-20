"""Tests for the encrypted capture spool (owner decision 2026-09-02, spool=yes).

A turn the gateway could not accept (host unreachable, journal unavailable)
waits in an encrypted local journal and is replayed later. Tests use a
static key and temporary paths; no Keychain, service, or process is touched.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memoryOs.encryptedJournal import DEFAULT_JOURNAL_KEY_ID, KeyUnavailableError


class _StaticKeyProvider:
    def __init__(self, key: bytes | None = None) -> None:
        self._key = key or bytes(range(32))

    def getKey(self) -> bytes:
        return self._key


def _turn(index: int = 1) -> dict[str, str]:
    return {
        "turnId": f"claude-code:spool-test:{index:04d}",
        "sessionId": "spool-test",
        "project": "memoryOs",
        "agentPeer": "claude-code",
        "userText": f"user text {index}",
        "assistantText": f"assistant text {index}",
        "completedAt": "2026-09-02T07:00:00+00:00",
    }


def _spool(root: Path):
    from memoryOs.captureSpool import CaptureSpool

    return CaptureSpool(
        path=root / "spool" / "captureSpool.jsonl",
        headStorePath=root / "state" / "captureSpool.head.json",
        keyProvider=_StaticKeyProvider(),
    )


class SpoolStoreTests(unittest.TestCase):
    def test_peer_messages_are_removed_at_enqueue_and_on_legacy_replay(self):
        from memoryOs.captureSpool import replaySpool
        with tempfile.TemporaryDirectory() as directory:
            spool = _spool(Path(directory).resolve())
            peer = _turn(1) | {"userText": "<cross-session-message>[PEER]</cross-session-message>"}
            mixed = _turn(2) | {"userText": "[TYPED]<teammate-message>[PEER]</teammate-message>"}
            self.assertIsNone(spool.enqueue(peer))
            spool.enqueue(mixed)
            clean, = spool.pending()
            self.assertEqual(clean.turn["userText"], "[TYPED]")
            spool.remove(clean.recordId)
            for turn in (peer, mixed):
                spool._journal.append({"kind": "capturedTurn", "turn": turn})
            delivered = []
            def send(turn):
                delivered.append(turn)
                return {"status": "stored"}
            result = replaySpool(spool, send)
            self.assertEqual(delivered, [clean.turn])
            self.assertEqual((result["replayed"], result["remaining"]), (1, 0))

    def test_enqueue_pending_and_remove_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            first = spool.enqueue(_turn(1))
            second = spool.enqueue(_turn(2))

            pending = spool.pending()
            self.assertEqual([entry.recordId for entry in pending], [first, second])
            self.assertEqual(pending[0].turn, _turn(1))
            self.assertEqual(spool.count(), 2)

            self.assertTrue(spool.remove(first))
            self.assertEqual(
                [entry.turn["turnId"] for entry in spool.pending()],
                [_turn(2)["turnId"]],
            )
            self.assertFalse(spool.remove(first))

    def test_spooled_text_is_encrypted_at_rest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(7))
            raw = (root / "spool" / "captureSpool.jsonl").read_bytes()
            self.assertNotIn(b"user text 7", raw)
            self.assertNotIn(b"assistant text 7", raw)
            self.assertEqual((root / "spool").stat().st_mode & 0o777, 0o700)

    def test_rejects_turns_that_the_gateway_would_reject(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for bad in (
                {},
                {**_turn(1), "extra": "field"},
                {**_turn(1), "agentPeer": "stranger"},
                {**_turn(1), "completedAt": "yesterday"},
                "not a mapping",
            ):
                with (
                    self.subTest(bad=type(bad).__name__),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    spool.enqueue(bad)  # type: ignore[arg-type]
            self.assertEqual(spool.count(), 0)

    def test_pending_is_bounded_and_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 8):
                spool.enqueue(_turn(index))
            self.assertEqual(
                [e.turn["turnId"][-4:] for e in spool.pending(limit=3)],
                ["0001", "0002", "0003"],
            )
            self.assertEqual(spool.count(), 7)

    def test_key_failure_is_content_free(self) -> None:
        from memoryOs.captureSpool import CaptureSpool

        class _Broken:
            def getKey(self) -> bytes:
                raise KeyUnavailableError("key is unavailable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = CaptureSpool(
                path=root / "spool" / "captureSpool.jsonl",
                headStorePath=root / "state" / "captureSpool.head.json",
                keyProvider=_Broken(),
            )
            with self.assertRaises(KeyUnavailableError) as raised:
                spool.enqueue(_turn(1))
            self.assertNotIn("user text", str(raised.exception))


class ReplayTests(unittest.TestCase):
    def test_replay_delivers_in_order_and_removes_accepted_turns(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 4):
                spool.enqueue(_turn(index))
            delivered: list[str] = []

            def deliver(turn):
                delivered.append(turn["turnId"])
                return {"status": "stored", "turnKey": "turn:" + "0" * 64}

            counts = replaySpool(spool, deliver, limit=10)

            self.assertEqual(delivered, [_turn(i)["turnId"] for i in (1, 2, 3)])
            self.assertEqual(
                counts, {"replayed": 3, "alreadyHeld": 0, "kept": 0, "remaining": 0}
            )
            self.assertEqual(spool.count(), 0)

    def test_replay_stops_at_the_first_failure_and_keeps_the_rest(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 4):
                spool.enqueue(_turn(index))
            calls: list[str] = []

            def deliver(turn):
                calls.append(turn["turnId"])
                if len(calls) == 2:
                    return {"status": "capture_failed", "error": "journal_unavailable"}
                return {"status": "stored"}

            counts = replaySpool(spool, deliver, limit=10)

            self.assertEqual(len(calls), 2)
            self.assertEqual(
                counts, {"replayed": 1, "alreadyHeld": 0, "kept": 2, "remaining": 2}
            )
            self.assertEqual(spool.count(), 2)

    def test_replay_treats_terminal_rejections_as_done(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))
            spool.enqueue(_turn(2))
            outcomes = iter(
                [
                    {"status": "quarantined"},
                    {"status": "error", "error": "request_rejected"},
                ]
            )
            counts = replaySpool(spool, lambda turn: next(outcomes), limit=10)
            self.assertEqual(
                counts, {"replayed": 2, "alreadyHeld": 0, "kept": 0, "remaining": 0}
            )
            self.assertEqual(spool.count(), 0)

    def test_replay_survives_a_raising_deliverer(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))

            def deliver(turn):
                raise OSError("host unreachable")

            counts = replaySpool(spool, deliver, limit=10)
            self.assertEqual(
                counts, {"replayed": 0, "alreadyHeld": 0, "kept": 1, "remaining": 1}
            )

    def test_replay_honours_the_limit(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 6):
                spool.enqueue(_turn(index))
            counts = replaySpool(spool, lambda turn: {"status": "stored"}, limit=2)
            self.assertEqual(
                counts, {"replayed": 2, "alreadyHeld": 0, "kept": 0, "remaining": 3}
            )

    def test_a_turn_the_host_already_holds_never_blocks_the_line(self) -> None:
        # 2026-09-17: a second capture of one exchange (same turn id, later
        # completedAt) is refused by the host's receipt store for good. The host
        # answers with an error and no receipt, which looks like an unreachable
        # host, so the entry sat at the head of the spool and 238 turns waited
        # behind it.
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 5):
                spool.enqueue(_turn(index))
            asked: list[str] = []

            def deliver(turn):
                return None if turn["turnId"].endswith("0002") else {"status": "stored"}

            def heldElsewhere(turn):
                asked.append(turn["turnId"])
                return True

            counts = replaySpool(spool, deliver, limit=10, heldElsewhere=heldElsewhere)
            self.assertEqual(
                counts, {"replayed": 3, "alreadyHeld": 1, "kept": 0, "remaining": 0}
            )
            self.assertEqual(asked, [_turn(2)["turnId"]], "asked only on a failure")

    def test_a_turn_the_host_does_not_hold_still_stops_the_replay(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            for index in range(1, 4):
                spool.enqueue(_turn(index))
            for answer in (False, None, "yes", 1):
                with self.subTest(answer=answer):
                    counts = replaySpool(
                        spool,
                        lambda turn: None,
                        limit=10,
                        heldElsewhere=lambda turn, answer=answer: answer,
                    )
                    self.assertEqual(
                        counts,
                        {"replayed": 0, "alreadyHeld": 0, "kept": 3, "remaining": 3},
                    )

    def test_a_raising_lookup_keeps_the_turn(self) -> None:
        from memoryOs.captureSpool import replaySpool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))

            def heldElsewhere(turn):
                raise OSError("host unreachable")

            counts = replaySpool(
                spool, lambda turn: None, limit=10, heldElsewhere=heldElsewhere
            )
            self.assertEqual(
                counts, {"replayed": 0, "alreadyHeld": 0, "kept": 1, "remaining": 1}
            )


class DefaultLocationTests(unittest.TestCase):
    def test_default_spool_sits_beside_the_local_journal_with_its_own_head(
        self,
    ) -> None:
        from memoryOs.captureSpool import spoolLocation
        from memoryOs.encryptedJournal import resolveJournalLocation

        home = Path("/private/tmp/[TEST_HOME]")
        location = spoolLocation(home=home)
        local = resolveJournalLocation("local", home=home)
        self.assertEqual(
            location.path, local.path.parent / "spool" / "captureSpool.jsonl"
        )
        self.assertEqual(
            location.headStorePath,
            local.headStorePath.parent / "captureSpool.head.json",
        )
        self.assertEqual(location.keyId, DEFAULT_JOURNAL_KEY_ID)


class CliTests(unittest.TestCase):
    def test_status_and_replay_commands_print_counts_only(self) -> None:
        import io

        from scripts import captureSpool as cli

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))
            stdout = io.StringIO()
            status = cli.main(
                ["status"], spool=spool, stdout=stdout, stderr=io.StringIO()
            )
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads(stdout.getvalue()), {"status": "ok", "pending": 1}
            )
            self.assertNotIn("user text", stdout.getvalue())

            stdout = io.StringIO()
            status = cli.main(
                ["replay", "--limit", "5"],
                spool=spool,
                deliver=lambda turn: {"status": "stored"},
                stdout=stdout,
                stderr=io.StringIO(),
            )
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "status": "ok",
                    "replayed": 1,
                    "alreadyHeld": 0,
                    "kept": 0,
                    "remaining": 0,
                },
            )

    def test_replay_delivers_through_the_completion_hooks_transport(self) -> None:
        # Since the cutover of 2026-09-04 the memory plane is the host behind the
        # hook's ssh transport. A replay through the local default gateway would
        # put the owner's turns into the frozen Mac stores and purge them here.
        import io

        from scripts import captureSpool as cli
        from scripts import memoryCaptureHook as hookModule

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))
            spool.enqueue(_turn(2))
            calls: list[tuple[str, list[str]]] = []

            def runGateway(turn, environment):
                calls.append((turn["turnId"], sorted(environment)))
                return "delivered", {"status": "stored"}

            stdout = io.StringIO()
            with (
                mock.patch.object(hookModule, "MEMORY_OS_TRANSPORT", "ssh"),
                mock.patch.object(hookModule, "_runGateway", runGateway),
                mock.patch(
                    "memoryOs.memoryGateway.buildDefaultGateway",
                    side_effect=AssertionError("the local gateway was built"),
                ),
            ):
                status = cli.main(
                    ["replay", "--limit", "5"],
                    spool=spool,
                    stdout=stdout,
                    stderr=io.StringIO(),
                )
            self.assertEqual(status, 0)
            self.assertEqual(
                [turnId for turnId, _ in calls],
                [
                    _turn(1)["turnId"],
                    _turn(2)["turnId"],
                ],
            )
            for _, names in calls:
                self.assertNotIn("MEMORY_OS_HINDSIGHT_TOKEN", names)
                self.assertNotIn("MEMORY_OS_HONCHO_TOKEN", names)
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "status": "ok",
                    "replayed": 2,
                    "alreadyHeld": 0,
                    "kept": 0,
                    "remaining": 0,
                },
            )

    def test_replay_releases_a_turn_the_host_already_holds(self) -> None:
        import io

        from memoryOs.memoryGateway import turnKeyFor
        from scripts import captureSpool as cli
        from scripts import memoryCaptureHook as hookModule

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))
            spool.enqueue(_turn(2))
            heldKey = turnKeyFor("claude-code", _turn(1)["turnId"])

            def runGateway(turn, environment):
                if turn["turnId"] == _turn(1)["turnId"]:
                    return "gateway_error", None
                return "delivered", {"status": "stored"}

            stdout = io.StringIO()
            with (
                mock.patch.object(hookModule, "MEMORY_OS_TRANSPORT", "ssh"),
                mock.patch.object(hookModule, "_runGateway", runGateway),
                mock.patch.object(
                    hookModule, "_hostReceiptStates", lambda env: {heldKey: "stored"}
                ),
            ):
                status = cli.main(
                    ["replay"], spool=spool, stdout=stdout, stderr=io.StringIO()
                )
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "status": "ok",
                    "replayed": 1,
                    "alreadyHeld": 1,
                    "kept": 0,
                    "remaining": 0,
                },
            )

    def test_replay_fails_closed_when_the_rollback_transport_lacks_a_credential(
        self,
    ) -> None:
        import io

        from scripts import captureSpool as cli
        from scripts import memoryCaptureHook as hookModule

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spool = _spool(root)
            spool.enqueue(_turn(1))
            stderr = io.StringIO()
            with (
                mock.patch.object(hookModule, "MEMORY_OS_TRANSPORT", "local"),
                mock.patch.object(hookModule, "_keychainSecret", lambda service: None),
            ):
                status = cli.main(
                    ["replay"], spool=spool, stdout=io.StringIO(), stderr=stderr
                )
            self.assertEqual(status, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "spool_unavailable"},
            )
            self.assertEqual(spool.count(), 1)


if __name__ == "__main__":
    unittest.main()
