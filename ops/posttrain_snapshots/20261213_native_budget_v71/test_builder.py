"""Synthetic-only builder tests. NOT_RUN; tests require root's CPU qualification lane."""
import hashlib
import json
import os
import tempfile
import unittest
import datetime
from pathlib import Path
from unittest import mock

import builder
import synthetic_worker_fixture_builder_source as fixture_builder

HERE = Path(__file__).resolve().parent
EXPECTED_SOURCE = {
    "worker_candidate.py": "0527af810eb8e4ca902f7a08b6400f78a94836d4ec24f970d373500548a0b4e0",
    "dcp_metadata_decoder.py": "057417c5ed0d09a22db52bce469d0ebb413c7bfaa9e96c313335f3dbabd06214",
    "control_zip_decoder.py": "59779ce7f7501f78f217b9db2a2b7bcbfe369da532ad42374c2857a07fc0202f",
    "rng_pickle_decoder.py": "c071aa9b04dc2f4441bca68ab76e73384e17ef7e0364f9ceae9af0463cf034b1",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def snapshot(path):
    st = os.lstat(path)
    return {"device": st.st_dev, "inode": st.st_ino, "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns,
            "mode": st.st_mode, "nlink": st.st_nlink}


def make_authority(root, ticket):
    pins = {row["role"]: row for row in ticket["file_pins"]}
    ckpt = Path(ticket["checkpoint_path"])
    run = ckpt.parent.parent
    build_sha = sha((HERE / "builder.py").read_bytes())
    now = datetime.datetime.now(datetime.timezone.utc)
    return {
        "schema": builder.SCHEMA, "authority_id": "synthetic-root-ticket",
        "issued_at_utc": now.isoformat(),
        "expires_at_utc": (now + datetime.timedelta(minutes=30)).isoformat(),
        "scope_cap_bytes": 64 << 20, "builder_read_cap_bytes": 8 << 20,
        "worker_all_layer_byte_cap": 48 << 20, "metadata_byte_cap": 8 << 20,
        "control_payload_byte_cap": 32 << 20, "collector_reserved_read_cap_bytes": 8 << 20,
        "stage": {"stage_run_path": str(run), "seq_len": ticket["seq_len"],
                  "attempt_id": ticket["attempt_id"], "step": ticket["step"],
                  "micro_batch_size": ticket["micro_batch_size"],
                  "grad_accum": ticket["grad_accum"], "world_size": 8},
        "run_identity": {"path": ticket["run_identity_path"],
            "file_sha256": ticket["run_identity_file_sha256"],
            "identity_sha256": ticket["run_identity_sha256"],
            "stat": pins["identity"]["stat"]},
        "resolved_config": {"path": ticket["resolved_config_path"],
            "sha256": ticket["resolved_config_file_sha256"],
            "stat": pins["resolved_config"]["stat"]},
        "reference_metadata": {"path": ticket["reference_metadata_path"],
            "sha256": ticket["reference_metadata_sha256"],
            "stat": pins["reference_metadata"]["stat"]},
        "checkpoint": {"path": ticket["checkpoint_path"],
            "stat": ticket["checkpoint_dir_stat"],
            "metadata": {"path": ticket["metadata_path"], "sha256": ticket["metadata_sha256"],
                         "stat": pins["checkpoint_metadata"]["stat"]},
            "shards": [{"path": row["path"], "stat": row["stat"]}
                       for row in ticket["file_pins"] if row["role"] == "checkpoint_shard"]},
        "optimizer_roster": {"counter_keys": ticket["counter_keys"],
            "lr_keys": ticket["lr_keys"], "rng_key": ticket["rng_key"]},
        "source_pins": {"builder_sha256": build_sha,
            "worker_sha256": EXPECTED_SOURCE["worker_candidate.py"],
            "decoder_sha256": {name: digest for name, digest in EXPECTED_SOURCE.items()
                                if name != "worker_candidate.py"}},
    }, build_sha


class TicketBuilderSyntheticTests(unittest.TestCase):
    """All fixtures are newly generated tiny DCPs; no training checkpoint is read."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ticket-builder-synth-")
        self.root = Path(self.tmp.name)
        fixture = fixture_builder._read_fixture()
        self.ticket, _, _, _, _ = fixture_builder._build_case(self.root, fixture)
        self.authority, self.builder_sha = make_authority(self.root, self.ticket)
        self.authority_path = self.root / "authority.json"
        self.write_authority()

    def tearDown(self):
        self.tmp.cleanup()

    def write_authority(self):
        raw = json.dumps(self.authority, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
        self.authority_path.write_bytes(raw)
        self.authority_sha = sha(raw)

    def build(self):
        return builder.build_candidate(str(self.authority_path), self.authority_sha,
            self.authority["scope_cap_bytes"], self.authority["builder_read_cap_bytes"],
            self.builder_sha)

    def test_exact_external_335_roster_generates_candidate_only(self):
        result = self.build()
        self.assertEqual(result["status"], "NOT_EXECUTED_TICKET_CANDIDATE")
        self.assertEqual(result["qualification"], "NOT_RUN")
        self.assertEqual(len(result["ticket_candidate"]["control_rows"]), 335)
        self.assertEqual(result["collector_budget_reserved_bytes"], 8 << 20)
        self.assertLessEqual(result["scope_budget_reserved_bytes"], 64 << 20)
        self.assertFalse(result["formal_release"])
        self.assertNotIn("PASS", result["status"])

    def test_wrong_counter_count_rejected(self):
        self.authority["optimizer_roster"]["counter_keys"].pop()
        self.write_authority()
        with self.assertRaises(builder.BuilderError):
            self.build()

    def test_extra_counter_fqn_rejected(self):
        self.authority["optimizer_roster"]["counter_keys"].append("extra.optimizer.state.step")
        self.write_authority()
        with self.assertRaises(builder.BuilderError):
            self.build()

    def test_selected_matrix_geometry_rejected(self):
        # Use the legal source metadata's non-control matrix FQN as one externally
        # supplied counter; the candidate must reject its rank-2 geometry.
        self.authority["optimizer_roster"]["counter_keys"][0] = "model.weight"
        self.write_authority()
        with self.assertRaisesRegex(builder.BuilderError, "Adam counter must be rank-0"):
            self.build()

    def test_missing_authorized_metadata_fails_closed(self):
        path = Path(self.authority["checkpoint"]["metadata"]["path"])
        raw = path.read_bytes()
        path.unlink()
        try:
            with self.assertRaises((builder.BuilderError, FileNotFoundError)):
                self.build()
        finally:
            path.write_bytes(raw)

    def test_symlink_identity_is_rejected_before_read(self):
        identity = Path(self.authority["run_identity"]["path"])
        saved = identity.with_suffix(".saved")
        identity.rename(saved)
        try:
            identity.symlink_to(saved)
            before_fds=set(os.listdir("/proc/self/fd"))
            with self.assertRaises((builder.BuilderError, OSError)):
                self.build()
            self.assertEqual(set(os.listdir("/proc/self/fd")),before_fds)
        finally:
            identity.unlink(missing_ok=True)
            saved.rename(identity)

    def test_source_hash_mismatch_rejected(self):
        bad = "0" * 64 if self.builder_sha != "0" * 64 else "1" * 64
        with self.assertRaises(builder.BuilderError):
            builder.build_candidate(str(self.authority_path), self.authority_sha,
                self.authority["scope_cap_bytes"], self.authority["builder_read_cap_bytes"], bad)

    def test_authority_budget_reserved_before_file_open(self):
        real_open = builder.os.open
        authority_path = self.authority_path
        def guarded_open(path, flags, *args, **kwargs):
            if path == authority_path.name and kwargs.get("dir_fd") is not None:
                raise AssertionError("authority file open occurred after insufficient reservation")
            return real_open(path, flags, *args, **kwargs)
        with mock.patch.object(builder.os, "open", side_effect=guarded_open):
            with self.assertRaises(builder.BuilderError):
                builder._read_authority(str(authority_path), self.authority_sha,
                    self.authority["scope_cap_bytes"], 1)


    def test_identity_finite_float_is_accepted(self):
        self.assertEqual(builder._strict_json(b'{"optional_score":1.25}', "identity",
                                              allow_finite_float=True),
                         {"optional_score": 1.25})

    def test_identity_overflow_nan_and_infinity_rejected(self):
        for raw in (b'{"x":1e999}', b'{"x":NaN}', b'{"x":Infinity}'):
            with self.subTest(raw=raw), self.assertRaises(builder.BuilderError):
                builder._strict_json(raw, "identity", allow_finite_float=True)

    def test_authority_numeric_policy_still_rejects_floats(self):
        with self.assertRaises(builder.BuilderError):
            builder._strict_json(b'{"step":1.5}', "authority")

    def test_builder_collector_worker_reservations_cannot_exceed_scope(self):
        self.authority["collector_reserved_read_cap_bytes"] = 20 << 20
        self.write_authority()
        with self.assertRaises(builder.BuilderError):
            self.build()


if __name__ == "__main__":
    unittest.main()
