"""Pure synthetic tests for the new authorization kind; source preparation did not run them."""
import copy
import unittest

import runner


def fixture():
    root = "/opt/yuformer-build/private-semantic-reviews/synthetic-run"
    plan_sha = "a" * 64
    file_sha = "b" * 64
    projection_sha = "c" * 64
    row = {
        "path": root + "/opaque-payload.bin",
        "expected_bytes": 123,
        "expected_file_sha256": file_sha,
        "expected_projection_sha256": projection_sha,
    }
    ticket = {
        "schema_version": 1,
        "ticket_id": "synthetic-auth-1",
        "authorization_status": "AUTHORIZED_PRIVATE_PROJECTION_BATCH_ONCE",
        "asset_kind": "private_projection_batch_only",
        "training_release": False,
        "gpu_allowed": False,
        "plan_sha256": plan_sha,
        "projection_root": root,
        "projections": [copy.deepcopy(row)],
        "projection_bytes_maximum": 123,
        "normalized_or_index_reads_allowed": False,
        "old_raw_reads_allowed": False,
    }
    worker_plan = {
        "schema": "offline_semantic_review_ticket_v1",
        "ticket_id": "synthetic-controller-ticket-1",
        "projection_root": root,
        "proposal_path": root + "/proposals.json",
        "proposal_bytes": 456,
        "proposal_sha256": "d" * 64,
        "output_bundle": root + "/candidate-bundle",
        "projections": [{
            "file_index": 13,
            "filename": "row-13.json",
            "path": row["path"],
            "expected_bytes": row["expected_bytes"],
            "expected_file_sha256": row["expected_file_sha256"],
            "expected_projection_sha256": row["expected_projection_sha256"],
            "identity": {"sample_id": "sample-x", "scope": "32k/train", "source_id": "src-x", "stratum_id": "train"},
            "stratum_binding": {"mode": "producer_field", "producer_field_path": ["stratum_id"], "evidence_sha256": "e" * 64},
        }],
        "contract_sha256": runner.PRIVATE_PROJECTION_CONTRACT_SHA,
    }
    return ticket, worker_plan, plan_sha


class AuthorizationTests(unittest.TestCase):
    def test_accepts_exact_batch_and_different_logical_filename(self):
        ticket, plan, digest = fixture()
        result = runner.validate_private_projection_batch(ticket, plan, digest)
        self.assertEqual(result["projection_count"], 1)
        self.assertEqual(result["projection_bytes"], 123)
        self.assertNotEqual(plan["projections"][0]["filename"], ticket["projections"][0]["path"].rsplit("/", 1)[-1])

    def test_ticket_schema_is_exact(self):
        ticket, plan, digest = fixture(); ticket["unexpected"] = 1
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_TICKET_SHAPE")

    def test_release_gpu_and_forbidden_reads_are_exact_booleans(self):
        for field, value, code in (
            ("training_release", True, "PRIVATE_PROJECTION_SCOPE_FLAGS"),
            ("gpu_allowed", 0, "PRIVATE_PROJECTION_SCOPE_FLAGS"),
            ("normalized_or_index_reads_allowed", True, "PRIVATE_PROJECTION_SCOPE_FLAGS"),
            ("old_raw_reads_allowed", True, "PRIVATE_PROJECTION_SCOPE_FLAGS"),
        ):
            ticket, plan, digest = fixture(); ticket[field] = value
            self.reject(ticket, plan, digest, code)

    def test_external_worker_plan_digest_is_bound(self):
        ticket, plan, digest = fixture(); ticket["plan_sha256"] = "f" * 64
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_PLAN_SHA")

    def test_projection_root_must_match_worker_plan(self):
        ticket, plan, digest = fixture(); plan["projection_root"] += "/different"
        self.reject(ticket, plan, digest, "WORKER_PLAN_PROJECTION_ROOT_MISMATCH")

    def test_worker_contract_pin_must_match_main_contract(self):
        ticket, plan, digest = fixture(); plan["contract_sha256"] = "f" * 64
        self.reject(ticket, plan, digest, "WORKER_PLAN_CONTRACT_PIN")

    def test_projection_drift_is_rejected(self):
        ticket, plan, digest = fixture(); plan["projections"][0]["expected_file_sha256"] = "f" * 64
        self.reject(ticket, plan, digest, "WORKER_PLAN_PROJECTION_MISMATCH")

    def test_budget_must_equal_sum_and_rejects_bool(self):
        ticket, plan, digest = fixture(); ticket["projection_bytes_maximum"] = 124
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_BUDGET_MISMATCH")
        ticket, plan, digest = fixture(); ticket["projection_bytes_maximum"] = True
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_BUDGET")

    def test_path_must_be_absolute_and_beneath_private_root(self):
        for path, code in (("relative/file.json", "PRIVATE_PROJECTION_PATH"),
                           ("/tmp/private/file.json", "PRIVATE_PROJECTION_PATH"),
                           ("/opt/yuformer-build/private-semantic-reviews/../outside/file.json", "PRIVATE_PROJECTION_PATH")):
            ticket, plan, digest = fixture(); ticket["projections"][0]["path"] = path
            self.reject(ticket, plan, digest, code)

    def test_duplicate_paths_and_projection_cardinality_are_bounded(self):
        ticket, plan, digest = fixture(); ticket["projections"].append(copy.deepcopy(ticket["projections"][0]))
        plan["projections"].append(copy.deepcopy(plan["projections"][0]))
        ticket["projection_bytes_maximum"] = 246
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_DUPLICATE_PATH")
        ticket, plan, digest = fixture(); ticket["projections"] = []
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_ROWS")

    def test_row_byte_caps_reject_bool_and_oversize(self):
        for size, code in ((True, "PRIVATE_PROJECTION_ROW_BYTES"), (2 << 20 | 1, "PRIVATE_PROJECTION_ROW_BYTES")):
            ticket, plan, digest = fixture(); ticket["projections"][0]["expected_bytes"] = size
            self.reject(ticket, plan, digest, code)

    def test_total_byte_cap_and_sixty_four_row_cap(self):
        ticket, plan, digest = fixture()
        base_t = ticket["projections"][0]; base_p = plan["projections"][0]
        sizes = [2 << 20, 2 << 20, 1]
        ticket["projections"] = []; plan["projections"] = []
        for i, size in enumerate(sizes):
            trow = copy.deepcopy(base_t); prow = copy.deepcopy(base_p)
            trow["path"] = f"{ticket['projection_root']}/file-{i}.blob"
            trow["expected_bytes"] = size
            prow["path"] = trow["path"]; prow["expected_bytes"] = size
            ticket["projections"].append(trow); plan["projections"].append(prow)
        ticket["projection_bytes_maximum"] = 4 << 20
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_TOTAL_BYTES")

        ticket, plan, digest = fixture()
        base_t = ticket["projections"][0]; base_p = plan["projections"][0]
        ticket["projections"] = []; plan["projections"] = []
        for i in range(65):
            trow = copy.deepcopy(base_t); prow = copy.deepcopy(base_p)
            trow["path"] = f"{ticket['projection_root']}/file-{i}.blob"
            prow["path"] = trow["path"]
            ticket["projections"].append(trow); plan["projections"].append(prow)
        ticket["projection_bytes_maximum"] = 65 * 123
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_ROWS")

    def test_projection_digest_must_be_lowercase_sha256(self):
        ticket, plan, digest = fixture(); ticket["projections"][0]["expected_projection_sha256"] = "C" * 64
        self.reject(ticket, plan, digest, "PRIVATE_PROJECTION_ROW_SHA")

    def test_direct_controller_command_has_no_execute_and_binds_ticket(self):
        ticket, plan, digest = fixture()
        auth = {"worker_plan_path": "/opt/yuformer-build/private-semantic-reviews/worker-ticket.json", "worker_plan_sha256": digest}
        script = "/opt/yuformer-build/offline_semantic_review_controller_v3/controller.py"
        pins = {script: "9" * 64}
        command = ["/usr/bin/python3", script, "--ticket", auth["worker_plan_path"], "--expected-ticket-sha256", digest, "--failure-path", "/opt/yuformer-build/private-semantic-reviews/failure.json"]
        self.assertTrue(runner.validate_private_projection_command(command, auth, pins))
        for changed, code in ((command + ["--execute"], "PRIVATE_PROJECTION_COMMAND_SHAPE"),
                              (command[:5] + ["0" * 64] + command[6:], "PRIVATE_PROJECTION_COMMAND_BINDING"),
                              ([*command[:1], "/tmp/controller.py", *command[2:]], "PRIVATE_PROJECTION_CONTROLLER_NOT_PINNED")):
            with self.assertRaisesRegex(ValueError, code):
                runner.validate_private_projection_command(changed, auth, pins)

    @staticmethod
    def reject(ticket, plan, digest, code):
        with unittest.TestCase().assertRaisesRegex(ValueError, code):
            runner.validate_private_projection_batch(ticket, plan, digest)


if __name__ == "__main__":
    unittest.main()
