"""Synthetic-only fixtures for hash_frame_producer.py; never access live data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import hash_frame_producer as producer
from hash_frame_producer import (
    FrameBuildError, FRAME_SCHEMA, SCHEMA, SCOPE_KEYS, _canonical, produce_hash_frame,
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def h(text: str) -> str:
    return sha(text.encode("utf-8"))


def fixture_stat(size_bytes: int, inode: int) -> dict:
    return {"ctime_ns": 1_000_000 + inode, "device": 1, "inode": inode,
            "mode": 420, "mtime_ns": 1_000_000 + inode, "nlink": 1,
            "regular": True, "size_bytes": size_bytes, "symlink": False}


def write_json(path: Path, value) -> tuple[int, str]:
    raw = _canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw), sha(raw)


def write_jsonl(path: Path, rows) -> tuple[int, str]:
    raw = b"".join(_canonical(row) + b"\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw), sha(raw)


class HashFrameProducerTests(unittest.TestCase):
    def _read_pointer_shards(self, scope_result):
        raw_parts, rows = [], []
        previous_max = None
        for shard in scope_result["pointer_ledger_shards"]:
            raw = Path(shard["path"]).read_bytes()
            self.assertEqual(len(raw), shard["bytes"])
            self.assertLessEqual(len(raw), producer.MAX_POINTER_SHARD_BYTES)
            self.assertEqual(sha(raw), shard["sha256"])
            shard_rows = [json.loads(line) for line in raw.splitlines()]
            ids = [row["sample_id_sha256"] for row in shard_rows]
            self.assertEqual(len(shard_rows), shard["rows"])
            self.assertTrue(ids)
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(ids[0], shard["min_sample_id_sha256"])
            self.assertEqual(ids[-1], shard["max_sample_id_sha256"])
            if previous_max is not None:
                self.assertLess(previous_max, ids[0])
            previous_max = ids[-1]
            raw_parts.append(raw)
            rows.extend(shard_rows)
        combined = b"".join(raw_parts)
        self.assertEqual(len(combined), scope_result["pointer_ledger_bytes"])
        self.assertEqual(sha(combined), scope_result["pointer_ledger_sha256"])
        self.assertEqual(sha(combined), scope_result["pointer_ledger_roll_sha256"])
        self.assertEqual(len(rows), scope_result["pointer_ledger_rows"])
        self.assertEqual(len(rows), scope_result["rows"])
        self.assertEqual(len(scope_result["pointer_ledger_shards"]),
                         scope_result["pointer_ledger_shard_count"])
        self.assertEqual([row["sample_id_sha256"] for row in rows],
                         sorted(row["sample_id_sha256"] for row in rows))
        self.assertEqual(len({row["sample_id_sha256"] for row in rows}), len(rows))
        return rows

    def _build_fixture(self, root: Path, *, duplicate_sample=False, duplicate_prompt=False,
                       omit_registry_source=False, bad_ordinal=False, bad_pointer=False,
                       bad_asset_binding=False, omit_rights_asset=False,
                       bad_outer_receipt=False, bad_source_scope=False,
                       bad_binding_status=False, legacy_binding_envelope=False):
        root.mkdir(mode=0o700)
        scopes, curation_outputs, scope_binding_rows, registry_rows = [], {}, [], []
        source_ids, assets_by_scope_source = {}, {}
        samples_by_scope, rights_rows = {}, []
        for scope_no, (stage, split) in enumerate(SCOPE_KEYS):
            key = f"{stage}/{split}"
            source_id = "shared-source" if key in {"8k/train", "8k/validation"} else f"source-{scope_no}"
            path_split = "test" if bad_source_scope and key == "8k/train" else split
            count = 3 if key == "8k/train" else 1
            ids = [h(f"sample-{key}-{i}") for i in range(count)]
            if duplicate_sample and key == "8k/train":
                ids[2] = ids[1]
            samples_by_scope[key] = ids
            source_ids[key] = source_id
            asset_rows = ({h(f"asset-{key}-a"): count - 1, h(f"asset-{key}-b"): 1}
                          if key == "8k/train" else {h(f"asset-{key}"): count})
            candidate_assets = sorted(asset_rows)
            assets_by_scope_source[(key, source_id)] = candidate_assets
            for asset_sha in candidate_assets:
                if omit_rights_asset and key == "8k/train" and asset_sha == candidate_assets[-1]:
                    continue
                rights_rows.append({"scope": key, "source_id": source_id,
                    "source": f"synthetic/{source_id}", "source_revision": "synthetic-rev",
                    "source_asset_sha256": asset_sha, "training_use": "synthetic_use",
                    "license_annotation": "synthetic-unverified",
                    "rows_in_selected_scope": asset_rows[asset_sha]})
            source_files = []
            part_rows = ([count - 1, 1] if key == "8k/train" else [count])
            for part, part_count in enumerate(part_rows):
                filename = f"part-{part:05d}.jsonl" if len(part_rows) > 1 else "records.jsonl"
                rel = f"sft/{stage}/{path_split}/{source_id}/{filename}"
                source_bytes = 1000
                source_sha = h(f"source-file-{key}-part-{part}")
                curation_outputs[rel] = {"bytes": source_bytes, "rows": part_count,
                                         "sha256": source_sha}
                source_files.append({"relative_path": rel, "source_id": source_id,
                                     "rows": part_count, "bytes": source_bytes,
                                     "sha256": source_sha})

            if key == "8k/train":
                pack_rows = [
                    {"pack": 0, "padding_only": False, "sample_ids": ids[:2]},
                    {"pack": 1, "padding_only": False, "sample_ids": ids[2:]},
                    {"pack": 2, "padding_only": True, "sample_ids": []},
                ]
                real_packs, padding_packs = 2, 1
            else:
                pack_rows = [{"pack": 0, "padding_only": False, "sample_ids": ids}]
                real_packs, padding_packs = 1, 0
            roster_path = root / key.replace("/", "_") / "pack_records.jsonl"
            roster_bytes, roster_sha = write_jsonl(roster_path, pack_rows)
            manifest_path = roster_path.parent / "manifest.json"
            manifest = {
                "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
                "input_identity": {"stage": stage, "split": split,
                                   "curation_status_sha256": "CURATION_SHA_PLACEHOLDER"},
                "counts": {"records": count, "real_packs": real_packs,
                           "padding_packs": padding_packs},
                "num_packs": real_packs + padding_packs,
                "audit_files": {"pack_records.jsonl": {"path": "pack_records.jsonl",
                    "bytes": roster_bytes, "sha256": roster_sha}},
            }
            scopes.append({"stage": stage, "split": split, "record_count": count,
                "manifest": {"path": str(manifest_path), "bytes": 0, "sha256": "0" * 64},
                "roster": {"path": str(roster_path), "bytes": roster_bytes, "sha256": roster_sha},
                "source_files": source_files})
        all_ids = sorted(set(source_ids.values()))
        for source_id in all_ids:
            registry_rows.append({"source_id": source_id,
                "source_id_sha256": sha(source_id.encode()),
                "by_scope": {f"{s}/{p}": {
                    "stratum_id": f"source:{source_id}|{s}/{p}",
                    "teacher_status": "unknown"} for s, p in SCOPE_KEYS}})

        curation_path = root / "curation.json"
        curation_bytes, curation_sha = write_json(curation_path, {"outputs": curation_outputs})
        # Replace the placeholder only after the exact curation identity is known.
        for scope in scopes:
            manifest_path = Path(scope["manifest"]["path"])
            roster_path = Path(scope["roster"]["path"])
            pack_rows = [json.loads(line) for line in roster_path.read_bytes().splitlines()]
            key = f"{scope['stage']}/{scope['split']}"
            count = scope["record_count"]
            real_packs = 2 if key == "8k/train" else 1
            padding_packs = 1 if key == "8k/train" else 0
            manifest = {"status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
                "input_identity": {"stage": scope["stage"], "split": scope["split"],
                                   "curation_status_sha256": curation_sha},
                "counts": {"records": count, "real_packs": real_packs,
                           "padding_packs": padding_packs},
                "num_packs": real_packs + padding_packs,
                "audit_files": {"pack_records.jsonl": {"path": "pack_records.jsonl",
                    "bytes": scope["roster"]["bytes"], "sha256": scope["roster"]["sha256"]}}}
            mbytes, msha = write_json(manifest_path, manifest)
            scope["manifest"] = {"path": str(manifest_path), "bytes": mbytes, "sha256": msha}

        scope_binding_rows = []
        index_rows = []
        for scope in scopes:
            stage, split = scope["stage"], scope["split"]
            key = f"{stage}/{split}"
            ids = samples_by_scope[key]
            candidate_assets = assets_by_scope_source[(key, source_ids[key])]
            bound_assets = (sorted(candidate_assets + [h(f"asset-extra-{key}")])
                            if bad_asset_binding and key == "8k/train" else candidate_assets)
            order_sha = sha(b"".join(x.encode() + b"\n" for x in ids))
            manifest_stat = fixture_stat(scope["manifest"]["bytes"], 100 + len(scope_binding_rows))
            roster_stat = fixture_stat(scope["roster"]["bytes"], 200 + len(scope_binding_rows))
            packed_files = []
            for binary_no, name in enumerate(("boundaries", "offsets", "targets", "tokens")):
                declared_bytes = 16
                packed_files.append({
                    "content_sha_verified": False, "declared_bytes": declared_bytes,
                    "declared_sha256": h(f"{key}-{name}"), "name": name,
                    "path": f"synthetic/{key}/{name}.bin",
                    "stat": fixture_stat(declared_bytes, 300 + len(scope_binding_rows) * 4 + binary_no),
                })
            payload = {"scope": {"branch": "sft", "stage": stage, "split": split},
                "status": "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
                "record_count": len(ids), "source_asset_sha256s_complete": True,
                "missing_source_asset_sha256_rows": 0,
                "source_asset_sha256s": bound_assets,
                "source_order_roster_sha256": order_sha,
                "source_cohort_count": 1, "training_uses": ["synthetic_sft"],
                "packed_record_roster_path": scope["roster"]["path"],
                "packed_record_roster_sha256": scope["roster"]["sha256"],
                "candidate_pack_manifest_path": scope["manifest"]["path"],
                "candidate_pack_manifest_sha256": scope["manifest"]["sha256"],
                "candidate_pack_input_identity_sha256": h(f"input-identity-{key}"),
                "packed_record_roster_bytes": scope["roster"]["bytes"],
                "packed_record_roster_matches_source_order": True,
                "packed_binary_files": packed_files, "packed_binary_contents_hashed": False,
                "candidate_pack_manifest_stat_before": dict(manifest_stat),
                "candidate_pack_manifest_stat_after": dict(manifest_stat),
                "packed_record_roster_stat_before": dict(roster_stat),
                "packed_record_roster_stat_after": dict(roster_stat),
                "sqlite_index_opened": False,
                "release_gates": "NOT_EVALUATED", "release_authorized": False}
            scope_binding_rows.append(payload)
            for ordinal, sample_id in enumerate(ids, 1):
                file_slot = 0 if ordinal <= 2 else 1 if key == "8k/train" else 0
                rel = scope["source_files"][file_slot]["relative_path"]
                offset_in_file = (ordinal - 1) * 16 if file_slot == 0 else 0
                index_rows.append(("prompt", bytes.fromhex(h(f"prompt-{key}-{ordinal}")),
                    {"train": 1, "validation": 2, "test": 4}[split], key, rel,
                    ordinal, offset_in_file, 16, 1, 0))
        if duplicate_prompt:
            row = list(index_rows[0])
            row[8] = 2
            index_rows[0] = tuple(row)
        if bad_ordinal:
            row = list(index_rows[0])
            row[5] = 0
            index_rows[0] = tuple(row)
        if bad_pointer:
            row = list(index_rows[0])
            row[6] = 999
            row[7] = 16
            index_rows[0] = tuple(row)

        for split in ("train", "validation", "test"):
            scope_binding_rows.append({
                "candidate_pack_input_identity_sha256": None,
                "candidate_pack_manifest_path": None, "candidate_pack_manifest_sha256": None,
                "candidate_pack_manifest_stat_after": None,
                "candidate_pack_manifest_stat_before": None,
                "missing_source_asset_sha256_rows": 0,
                "packed_binary_contents_hashed": False, "packed_binary_files": [],
                "packed_record_roster_bytes": None,
                "packed_record_roster_matches_source_order": None,
                "packed_record_roster_path": None, "packed_record_roster_sha256": None,
                "packed_record_roster_stat_after": None,
                "packed_record_roster_stat_before": None,
                "record_count": 208, "release_authorized": False,
                "release_gates": "NOT_EVALUATED",
                "scope": {"branch": "rl", "stage": "initial8k", "split": split},
                "source_asset_sha256s": [h(f"rl-asset-{split}")],
                "source_asset_sha256s_complete": True, "source_cohort_count": 4,
                "source_order_roster_sha256": h(f"rl-order-{split}"),
                "sqlite_index_opened": False,
                "status": "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
                "training_uses": ["rl_code", "rl_math"],
            })

        if bad_binding_status:
            scope_binding_rows[0]["status"] = "UNEXPECTED_RELEASE_STATUS"
        if legacy_binding_envelope:
            scope_binding_rows = [{"schema_version": 1,
                "status": "BOUND_CANDIDATE_SCOPE_NOT_RELEASE",
                "plan_sha256": h("binder-plan"), "scope": row,
                "release_gates": "NOT_EVALUATED", "release_authorized": False,
                "formal_training_release": False} for row in scope_binding_rows]

        scope_bindings_path = root / "scope_bindings.jsonl"
        bindings_bytes, bindings_sha = write_jsonl(scope_bindings_path, scope_binding_rows)
        binder_path = root / "binder.json"
        binder_bytes, binder_sha = write_json(binder_path, {
            "schema_version": 1, "status": "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
            "curation_status": {"path": str(curation_path), "bytes": curation_bytes,
                                "sha256": curation_sha},
            "scope_roster_bindings": {"path": str(scope_bindings_path),
                                      "bytes": bindings_bytes, "sha256": bindings_sha}})
        source_rows = registry_rows[:-1] if omit_registry_source else registry_rows
        registry_path = root / "registry.json"
        registry_bytes, registry_sha = write_json(registry_path, {
            "schema": "yuformer-sft-source-policy-registry-v2",
            "status": "SOURCE_ID_STRATA_TEACHER_UNKNOWN_NOT_RELEASE", "sources": source_rows})

        rights_path = root / "source_use_rights_inventory.jsonl"
        rights_bytes, rights_sha = write_jsonl(rights_path, rights_rows)

        index_path = root / "family_hash_index.sqlite"
        db = sqlite3.connect(index_path)
        db.execute("CREATE TABLE family(axis TEXT NOT NULL,digest BLOB NOT NULL,split_mask INTEGER NOT NULL,first_scope TEXT NOT NULL,first_relative TEXT NOT NULL,first_ordinal INTEGER NOT NULL,first_offset INTEGER NOT NULL,first_length INTEGER NOT NULL,rows INTEGER NOT NULL,collision_queued INTEGER NOT NULL,PRIMARY KEY(axis,digest)) WITHOUT ROWID")
        db.executemany("INSERT INTO family VALUES(?,?,?,?,?,?,?,?,?,?)", index_rows)
        db.commit()
        db.close()
        index_raw = index_path.read_bytes()
        index_bytes, index_sha = len(index_raw), sha(index_raw)
        index_receipt_path = root / "index_audit.json"
        index_receipt_bytes, index_receipt_sha = write_json(index_receipt_path, {
            "schema_version": "yuformer-v5-selected-scope-audit-v1",
            "status": "DRAFT_REVIEW_ONLY_NOT_RELEASE", "release_authorized": False,
            "source_status_sha256": curation_sha,
            "cross_split_index": {"path": str(index_path), "bytes": index_bytes,
                                  "sha256": index_sha}})
        outer_receipt_path = root / "audit_outer_receipt.json"
        outer_aggregate_sha = h("wrong-aggregate") if bad_outer_receipt else index_receipt_sha
        outer_receipt_bytes, outer_receipt_sha = write_json(outer_receipt_path, {
            "schema_version": "yuformer-v5-selected-scope-audit-receipt-v1",
            "status": "DRAFT_REVIEW_ONLY_NOT_RELEASE", "formal_training_release": False,
            "gates_issued": False,
            "aggregate": {"path": str(index_receipt_path), "bytes": index_receipt_bytes,
                          "sha256": outer_aggregate_sha},
            "rights_inventory": {"path": str(rights_path), "bytes": rights_bytes,
                                  "sha256": rights_sha}})
        plan = {"schema": SCHEMA, "status": "PREPARED_HASH_FRAME_ONLY",
            "curation_status": {"path": str(curation_path), "bytes": curation_bytes,
                                "sha256": curation_sha},
            "binder_receipt": {"path": str(binder_path), "bytes": binder_bytes,
                               "sha256": binder_sha},
            "scope_bindings": {"path": str(scope_bindings_path), "bytes": bindings_bytes,
                               "sha256": bindings_sha},
            "source_policy_registry": {"path": str(registry_path), "bytes": registry_bytes,
                                       "sha256": registry_sha},
            "source_use_rights_inventory": {"path": str(rights_path), "bytes": rights_bytes,
                                             "sha256": rights_sha},
            "index_audit_receipt": {"path": str(index_receipt_path),
                                    "bytes": index_receipt_bytes, "sha256": index_receipt_sha},
            "audit_outer_receipt": {"path": str(outer_receipt_path),
                                    "bytes": outer_receipt_bytes, "sha256": outer_receipt_sha},
            "family_index": {"path": str(index_path), "bytes": index_bytes,
                             "sha256": index_sha},
            "scopes": scopes, "scratch_bytes_cap": 128 << 20,
            "output_total_bytes_cap": 16 << 20, "output_dir": str(root / "output"),
            "resource_admission": {"raw_headroom_min_bytes": 17 << 30,
                "effective_headroom_min_bytes": 32 << 30,
                "address_space_limit_bytes": 512 << 20,
                "owned_tree_rss_limit_bytes": 512 << 20,
                "scratch_file_limit_bytes": 512 << 20,
                "sqlite_cache_bytes": 32 << 20,
                "minimum_free_bytes": 3 << 30}}
        plan_path = root / "plan.json"
        plan_bytes, plan_sha = write_json(plan_path, plan)
        return plan_path, plan_sha, samples_by_scope

    def test_three_records_two_packs_plus_padding_joins_by_true_sample_id(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-positive-") as temp:
            plan_path, plan_sha, sample_ids = self._build_fixture(Path(temp) / "fixture")
            result = produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)
            self.assertEqual(result["status"], "PRODUCED_HASH_FRAME_NOT_LABELS")
            self.assertFalse(result["release_eligible"])
            row = next(x for x in result["scopes"] if (x["stage"], x["split"]) == ("8k", "train"))
            self.assertEqual(row["rows"], 3)
            self.assertEqual(row["pointer_ledger_shard_count"], 1)
            lines = Path(row["frame_path"]).read_bytes().splitlines()
            self.assertEqual(len(lines), 3)
            frame_rows = [json.loads(line) for line in lines]
            self.assertTrue(all(row["schema"] == FRAME_SCHEMA for row in frame_rows))
            self.assertEqual([row["sample_id_sha256"] for row in frame_rows],
                             sorted(sample_ids["8k/train"]))
            pointer_rows = self._read_pointer_shards(row)
            self.assertEqual(len(pointer_rows), 3)
            expected_assets = sorted({h("asset-8k/train-a"), h("asset-8k/train-b")})
            expected_set_sha = sha(_canonical(expected_assets))
            self.assertTrue(all("sample_id_sha256" in row for row in pointer_rows))
            self.assertTrue(all("source_file_id" in row
                                and "source_relative" not in row
                                and "source_file_sha256" not in row
                                and "candidate_asset_sha256s" not in row
                                for row in pointer_rows))
            candidate_lines = Path(row["source_asset_candidate_catalog_path"]).read_bytes().splitlines()
            candidate_rows = [json.loads(line) for line in candidate_lines]
            # Select by the semantically scoped key present in the candidate
            # catalog. Assert the source hash separately so this fixture fails
            # on an output-shape regression instead of obscuring it as a
            # StopIteration from a field/selector mismatch.
            selected = next(x for x in candidate_rows
                            if x.get("stratum_id") == "source:shared-source|8k/train")
            self.assertEqual(selected.get("source_id_sha256"), h("shared-source"))
            self.assertEqual(selected["candidate_asset_sha256s"], expected_assets)
            self.assertEqual(selected["candidate_asset_set_sha256"], expected_set_sha)
            self.assertEqual(selected["asset_binding_status"], "GROUP_CANDIDATES_NOT_ROW_ATTRIBUTION")
            self.assertEqual(selected["teacher_status"], "unknown")
            source_file_lines = Path(row["source_file_catalog_path"]).read_bytes().splitlines()
            source_file_catalog = [json.loads(line) for line in source_file_lines]
            self.assertEqual(len(source_file_catalog), row["source_file_catalog_rows"])
            self.assertEqual(sha(b"\n".join(source_file_lines) + b"\n"),
                             row["source_file_catalog_sha256"])
            self.assertTrue(all(item["source_asset_sha256"] is None
                                and item["asset_binding_status"] == "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ"
                                and item["teacher_status"] == "unknown"
                                and item["scope_source_candidate_asset_set_sha256"] == expected_set_sha
                                for item in source_file_catalog))
            by_id = {x["sample_id_sha256"]: x for x in pointer_rows}
            file_by_id = {x["source_file_id"]: x for x in source_file_catalog}
            self.assertEqual((by_id[sample_ids["8k/train"][0]]["pack_index_0based"],
                              by_id[sample_ids["8k/train"][0]]["sample_index_0based"]), (0, 0))
            self.assertEqual((by_id[sample_ids["8k/train"][1]]["pack_index_0based"],
                              by_id[sample_ids["8k/train"][1]]["sample_index_0based"]), (0, 1))
            self.assertEqual((by_id[sample_ids["8k/train"][2]]["pack_index_0based"],
                              by_id[sample_ids["8k/train"][2]]["sample_index_0based"]), (1, 0))
            self.assertEqual(file_by_id[by_id[sample_ids["8k/train"][0]]["source_file_id"]]["source_file_sha256"],
                             h("source-file-8k/train-part-0"))
            self.assertEqual(file_by_id[by_id[sample_ids["8k/train"][1]]["source_file_id"]]["source_file_sha256"],
                             h("source-file-8k/train-part-0"))
            self.assertEqual(file_by_id[by_id[sample_ids["8k/train"][2]]["source_file_id"]]["source_file_sha256"],
                             h("source-file-8k/train-part-1"))
            self.assertEqual(len({file_by_id[x["source_file_id"]]["source_relative"]
                                  for x in pointer_rows}), 2)
            candidate_by_id = {item["source_id_sha256"]: item for item in candidate_rows}
            for pointer_row in pointer_rows:
                source_file = file_by_id[pointer_row["source_file_id"]]
                self.assertEqual(source_file["source_id_sha256"], h("shared-source"))
                self.assertEqual(source_file["scope_source_candidate_asset_set_sha256"],
                                 candidate_by_id[source_file["source_id_sha256"]]
                                 ["candidate_asset_set_sha256"])
                self.assertEqual(source_file["scope"], "8k/train")
            self.assertEqual(
                [(by_id[sample_ids["8k/train"][i]]["source_byte_offset"],
                  by_id[sample_ids["8k/train"][i]]["source_line_bytes"])
                 for i in range(3)], [(0, 16), (16, 16), (0, 16)])
            roster_raw = Path(row["pack_roster_path"]).read_bytes()
            roster_lines = roster_raw.splitlines(keepends=True)
            offsets, cursor = [], 0
            for raw_line in roster_lines:
                offsets.append((cursor, len(raw_line)))
                cursor += len(raw_line)
            for sample_id, pack_index, sample_index in (
                    (sample_ids["8k/train"][0], 0, 0),
                    (sample_ids["8k/train"][1], 0, 1),
                    (sample_ids["8k/train"][2], 1, 0)):
                pointer_row = by_id[sample_id]
                self.assertEqual((pointer_row["roster_line_byte_offset"],
                                  pointer_row["roster_line_bytes"]), offsets[pack_index])
                line = json.loads(roster_lines[pack_index])
                self.assertEqual(line["sample_ids"][sample_index], sample_id)

    def test_pointer_ledger_shards_preserve_order_rows_and_catalog_locators(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-shard-positive-") as temp:
            plan_path, plan_sha, sample_ids = self._build_fixture(Path(temp) / "fixture")
            # The production limit stays fixed at 64 MiB. Patching only this
            # constant forces a rollover with three synthetic rows.
            with mock.patch.object(producer, "MAX_POINTER_SHARD_BYTES", 1000):
                result = produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)
            row = next(x for x in result["scopes"]
                       if (x["stage"], x["split"]) == ("8k", "train"))
            self.assertEqual(row["pointer_ledger_shard_count"], 2)
            self.assertTrue(all(shard["bytes"] <= 1000
                                for shard in row["pointer_ledger_shards"]))
            pointers = self._read_pointer_shards(row)
            ids = [pointer["sample_id_sha256"] for pointer in pointers]
            self.assertEqual(ids, sorted(sample_ids["8k/train"]))
            self.assertEqual(len(ids), len(set(ids)))
            catalog_raw = Path(row["source_file_catalog_path"]).read_bytes()
            self.assertEqual(sha(catalog_raw), row["source_file_catalog_sha256"])
            catalog_rows = [json.loads(line) for line in catalog_raw.splitlines()]
            catalog = {item["source_file_id"]: item for item in catalog_rows}
            self.assertEqual(len(catalog), 2)
            for pointer in pointers:
                self.assertIn(pointer["source_file_id"], catalog)
                source_entry = catalog[pointer["source_file_id"]]
                self.assertEqual(source_entry["scope"], "8k/train")
                self.assertTrue(source_entry["source_relative"].startswith("sft/8k/train/"))
                self.assertEqual(source_entry["source_asset_sha256"], None)
                self.assertEqual(source_entry["asset_binding_status"],
                                 "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ")
                self.assertEqual(source_entry["teacher_status"], "unknown")
                self.assertGreaterEqual(pointer["scope_ordinal_1based"], 1)
                self.assertGreater(pointer["source_line_bytes"], 0)
                self.assertGreaterEqual(pointer["source_byte_offset"], 0)
                self.assertGreaterEqual(pointer["roster_line_byte_offset"], 0)
                self.assertGreater(pointer["roster_line_bytes"], 0)
            self.assertEqual(row["pointer_ledger_min_sample_id_sha256"], ids[0])
            self.assertEqual(row["pointer_ledger_max_sample_id_sha256"], ids[-1])

    def test_duplicate_roster_id_rejected_within_scope(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-duplicate-id-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(Path(temp) / "fixture", duplicate_sample=True)
            with self.assertRaisesRegex(FrameBuildError, "DUPLICATE_SAMPLE"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_prompt_family_rows_not_one_rejected(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-family-rows-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(Path(temp) / "fixture", duplicate_prompt=True)
            with self.assertRaisesRegex(FrameBuildError, "PROMPT_DUPLICATE"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_missing_explicit_source_mapping_rejected(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-registry-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(Path(temp) / "fixture", omit_registry_source=True)
            with self.assertRaisesRegex(FrameBuildError, "REGISTRY"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_ordinal_and_pointer_boundaries_rejected(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-ordinal-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(Path(temp) / "fixture", bad_ordinal=True)
            with self.assertRaisesRegex(FrameBuildError, "SCOPE_ORDINAL"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)
        with tempfile.TemporaryDirectory(prefix="hash-frame-pointer-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(Path(temp) / "fixture", bad_pointer=True)
            with self.assertRaisesRegex(FrameBuildError, "POINTER_RANGE"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_binding_asset_set_must_match_rights_inventory(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-asset-binding-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "fixture", bad_asset_binding=True)
            with self.assertRaisesRegex(FrameBuildError, "RIGHTS_SCOPE_ASSET_COVERAGE"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_missing_rights_asset_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-missing-rights-asset-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "fixture", omit_rights_asset=True)
            with self.assertRaisesRegex(FrameBuildError, "RIGHTS_SOURCE_ROW_COUNT_MISMATCH"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_outer_audit_receipt_must_bind_the_aggregate(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-outer-receipt-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "fixture", bad_outer_receipt=True)
            with self.assertRaisesRegex(FrameBuildError, "AUDIT_OUTER_BINDING"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_direct_binder_payload_shape_and_status_are_required(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-binding-status-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "bad-status", bad_binding_status=True)
            with self.assertRaisesRegex(FrameBuildError, "SCOPE_BINDING_PAYLOAD_STATUS"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)
        with tempfile.TemporaryDirectory(prefix="hash-frame-binding-envelope-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "legacy-envelope", legacy_binding_envelope=True)
            with self.assertRaisesRegex(FrameBuildError, "SCOPE_BINDING_ROW_SCHEMA"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)

    def test_curation_file_pointer_cannot_cross_scope(self):
        with tempfile.TemporaryDirectory(prefix="hash-frame-cross-scope-file-") as temp:
            plan_path, plan_sha, _ = self._build_fixture(
                Path(temp) / "fixture", bad_source_scope=True)
            with self.assertRaisesRegex(FrameBuildError, "SOURCE_RELATIVE_SCOPE"):
                produce_hash_frame(plan_path, expected_plan_sha256=plan_sha)


if __name__ == "__main__":
    unittest.main()
