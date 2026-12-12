"""Synthetic-only source tests; intentionally not run in this handoff."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

_path = Path(__file__).with_name("packetizer.py")
_spec = importlib.util.spec_from_file_location("semantic_display_packetizer_candidate", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
PacketError = _module.PacketError
packetize_projection = _module.packetize_projection
reconstruct_projection = _module.reconstruct_projection
projection_digest = _module.projection_digest


def projection(messages=None):
    if messages is None:
        messages = [
            {"role": "user", "content": "Compute 2 + 2. Preserve 🎻 and backslash \\."},
            {"role": "assistant", "content": "Answer: 4."},
        ]
    return {
        "schema": "semantic_projection_v1",
        "file_index": 14,
        "filename": "synthetic-row.json",
        "sample_id": "sample-synthetic-14",
        "scope": "32k/train",
        "source_id": "synthetic-source",
        "stratum_id": "train",
        "messages": messages,
    }


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def resign(value, field):
    body = dict(value)
    body.pop(field, None)
    value[field] = hashlib.sha256(canonical(body)).hexdigest()


def restore(encoded, packets=None, *, expected_sha):
    if packets is None:
        packets = encoded["packets"]
    return reconstruct_projection(
        encoded["manifest_bytes"], packets,
        expected_projection_sha256=expected_sha,
    )


class DisplayPacketTests(unittest.TestCase):
    def test_deterministic_round_trip_multibyte_and_packet_cap(self):
        source = projection([
            {"role": "user", "content": ("a🎻\\\n" * 2400)},
            {"role": "assistant", "content": ("λ🛰️" * 1800)},
        ])
        first = packetize_projection(source, packet_byte_cap=1024)
        second = packetize_projection(source, packet_byte_cap=1024)
        self.assertEqual(first["manifest_bytes"], second["manifest_bytes"])
        self.assertEqual(first["packets"], second["packets"])
        self.assertGreater(len(first["packets"]), 2)
        self.assertTrue(all(len(packet) <= 1024 for packet in first["packets"]))
        self.assertEqual(restore(first, expected_sha=projection_digest(source)), source)
        for packet_raw in first["packets"]:
            packet = json.loads(packet_raw)
            self.assertEqual(len(packet["content"]), packet["end_codepoint"] - packet["start_codepoint"])

    def test_empty_and_all_newline_messages_are_preserved(self):
        source = projection([
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "\n" * 5000},
        ])
        encoded = packetize_projection(source, packet_byte_cap=1024)
        restored = restore(encoded, expected_sha=projection_digest(source))
        self.assertEqual(restored, source)
        self.assertEqual(restored["messages"][0]["content"], "")
        self.assertEqual(restored["messages"][1]["content"], "\n" * 5000)

    def test_missing_truncated_reordered_and_duplicate_packets_reject(self):
        source = projection([{"role": "assistant", "content": "x" * 9000}])
        expected_sha = projection_digest(source)
        encoded = packetize_projection(source, packet_byte_cap=1024)
        packets = encoded["packets"]
        with self.assertRaisesRegex(PacketError, "PACKET_MISSING"):
            restore(encoded, packets[:-1], expected_sha=expected_sha)
        with self.assertRaisesRegex(PacketError, "PACKET_ORDER_OR_COUNT"):
            restore(encoded, (packets[1], packets[0], *packets[2:]), expected_sha=expected_sha)
        with self.assertRaisesRegex(PacketError, "PACKET_EXTRA_OR_DUPLICATE"):
            restore(encoded, (*packets, packets[-1]), expected_sha=expected_sha)
        with self.assertRaises(PacketError):
            restore(encoded, (packets[0][:-1], *packets[1:]), expected_sha=expected_sha)

    def test_manifest_overlap_and_gap_fail_before_content_reconstruction(self):
        source = projection([{"role": "assistant", "content": "0123456789"}])
        encoded = packetize_projection(source, packet_byte_cap=1024)
        manifest = json.loads(encoded["manifest_bytes"])
        # Even a validly re-signed manifest cannot describe overlapping ranges.
        manifest["messages"][0]["ranges"][0]["start_codepoint"] = 1
        resign(manifest, "manifest_sha256")
        with self.assertRaisesRegex(PacketError, "RANGE_GAP_OVERLAP_OR_BOUNDS"):
            reconstruct_projection(
                canonical(manifest), encoded["packets"],
                expected_projection_sha256=projection_digest(source),
            )

    def test_packet_identity_mismatch_fails_after_valid_packet_resign(self):
        source = projection()
        encoded = packetize_projection(source, packet_byte_cap=1024)
        packets = list(encoded["packets"])
        packet = json.loads(packets[0])
        packet["identity"]["source_id"] = "other-source"
        resign(packet, "packet_sha256")
        packets[0] = canonical(packet)
        with self.assertRaisesRegex(PacketError, "PACKET_IDENTITY_MISMATCH"):
            restore(encoded, packets, expected_sha=projection_digest(source))

    def test_content_mutation_and_noncanonical_json_fail(self):
        source = projection()
        encoded = packetize_projection(source, packet_byte_cap=1024)
        packet = json.loads(encoded["packets"][0])
        packet["content"] += "x"
        # Preserve the old digest to isolate tampering from a transport truncation.
        with self.assertRaisesRegex(PacketError, "PACKET_SHA_MISMATCH"):
            restore(encoded, (canonical(packet), *encoded["packets"][1:]), expected_sha=projection_digest(source))
        with self.assertRaisesRegex(PacketError, "JSON_NOT_CANONICAL"):
            reconstruct_projection(
                encoded["manifest_bytes"] + b" ", encoded["packets"],
                expected_projection_sha256=projection_digest(source),
            )

    def test_duplicate_keys_and_unknown_manifest_fields_reject(self):
        source = projection()
        encoded = packetize_projection(source)
        with self.assertRaisesRegex(PacketError, "JSON_DUPLICATE_KEY"):
            reconstruct_projection(
                b'{"schema":"a","schema":"b"}', encoded["packets"],
                expected_projection_sha256=projection_digest(source),
            )
        manifest = json.loads(encoded["manifest_bytes"])
        manifest["unreviewed_extension"] = True
        resign(manifest, "manifest_sha256")
        with self.assertRaisesRegex(PacketError, "MANIFEST_SHAPE"):
            reconstruct_projection(
                canonical(manifest), encoded["packets"],
                expected_projection_sha256=projection_digest(source),
            )

    def test_external_projection_binding_is_required(self):
        source = projection()
        encoded = packetize_projection(source)
        with self.assertRaisesRegex(PacketError, "EXPECTED_PROJECTION_SHA_MISMATCH"):
            reconstruct_projection(
                encoded["manifest_bytes"], encoded["packets"],
                expected_projection_sha256="0" * 64,
            )

    def test_oversized_metadata_cap_and_invalid_surrogate_are_rejected(self):
        with self.assertRaisesRegex(PacketError, "ROLE_INVALID"):
            packetize_projection(projection([{"role": "r" * 129, "content": "x"}]))
        with self.assertRaisesRegex(PacketError, "PACKET_CAP_INVALID"):
            packetize_projection(projection(), packet_byte_cap=8193)
        with self.assertRaisesRegex(PacketError, "PACKET_CAP_INVALID"):
            packetize_projection(projection(), packet_byte_cap=True)
        oversized_identity = projection()
        oversized_identity["sample_id"] = "s" * 513
        with self.assertRaisesRegex(PacketError, "IDENTITY_INVALID"):
            packetize_projection(oversized_identity)
        with self.assertRaisesRegex(PacketError, "UNICODE_INVALID"):
            packetize_projection(projection([{"role": "user", "content": "bad \ud800"}]))

    def test_packet_count_and_total_projection_limits_fail_closed(self):
        too_many_messages = projection([{"role": "u", "content": ""}] * 257)
        with self.assertRaisesRegex(PacketError, "MESSAGES_INVALID"):
            packetize_projection(too_many_messages)
        oversized = projection([{"role": "u", "content": "a" * 1_000_001}])
        with self.assertRaisesRegex(PacketError, "CONTENT_INVALID"):
            packetize_projection(oversized)

    def test_total_wire_budget_stops_final_serialization_before_append_growth(self):
        source = projection([{"role": "assistant", "content": "🎻" * 8000}])
        baseline = packetize_projection(source, packet_byte_cap=1024)
        self.assertGreaterEqual(len(baseline["packets"]), 3)
        threshold = (
            len(baseline["manifest_bytes"])
            + len(baseline["packets"][0])
            + len(baseline["packets"][1])
            - 1
        )
        self.assertGreater(threshold, len(baseline["manifest_bytes"]))
        original = _module._canonical_bytes
        final_packet_serializations = 0

        def counting_canonical(value, *, limit=_module.MAX_TOTAL_WIRE_BYTES):
            nonlocal final_packet_serializations
            if (isinstance(value, dict)
                    and value.get("schema") == _module.PACKET_SCHEMA
                    and isinstance(value.get("packet_sha256"), str)
                    and value["packet_sha256"] != "0" * 64):
                final_packet_serializations += 1
            return original(value, limit=limit)

        with patch.object(_module, "MAX_TOTAL_WIRE_BYTES", threshold):
            with patch.object(_module, "_canonical_bytes", side_effect=counting_canonical):
                with self.assertRaisesRegex(PacketError, "TOTAL_WIRE_BYTES_LIMIT"):
                    packetize_projection(source, packet_byte_cap=1024)
        # Packet one fits. Packet two is serialized and rejected before append;
        # packet three and all later final packet objects are never serialized.
        self.assertEqual(final_packet_serializations, 2)


if __name__ == "__main__":
    unittest.main()
