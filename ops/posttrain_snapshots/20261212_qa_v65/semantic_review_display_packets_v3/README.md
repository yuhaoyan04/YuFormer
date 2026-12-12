# In-memory semantic projection display packets — V3

This is a source-only candidate for preventing a bounded tool display from
silently being mistaken for a complete multi-message projection. It accepts an
already parsed `semantic_projection_v1` object and returns canonical manifest
bytes plus canonical packet bytes. It does not open files, print, call a tool,
read a projection, or wait for input.

## API

`packetize_projection(projection, packet_byte_cap=4096)` returns a dictionary
with `manifest`, `manifest_bytes`, and an ordered tuple `packets`. Caller caps
must be integers from 128 through 8192 bytes. The default is 4096 bytes. Each
packet is independently canonical JSON and carries projection, manifest,
identity, index/count, role, message index, code-point range, and content
digests. The manifest records every message's role, code-point and UTF-8 byte
lengths, full-content SHA256, and complete packet ranges.

`reconstruct_projection(manifest_bytes, packet_bytes,
expected_projection_sha256=..., packet_byte_cap=None)` requires the caller's
independently trusted projection SHA; it does not treat the manifest's
self-digest as source authentication. It checks canonical JSON, digest and identity bindings, packet count/order,
contiguous non-overlapping ranges, message lengths/digests, total bounds, then
reconstructs the exact projection. Missing, extra, duplicated, reordered,
truncated, tampered, or cross-identity packets fail closed.

Offsets count Unicode code points, not UTF-8 bytes. Newlines, backslashes,
quotes, and empty message contents are preserved. Invalid Unicode scalar data,
oversized roles/metadata/messages, excessive message or packet counts, and
total-size amplification are rejected. Empty messages are represented by a
zero-length message entry with no packet ranges.

## Display limitation

The byte cap applies to each serialized packet, not to a downstream tool's
combined display. A consumer must retain all returned packets and run
`reconstruct_projection` on the complete sequence. It must compare the
reconstructed projection and manifest digests before treating the display as
complete. This module cannot detect a tool truncating visible output by itself.

The V2 packetizer enforces the aggregate 8 MiB wire budget incrementally:
after serializing each packet it checks the prospective total before appending
that packet to the return collection. This avoids materializing the rest of an
oversized packet set after the limit is known to be exceeded. A final aggregate
invariant remains as a defensive check.

## Scope and status

Only synthetic source fixtures are included. The V2 packetizer is byte-identical
in V3; V3 corrects its serialization spy to count only final packet encoding.
V2 was not executed: static review found its spy also counted the packet-hash
body serialization. V3 tests were not run, and the module was not imported or
compiled. V1's isolated tests do not qualify V2 or V3. Source hashes and the
V2/V1/review input pins are in `SOURCE_PINS.json`. This candidate is not wired
to a private projection reader or the semantic-review controller.
