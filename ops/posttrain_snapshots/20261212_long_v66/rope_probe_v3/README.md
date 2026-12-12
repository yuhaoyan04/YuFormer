# YuFormer production RoPE CPU probe (prepared, not run)

This is a source-only preparation. `rope_probe.py` has not been imported or
executed. It calls the production `precompute_rope_freqs` and `apply_rope`
functions from `yuformer_model.attention`; it does not instantiate the 1.5166B
parameter decoder, attention modules, optimizer, data loader, or checkpoint.

## Source trace and findings

The TorchTitan adapter copy `source-00.py` imports `GQAAttention` and
`precompute_rope_freqs` from `yuformer_model.attention` (lines 11–14). Its
`init_states` calls precompute with the model config's head dimension, maximum
sequence length, base, and percent, then assigns the tables to the core on the
buffer device (lines 69–81). Adapter `forward` passes those tables and optional
`position_ids` to every research `TransformerBlock` (lines 95–108).

The research decoder copy `source-06.py` constructs tables with the same
function at lines 44–51 and its normal forward passes them to every layer at
lines 102–105. `source-07.py` passes tables and `position_ids` to its attention
module at lines 41–45. The actual `GQAAttention.forward` in `source-04.py`
calls `apply_rope` on both Q and K at lines 240–242. Thus the function probed
is on the adapter's production execution path, not an unused alternate.

In `source-05.py:44–53`, `head_dim=hidden_size//num_heads` and rotary dim is
`int(head_dim*rope_percent)`, rounded down when odd. The supplied stage YAMLs
specify hidden 2560, 40 heads, percent .334, base 5,000,000; therefore
head_dim=64, pre-round dimension=21, rotary dimension=20 (10 pairs), and 44
pass-through dimensions. The 4K, 16K, and 64K files each set corresponding
maximum sequence length (sources 09, 10, 11). Production precompute in
`source-04.py:71–84` uses float32 `arange(0, rot_dim, 2)`, exponent
`-index/rot_dim`, positions as float32, outer product, then cosine/sine.
This confirms the static inventory formula: denominator is 20, not 64.
`apply_rope` indexes full position rows when `position_ids` is given, casts
cos/sin to the input dtype, splits x into first and second 10-wide halves,
rotates those halves and concatenates the resulting vectors in split-half
order; trailing 44 dims are concatenated unchanged (`source-04.py:87–112`, with
`torch.stack(..., dim=-2).flatten(-2)` at line 109). Thus pair norm checks pair
dimensions 0:10 with 10:20; adjacent even/odd dimensions are not the pairs.
When IDs are omitted it slices
table rows `0..S-1` (`95–96`).

The static inventory `source-12.json` correctly describes Float64 mathematics
applied to the FP32-generation formula and explicitly does not claim tensor
parity/runtime capability. This probe measures actual production FP32 table
generation and FP32/BF16 apply against independent Complex128 math. The
reference consumes the same generated input values after conversion to
Float64, multiplies complex values by `cos+i*sin`, concatenates real and
imaginary halves in production split-half layout, and retains output in
Float64; reported errors therefore include production
table precision, operation precision, and BF16 output rounding where
applicable. Any nonzero difference is a measurement, not by itself a defect;
no numerical pass threshold is predeclared. Four small synthetic reference
checks assert shape, zero-phase identity, exact quarter-turn split-half layout,
and pair-norm invariance. Other output
fields are measurements of this CPU invocation. Explicit position IDs are
synthetic probe inputs only: they do not establish actual training positions.
There is no claim about GPU application, kernels, retrieval, or context
capability.

## V2 reference-convention correction

V2 was executed by the root reviewer and showed finite outputs,
pass-through/index invariants, but very large reference deltas and pair-norm
deltas. Those observations are preserved in V2; its expected output used an
adjacent-pair interleaved convention inconsistent with the pinned production
source's split-half output. They indicate a diagnostic reference-layout bug,
not a production RoPE defect. V3 corrects the reference via independent
Complex128 multiplication and correct split-half norm pairing. The pinned
production attention source remains source-04 SHA-256
`b31d54b58da6e70c4ca6ddf0565450259294f6d8f615857d498be313b99f78a6`.
V2 observations are not reclassified as V3 results or a production failure.

## Runner prerequisites and limits

Before execution, the root runner must verify the provided source-pin closure
for all dependencies and expose the pinned research package source root as
`PYTHONPATH` (the directory containing `yuformer_model/`, corresponding to
`YuFormer/model/src` in the manifest's origin metadata). The module import is
`from yuformer_model.attention import apply_rope, precompute_rope_freqs`.
This preparation deliberately did not follow origin paths, inspect runtime
state, or verify the environment. Do not import the TorchTitan adapter: its
class construction would build the full model. The source trace establishes
that the called functions are the adapter's actual function dependencies.

Use CPU only, hide CUDA, limit BLAS/OpenMP to one thread, `nice 15`, an isolated
4 GiB tree and 16 GiB address-space cap as supplied by the user. The largest
table is 65,536 x 10 float32 per cosine/sine table. Probe tensors are only the
selected positions and two tiny heads. No attention forward/kernel, full
model, optimizer, DCP, data, GPU, or tests are run here.

Output separates source config values from measurements made by the CPU
invocation. BF16 quantization and angle calculation at high
positions can produce nonzero error; inspect it against the analytic reference
and report exact observed values, without retrofitting thresholds or claiming
64K qualification. The probe source has not been run or tested.
