# Zero-data RSS and `ru_maxrss` control (2026-12-09)

## Scope and artifacts

This is a zero-data infrastructure control for the process-accounting question
in P074. It reads no dataset, cold database, tokenizer, model, checkpoint, GPU
or pretraining asset, and makes no source/environment change. The only inputs
to admission were the existing CPU memory guard/config and live cgroup memory
accounting. The child performed a bounded 16 MiB bytearray touch/release and
then `exec`'d the same Python process into a mode that only read `/proc` and
`resource` counters.

The versioned controller is
`/opt/yuformer-build/diagnose_ru_maxrss_exec_zero_data_20261209_v1.py`
(SHA-256 `74f41a58aae8024df35088e6aa03f4b9a289126e1404d9ee263fff642e3cfe5f`).
It used the original memory-guard implementation
(`sft/scripts/orchestrate_posttrain_cpu_pipeline.py`, SHA-256
`a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499`) and
the existing post-train CPU config (SHA-256
`93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232`).
The small controller receipt is
`/opt/yuformer-build/ru_maxrss_exec_zero_data_20261209_v1.json` (SHA-256
`eae79d4ddf6554d0cd948d19c0c9d57d13af72948c548b34be28bbbaabe99048`); child
observations are in
`/opt/yuformer-build/ru_maxrss_exec_zero_data_20261209_v1.log` (SHA-256
`f875b7f75203e2dfac6d8698d5d80734a66f6cb5ee24c46c10fdabacaf657400`).

The controller ran at nice 15 with CUDA hidden and OMP/OpenBLAS set to one. It
waited for the original raw-16-GiB/effective-32-GiB guard **and** a 1 GiB extra
raw reserve. At first observation raw headroom was 16,253,382,656 bytes, so it
waited without starting a child. Admission later passed with raw headroom
22,648,467,456 bytes and effective headroom 39,828,336,640 bytes. The child
was limited to 128 MiB `RLIMIT_AS`, had an explicit 128 MiB current-RSS kill
cap, and touched at most 16 MiB of payload. Child PID/start ticks were
1271572/1201084709. The child returned 0; after retrieving the retained exec
session once, the outer controller exit was also confirmed as 0.

An initial detached `nohup` launch did not establish a controller: PID 1271113
was later observed as a zombie, its controller log was empty, no marker or
child was created. That attempt is preserved as a failed launch observation,
not as diagnostic evidence. The subsequently managed exec session produced
the receipt/log above.

## Observed accounting

On Linux, the child converted `resource.getrusage(RUSAGE_SELF).ru_maxrss` from
KiB to bytes. It converted `/proc/self/status` `VmRSS`, `VmHWM`, and `VmSize`
from KiB to bytes. The observations were:

| Point | `/proc` VmRSS | `/proc` VmHWM | `ru_maxrss` | VmSize |
|---|---:|---:|---:|---:|
| Child startup, before allocation | 15,290,368 B | 15,290,368 B | 16,052,224 B | 22,093,824 B |
| After touching 16 MiB payload | 32,358,400 B | 32,358,400 B | 32,358,400 B | 38,875,136 B |
| After releasing payload, before exec | 15,626,240 B | 32,358,400 B | 32,358,400 B | 22,093,824 B |
| Same PID after exec | 15,327,232 B | 15,327,232 B | 32,358,400 B | 22,007,808 B |

The child observed `RLIMIT_AS` as unlimited before applying the experiment's
128 MiB soft/hard limit; after exec the same limit remained 134,217,728 bytes.
The process PID stayed 1271572 across exec. Thus this controlled example shows
that a `ru_maxrss` high-water value from before exec can remain visible after
exec even though post-exec current RSS and `/proc` VmHWM are near the new
process image's footprint. Releasing the payload also lowered current RSS but
left the pre-exec VmHWM and `ru_maxrss` high-water values elevated.

The independent controller polled the child's current RSS and VmHWM every
50 ms for about 51 ms. Its largest sample was 5,169,152 bytes for both, below
the child-internal 32,358,400-byte allocation observation. This is a concrete
sampling miss: a short-lived peak can occur between external polls. The
controller also enforced a 128 MiB current-RSS kill threshold while it was
polling; the child's internal measured high-water during the known controlled
allocation was 32,358,400 bytes, below that threshold. `RLIMIT_AS` is a virtual
address-space cap, not an RSS limit. These observations do **not** amount to a
continuous OS-level RSS guard or a proof that arbitrary worker trees stay below
128 MiB.

## Interpretation and limits

This establishes a real, same-PID exec control in which process-lifetime
`ru_maxrss` retained an earlier high-water value while post-exec current RSS
and `/proc` VmHWM did not. It makes counter-history a plausible source of
disagreement between resource reports, but it does **not** uniquely diagnose
the historical P074 failure or reproduce its workload, process tree, polling,
or accounting path. Historical P074's 747,388 KiB remains unqualified; this
control does not retroactively turn it into an RSS pass or identify its root
cause. The control also does not test dataset, model, DCP, multi-rank, GPU, or
production execution memory behavior.
