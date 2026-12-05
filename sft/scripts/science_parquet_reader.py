"""Explicit bounded-I/O Parquet row-group lifecycle for large string sources.

PyArrow26 defaults pre_buffer=True; output batch size does not bound buffered
column chunks. Keep pre_buffer=False, buffered column reads and per-group file
ownership explicit. Yield Python rows so consumers cannot pin Arrow batches.
"""
from pathlib import Path

IO_BUFFER_BYTES = 1 << 20


def iter_parquet_rows(path, *, start_row=0, batch_size=4, observer=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if type(start_row) is not int or start_row < 0 or type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError('invalid bounded Parquet cursor/batch geometry')
    path = Path(path)
    before = path.stat()
    stamp = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    kwargs = dict(pre_buffer=False, buffer_size=IO_BUFFER_BYTES, memory_map=False)
    with pq.ParquetFile(path, **kwargs) as metadata_file:
        total = metadata_file.metadata.num_rows
        group_rows = [metadata_file.metadata.row_group(i).num_rows for i in range(metadata_file.num_row_groups)]
    if start_row > total or sum(group_rows) != total:
        raise ValueError('Parquet cursor/footer row count mismatch')
    emitted, base = 0, 0
    for group, expected in enumerate(group_rows):
        if base+expected <= start_row:
            base += expected
            continue
        skipped = max(0, start_row-base)
        consumed = 0
        if observer:observer({'event':'row_group_open','group':group,'base_row':base,'expected_rows':expected,'skip_rows':skipped,
            'arrow_allocated_bytes':pa.total_allocated_bytes()})
        reader = None
        try:
            with pq.ParquetFile(path, **kwargs) as reader:
                if reader.metadata.num_rows != total or reader.metadata.row_group(group).num_rows != expected:
                    raise ValueError('Parquet footer changed between groups')
                for batch in reader.iter_batches(batch_size=batch_size, row_groups=[group], use_threads=False):
                    size = batch.num_rows
                    if consumed+size > skipped:
                        # Slice before to_pylist; resume can start inside a
                        # batch or group without replaying committed rows.
                        offset = max(0, skipped-consumed)
                        for row in batch.slice(offset).to_pylist():
                            emitted += 1
                            yield row
                    consumed += size
                    del batch
            if consumed != expected:
                raise ValueError('Parquet group parsed row count mismatch')
        finally:
            reader = None
            if observer:observer({'event':'row_group_closed','group':group,'consumed_rows':consumed,
                'emitted_rows':emitted,'arrow_allocated_bytes':pa.total_allocated_bytes()})
        base += expected
    after = path.stat()
    if emitted != total-start_row or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != stamp:
        raise ValueError('Parquet source/cursor coverage changed')
