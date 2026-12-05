import importlib.util
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('science_parquet_reader',ROOT/'sft/scripts/science_parquet_reader.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows=[{'input':f'问题 {i}\nquoted " input','output':f'<think>reason {i}</think>\nfinal','expected_answer':str(i)} for i in range(23)]
    path=tmp_path/'source.parquet';pq.write_table(pa.Table.from_pylist(rows),path,row_group_size=5)
    return path,rows


@pytest.mark.parametrize('start',[0,1,4,5,6,19,20,22,23])
def test_every_cursor_boundary_returns_exact_unmodified_suffix(tmp_path,start):
    path,rows=fixture(tmp_path)
    assert list(m.iter_parquet_rows(path,start_row=start,batch_size=4))==rows[start:]


@pytest.mark.parametrize('start',[-1,24,True,1.5])
def test_invalid_resume_cursor_is_not_silently_clamped(tmp_path,start):
    path,rows=fixture(tmp_path)
    with pytest.raises(ValueError):list(m.iter_parquet_rows(path,start_row=start))


def test_io_options_and_reader_lifetimes_are_explicit_and_nonoverlapping(tmp_path,monkeypatch):
    import pyarrow.parquet as pq
    path,rows=fixture(tmp_path);real=pq.ParquetFile;active=0;opens=[]
    class Tracked:
        def __init__(self,*args,**kwargs):
            nonlocal active
            assert kwargs=={'pre_buffer':False,'buffer_size':1<<20,'memory_map':False}
            assert active==0;self.reader=real(*args,**kwargs);active+=1;opens.append(kwargs)
        def __enter__(self):return self.reader
        def __exit__(self,*args):
            nonlocal active
            self.reader.close();active-=1
    monkeypatch.setattr(pq,'ParquetFile',Tracked)
    assert list(m.iter_parquet_rows(path))==rows
    assert active==0 and len(opens)==6  # metadata + five independently closed groups


def test_consumer_close_closes_live_reader_and_runs_group_finalizer(tmp_path):
    path,rows=fixture(tmp_path);events=[]
    iterator=m.iter_parquet_rows(path,observer=events.append);assert next(iterator)==rows[0];iterator.close()
    assert events[-1]['event']=='row_group_closed'


def test_source_mutation_during_stream_fails_completion(tmp_path):
    path,rows=fixture(tmp_path);iterator=m.iter_parquet_rows(path)
    assert next(iterator)==rows[0]
    import os
    before=path.stat();os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='changed'):list(iterator)
