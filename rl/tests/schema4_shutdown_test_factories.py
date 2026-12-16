"""Source-bound synthetic reward barrier; no mutable referenced globals."""

def barrier_reward_function(spec, response_ids, terminated):
    import os
    if type(spec) is not dict or type(spec.get("task_id")) is not str:
        raise ValueError("expected the real immutable task spec")
    prompt_id = spec.get("prompt_id")
    prefix = "tiny-prompt-shutdown|"
    if type(prompt_id) is not str or not prompt_id.startswith(prefix):
        raise ValueError("unexpected synthetic shutdown prompt")
    stem = prompt_id[len(prefix):]
    if not stem or "|" in stem:
        raise ValueError("shutdown prompt must bind one common FIFO stem")
    entered_fifo, release_fifo = stem + ".entered", stem + ".release"
    pid = os.getpid()
    with open(f"/proc/{pid}/stat", encoding="ascii") as f:
        raw = f.read(8193)
    if len(raw) > 8192:
        raise ValueError("self process identity exceeds bound")
    start = raw[raw.rfind(")") + 1:].split()[19]
    marker = release_fifo + "." + spec["task_id"] + "." + str(pid) + "." + start + ".seen"
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    except FileExistsError:
        first = False
    else:
        os.close(fd)
        first = True
    if first:
        fd = os.open(entered_fifo, os.O_WRONLY | os.O_CLOEXEC)
        try:
            if os.write(fd, b"E") != 1:
                raise OSError("short entered-FIFO write")
        finally:
            os.close(fd)
        fd = os.open(release_fifo, os.O_RDONLY | os.O_CLOEXEC)
        try:
            if os.read(fd, 1) != b"R":
                raise OSError("missing reward release token")
        finally:
            os.close(fd)
    return float(bool(response_ids) and type(response_ids[0]) is int and (response_ids[0] & 1))
