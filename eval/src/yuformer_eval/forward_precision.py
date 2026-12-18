"""One-model read-only BF16 parameter conversion; synthetic CPU only in tests."""
import hashlib
import json


def _check(condition, code):
    if not condition:
        raise ValueError(code)


def convert(torch, model, *, test_only_cpu=False):
    _check(type(test_only_cpu) is bool, 'E_BF16_TEST_FLAG')
    named = list(model.named_parameters(remove_duplicate=False))
    _check(named and len(named) <= 4096, 'E_BF16_PARAM_COUNT')
    buffers_before = {n:(id(b), b.data_ptr(), b._version, tuple(b.shape), str(b.dtype), str(b.device))
                      for n,b in model.named_buffers(remove_duplicate=False)}
    aliases = {}; storages = {}; rows = []
    for name, p in named:
        _check(p.dtype == torch.float32 and p.is_contiguous() and p.numel() > 0, 'E_BF16_PARAM_LAYOUT_DTYPE')
        _check(p.device.type == ('cpu' if test_only_cpu else 'cuda'), 'E_BF16_PARAM_DEVICE')
        _check(not p.requires_grad or model.training is False, 'E_BF16_EVAL_REQUIRED')
        _check(bool(torch.isfinite(p).all().item()), 'E_BF16_NONFINITE_SOURCE')
        storage = (str(p.device), p.untyped_storage().data_ptr())
        previous = storages.setdefault(storage, id(p))
        _check(previous == id(p), 'E_BF16_DISTINCT_SHARED_STORAGE_REFUSED')
        aliases.setdefault(id(p), []).append(name)
        rows.append({'name':name, 'shape':list(p.shape), 'elements':p.numel()})
    _check(model.training is False, 'E_BF16_EVAL_REQUIRED')
    with torch.no_grad():
        done = set()
        for _, p in named:
            if id(p) not in done:
                converted = p.data.to(dtype=torch.bfloat16)
                _check(bool(torch.isfinite(converted).all().item()), 'E_BF16_NONFINITE_CONVERTED')
                p.data = converted
                done.add(id(p))
    after = list(model.named_parameters(remove_duplicate=False))
    _check([(n,id(p),tuple(p.shape)) for n,p in after] == [(n,id(p),tuple(p.shape)) for n,p in named], 'E_BF16_PARAM_IDENTITY')
    _check(all(p.dtype == torch.bfloat16 and p.device.type == ('cpu' if test_only_cpu else 'cuda') for _,p in after), 'E_BF16_AFTER')
    buffers_after = {n:(id(b), b.data_ptr(), b._version, tuple(b.shape), str(b.dtype), str(b.device))
                     for n,b in model.named_buffers(remove_duplicate=False)}
    _check(buffers_before == buffers_after, 'E_BF16_BUFFER_CHANGED')
    alias_groups = sorted(sorted(v) for v in aliases.values() if len(v)>1)
    unique = {id(param): param for _, param in named}
    unique_elements = sum(param.numel() for param in unique.values())
    encoded = json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    return {'status':'BF16_RESIDENT_PARAMETERS_NOT_PARITY_OR_QUALITY_PASS',
            'parameter_names_shapes_sha256':hashlib.sha256(encoded).hexdigest(),
            'named_parameter_entries':len(rows),'unique_parameters':len(aliases),
            'unique_parameter_elements':unique_elements,
            'forward_parameter_dtype':'torch.bfloat16','parameter_device':'cpu_test_only' if test_only_cpu else 'cuda',
            'alias_groups':alias_groups,'buffer_count':len(buffers_before),'buffer_identity_unchanged':True,
            'no_full_cpu_model':not test_only_cpu,'optimizer_updates':0}
