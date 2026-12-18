"""Pure standard-library policy for native evaluator forward precision."""

def resolve_forward_precision(config, requested='training'):
    if type(requested) is not str or requested not in ('training','fp32_autocast'):
        raise ValueError('E_FORWARD_PRECISION_OPTION')
    if type(config) is not dict:
        raise ValueError('E_TRAINING_CONFIG')
    train=config.get('train')
    if type(train) is not dict or 'bf16' not in train:
        raise ValueError('E_TRAINING_BF16_MISSING')
    bf16=train['bf16']
    if type(bf16) is not bool:
        raise ValueError('E_TRAINING_BF16_TYPE')
    if requested=='training':
        dtype='bfloat16' if bf16 else 'float32'
        return {'requested':requested,'training_bf16':bf16,
            'resolved_parameter_dtype':dtype,'autocast_enabled':bf16,
            'parameter_dtype_matches_training':True,'policy_status':'TRAINING_PARAMETER_DTYPE'}
    return {'requested':requested,'training_bf16':bf16,
        'resolved_parameter_dtype':'float32','autocast_enabled':True,
        'parameter_dtype_matches_training':not bf16,
        'policy_status':'LEGACY_FP32_AUTOCAST_EXPERIMENT'}
