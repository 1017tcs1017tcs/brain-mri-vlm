"""One checkpoint loader for the benchmark, profiler and frozen test evaluation."""


def load_merged(checkpoint, cfg):
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    precision = cfg.get('weight_precision', 'fp16')
    kwargs = dict(local_files_only=True, dtype=torch.float16,
                  attn_implementation=cfg['attention'], use_safetensors=True)
    if precision == 'int8':
        quant = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == 'nf4':
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    elif precision == 'fp16':
        quant = None
    else:
        raise ValueError('Expected fp16, int8 or nf4')
    if quant is not None:
        kwargs.update(quantization_config=quant, device_map={'': torch.cuda.current_device()})
    model = AutoModelForImageTextToText.from_pretrained(checkpoint, **kwargs)
    if quant is None:
        model.to('cuda')
    model.eval()
    if any(hasattr(m, 'lora_A') for m in model.modules()):
        raise ValueError('Expected merged weights with no adapters')
    device = torch.device('cuda', torch.cuda.current_device())
    if any(p.device != device for p in model.parameters()):
        raise ValueError(f'Expected all parameters on {device}')
    layers = {name:type(m).__name__ for name,m in model.named_modules()
              if type(m).__name__ in ('Linear8bitLt','Linear4bit')}
    fp16 = all(p.dtype == torch.float16 for p in model.parameters())
    if quant is None:
        if layers or not fp16:
            raise ValueError('Expected plain FP16 weights')
    elif set(layers.values()) != {'int8':{'Linear8bitLt'}, 'nf4':{'Linear4bit'}}[precision]:
        raise ValueError('Quantized linear layers differ from requested precision')
    return model, dict(weight_precision=precision, model_class=type(model).__name__,
                       all_parameters_fp16=fp16, parameter_device=str(device), remaining_lora_modules=0,
                       quantized_modules=layers, quantization_config=quant.to_dict() if quant else None)
