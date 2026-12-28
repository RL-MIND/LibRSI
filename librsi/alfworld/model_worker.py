"""Dedicated-GPU local inference worker; never connects to a shared model service."""
import contextlib
import json
import sys
import time
import traceback


def generation_budget(request, prompt_tokens):
    """Validate each call's output reservation against the frozen context cap."""
    budget, maximum = request['max_new_tokens'], request['max_length']
    if (type(budget) is not int or budget < 1 or type(maximum) is not int or maximum < 1
            or type(prompt_tokens) is not int or prompt_tokens < 0):
        raise ValueError('Invalid local inference token budget')
    if prompt_tokens + budget > maximum:
        raise ValueError('Local inference context exceeds frozen maximum length')
    return budget


def main():
    model = tokenizer = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                import torch
                if request['op'] == 'load':
                    from .campaign import bootstrap
                    bootstrap()
                    from modeling.device import memory_requirement, wait_for_local_gpu, load_single_gpu
                    from modeling.architecture import validate_weights
                    from modeling.initialization import verify
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    verify(request['initialization'])
                    validate_weights(request['base'], request['base_name'])
                    required = memory_requirement(request['base'], request['min_free_mb'], request['reserve_mb'])
                    wait_for_local_gpu(torch.cuda, required, 0)
                    tokenizer = AutoTokenizer.from_pretrained(request['base'], local_files_only=True)
                    model = load_single_gpu(AutoModelForCausalLM, request['base'], torch.bfloat16)
                    if request['initialization']['adapter_path']:
                        from peft import PeftModel
                        model = PeftModel.from_pretrained(model, request['initialization']['adapter_path'])
                    model.eval()
                    identity = request['model']
                    result = {'model': identity}
                elif request['op'] == 'complete':
                    if model is None or request['model'] != identity:
                        raise ValueError('Worker model identity mismatch')
                    text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
                    encoded = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda:0')
                    count = encoded['input_ids'].shape[1]
                    output_budget = generation_budget(request, count)
                    torch.manual_seed(request['seed'])
                    settings = {'max_new_tokens': output_budget,
                                'do_sample': request['temperature'] > 0,
                                'pad_token_id': tokenizer.pad_token_id or tokenizer.eos_token_id}
                    if settings['do_sample']:
                        settings['temperature'] = request['temperature']
                    began = time.monotonic()
                    with torch.inference_mode():
                        generated = model.generate(**encoded, **settings)[0, count:]
                    eos = model.generation_config.eos_token_id
                    eos = eos if isinstance(eos, list) else [eos]
                    result = {'model': identity, 'message': {'role': 'assistant',
                        'content': tokenizer.decode(generated, skip_special_tokens=True)},
                        'usage': {'prompt_tokens': count, 'completion_tokens': len(generated),
                                  'finish_reason': 'stop' if len(generated) and generated[-1].item() in eos else 'length',
                                  'seconds': time.monotonic() - began}}
                else:
                    raise ValueError('Unknown model-worker operation')
            print(json.dumps(result), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'error': type(exc).__name__ + ': ' + str(exc)}), flush=True)


if __name__ == '__main__':
    main()
