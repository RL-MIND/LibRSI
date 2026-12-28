"""GPU-only synthetic GDN probe; loads no model weights or benchmark examples."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-config', required=True, help='Original local model config.json')
    parser.add_argument('--model-name', required=True, choices=['Qwen3.5-35B-A3B', 'Qwen3.8-27B'])
    parser.add_argument('--backend', choices=['fla', 'original'], default='fla')
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    from project_paths import initialize, output_path
    initialize()
    from common import write_json
    target = output_path(args.output)
    report = {'status': 'running', 'model': args.model_name, 'backend': args.backend,
              'model_weights_loaded': False, 'benchmark_rows_read': 0,
              'numeric_relative_l2_tolerance': .05, 'cases': [], 'started_at': time.time()}
    try:
        from controller.seed_service import inventory, eligible
        if not eligible(inventory(), {'allowed_gpus': [args.gpu], 'min_free_memory_mb': 4096}):
            raise ValueError('Probe requires an explicitly selected idle GPU; no process was stopped')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        from modeling.architecture import validate_weights
        architecture = validate_weights(Path(args.model_config).resolve().parent, args.model_name)
        report['architecture'] = architecture
        from modeling.gdn_adapter import environment_versions, structural_hash, EXPECTED_CLASS_HASH
        report['versions'] = environment_versions()
        import inspect
        import torch
        from vllm.model_executor.models import qwen3_next as model
        if structural_hash(inspect.getsource(model.ChunkGatedDeltaRule)) != EXPECTED_CLASS_HASH:
            raise ValueError('Installed GDN class differs from pinned upstream')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Expose exactly one CUDA device for the kernel probe')
        torch.cuda.set_device(0)
        # Match worker runtime scratch allocation in this standalone Triton probe.
        import triton
        def scratch_allocator(size, alignment, stream):
            storage = torch.empty(size + alignment, dtype=torch.uint8, device='cuda')
            offset = (-storage.data_ptr()) % alignment
            return storage[offset:offset + size]
        triton.set_allocator(scratch_allocator)
        use_fla = args.backend == 'fla' or torch.cuda.get_device_capability(0) != (9, 0)
        operation = model.fla_chunk_gated_delta_rule if use_fla else model.fi_chunk_gated_delta_rule
        report['selected_backend'] = 'fla' if use_fla else 'flashinfer'
        from modeling.gdn_reference import recurrent_reference, relative_error
        shape = architecture['text_config']
        hq, hv = shape['linear_num_key_heads'], shape['linear_num_value_heads']
        dk, dv = shape['linear_key_head_dim'], shape['linear_value_head_dim']
        torch.manual_seed(9187)
        for lengths in ([17], [65], [17, 65], [1024]):
            offsets = [0]
            for length in lengths: offsets.append(offsets[-1] + length)
            total = offsets[-1]
            def random(*dims): return torch.randn(*dims, device='cuda')
            q = torch.nn.functional.normalize(random(1, total, hq, dk), dim=-1).to(torch.bfloat16)
            k = torch.nn.functional.normalize(random(1, total, hq, dk), dim=-1).to(torch.bfloat16)
            v = (random(1, total, hv, dv) * .1).to(torch.bfloat16)
            g = torch.nn.functional.logsigmoid(random(1, total, hv)).to(torch.bfloat16)
            beta = random(1, total, hv).sigmoid().to(torch.bfloat16)
            initial = random(len(lengths), hv, dv, dk) * .01
            boundaries = torch.tensor(offsets, device='cuda', dtype=torch.int32)
            result, final = operation(q=q, k=k, v=v, g=g, beta=beta,
                initial_state=initial.clone(), output_final_state=True, cu_seqlens=boundaries,
                use_qk_l2norm_in_kernel=False)
            torch.cuda.synchronize()
            reference, final_reference = recurrent_reference(q, k, v, g, beta, initial, offsets)
            errors = {'output': relative_error(result, reference), 'final_state': relative_error(final, final_reference)}
            report['cases'].append({'lengths': lengths, 'relative_l2_error': errors})
            if max(errors.values()) > .05:
                raise ValueError('GDN numerical probe exceeded predeclared relative L2 tolerance')
            # Also exercise normalization as requested by the actual model.
            normalized, normalized_state = operation(q=q, k=k, v=v, g=g, beta=beta,
                initial_state=initial.clone(), output_final_state=True, cu_seqlens=boundaries,
                use_qk_l2norm_in_kernel=True)
            if not torch.isfinite(normalized).all() or not torch.isfinite(normalized_state).all():
                raise ValueError('Non-finite normalized GDN result')
        report['status'] = 'passed'
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report['finished_at'] = time.time()
        write_json(target, report)
    print(json.dumps({'status': 'passed', 'report': str(target)}))
    return 0


if __name__ == '__main__': raise SystemExit(main())
