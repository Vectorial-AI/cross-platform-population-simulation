"""Bounded GPU calibration of training, validation, and generation batches."""
import argparse
import json
from types import SimpleNamespace

import torch
from build import ROOT

from transfer_eval.methods.loreft.batching import tune_batches
from transfer_eval.methods.loreft.model import LoreftConfig
from transfer_eval.methods.loreft.train import BASE_MODEL, build_model, calibrate_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extend-inference', action='store_true')
    options = parser.parse_args()
    torch.manual_seed(17)
    args = SimpleNamespace(batch_size='auto', eval_batch_size='auto', grad_accum=8,
                           prompt_budget=2048, completion_budget=256, max_length=2304,
                           completion_logits_only=True)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(BASE_MODEL, local_files_only=True)
    model = build_model(LoreftConfig(layers=tuple(range(config.num_hidden_layers))), True)
    device = torch.device(model.device)
    path = ROOT / 'runs/audience-cv/batch-benchmark.json'
    previous = json.loads(path.read_text()) if options.extend_inference else None
    if previous:
        if previous['gpu_uuid'] != str(torch.cuda.get_device_properties(device).uuid):
            raise RuntimeError('Extension requires the same GPU')
        results = previous['measurements']
        args.batch_size, args.eval_batch_size = previous['training_batch'], previous['validation_batch']
    else:
        results = calibrate_batches(model, device, args)
    model.eval()
    model.base_model.gradient_checkpointing_disable()
    model.base_model.config.use_cache = True
    eos = config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    def probe(size):
        ids = torch.full((size, 2048), eos, dtype=torch.long, device=device)
        with torch.no_grad():
            model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                intervention_prompt_lengths=[2048] * size, do_sample=False,
                min_new_tokens=256, max_new_tokens=256, pad_token_id=eos)
    candidates = [256, 512, 1024] if previous else [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    inference_batch, measured = tune_batches(probe, candidates, device)
    results['inference'] = results.get('inference', []) + measured
    inference_batch = max((r for r in results['inference'] if r['safe']), key=lambda r: r['examples_per_second'])['batch_size']
    properties = torch.cuda.get_device_properties(device)
    report = dict(gpu=properties.name, gpu_uuid=str(properties.uuid), quantisation='NF4',
                  training_batch=args.batch_size, validation_batch=args.eval_batch_size,
                  inference_batch=inference_batch, effective_training_batch=8,
                  synthetic_probe=True, optimizer_updates=0, measurements=results)
    path = ROOT / 'runs/audience-cv/batch-benchmark.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
