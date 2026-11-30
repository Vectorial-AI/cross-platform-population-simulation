"""Batch loss preserves per-token gradients; encoded caches preserve examples."""
from types import SimpleNamespace

import pytest
import torch

from transfer_eval.methods.loreft.train import batch_loss, encode


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(pad_token_id=0)
        self.embedding = torch.nn.Embedding(17, 7)
        self.head = torch.nn.Linear(7, 17)

    def forward(self, input_ids, logits_to_keep=None, **kwargs):
        logits = self.head(self.embedding(input_ids))
        if logits_to_keep is not None:
            logits = logits[:, logits_to_keep]
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize('completion_only', [False, True])
def test_ragged_batch_loss_and_gradients_match_single_examples(completion_only):
    model = TinyLM()
    examples = [dict(input_ids=[1, 2, 3, 4, 5], labels=[-100, -100, 3, 4, 5], n_prompt=2,
                     completion_logits_only=completion_only),
                dict(input_ids=[6, 7, 8], labels=[-100, 7, 8], n_prompt=1,
                     completion_logits_only=completion_only)]
    single = sum(batch_loss(model, e, 'cpu')[0] for e in examples)
    single.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    combined, count = batch_loss(model, examples, 'cpu')
    combined.backward()
    assert count == 5
    assert torch.allclose(single, combined)
    for expected, p in zip(grads, model.parameters(), strict=True):
        assert torch.allclose(expected, p.grad, atol=1e-6)


def test_parallel_encoded_cache_matches_serial_and_reuses(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    from transfer_eval.data.build_training import render_prompt
    from transfer_eval.methods.loreft.encoding import encode_records
    try:
        tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True)
    except OSError:
        pytest.skip('Production tokenizer is not cached')
    records = [dict(post_id=str(i), completion='real target text ' * (i + 1),
        prompt=render_prompt(room='audience', domain='domain', topic='topic',
                             source_text='source text ' * (100 + i))) for i in range(5)]
    options = dict(max_length=768, prompt_budget=512, preserve_prompt=True,
                   completion_budget=256, budget_source_text=True)
    identity = dict(fixture='same-inputs', options=options)
    serial = encode_records(records, tokenizer, options, 1, tmp_path / 'serial', identity, 'fixture', chunk_size=2)
    parallel = encode_records(records, tokenizer, options, 2, tmp_path / 'parallel', identity, 'fixture', chunk_size=2)
    for i, record in enumerate(records):
        expected = encode(tokenizer, record, **options)
        assert serial[i] == parallel[i] == {**expected, 'completion_logits_only': False}
    for name in ('tokens.bin', 'index.npy'):
        assert (serial.directory / name).read_bytes() == (parallel.directory / name).read_bytes()
    monkeypatch.setattr('transfer_eval.methods.loreft.train.encode', lambda *a, **k: pytest.fail('cache should be reused'))
    cached = encode_records(records, tokenizer, options, 1, tmp_path / 'serial', identity, 'fixture', chunk_size=2)
    assert cached[0] == serial[0]
    token_file = serial.directory / 'tokens.bin'
    content = token_file.read_bytes()
    token_file.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    with pytest.raises(RuntimeError, match='contents changed'):
        encode_records(records, tokenizer, options, 1, tmp_path / 'serial', identity, 'fixture', chunk_size=2)


def test_cuda_batch_selection_keeps_headroom_and_restores_rng(monkeypatch):
    from transfer_eval.methods.loreft import batching
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: torch.tensor([1], dtype=torch.uint8))
    restored = []
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: restored.append(state.tolist()))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (100, 200))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: 10)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    peaks = iter([30, 80, 100])
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: next(peaks))
    times = iter([0., 1., 2., 3., 4., 5.])
    monkeypatch.setattr(batching.time, 'monotonic', lambda: next(times))
    seen = []
    size, records = batching.tune_batches(seen.append, [1, 2, 4, 8], torch.device('cuda'))
    assert size == 2
    assert [r['safe'] for r in records] == [True, True, False]
    assert seen == [1, 1, 2, 2, 4, 4]
    assert restored == [[1]]


def test_intervention_hook_batches_rows_without_changing_positions():
    from transfer_eval.methods.loreft.model import LoreftModel, prompt_positions
    wrapper = LoreftModel.__new__(LoreftModel)
    torch.nn.Module.__init__(wrapper)
    layer = torch.nn.Linear(3, 3, bias=False)
    wrapper.interventions = torch.nn.ModuleDict({'0': layer})
    wrapper.loreft_config = SimpleNamespace(first_n=1, last_n=1)
    wrapper._enabled = True
    wrapper._prompt_lengths = [3, 5]
    hidden = torch.randn(2, 7, 3)
    for padded in (False, True):
        wrapper._left_padded = padded
        expected = hidden.clone()
        for row, length in enumerate(wrapper._prompt_lengths):
            positions = prompt_positions(length, 1, 1)
            if padded:
                positions = [p + 7 - length for p in positions]
            expected[row, positions] = layer(hidden[row, positions])
        assert torch.allclose(wrapper._hook('0')(None, None, hidden), expected)


def test_training_never_disables_interventions_for_validation():
    """Validation must evaluate trained adapters, never gate on a base baseline."""
    import ast
    import inspect

    from transfer_eval.methods.loreft import train

    tree = ast.parse(inspect.getsource(train.main))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not any(isinstance(node.func, ast.Attribute)
                   and node.func.attr == 'disable_interventions' for node in calls)
    assert 'frozen-base validation' not in inspect.getsource(train.main)


def test_target_only_projection_matches_full_llama_loss_and_gradients():
    from transformers import LlamaConfig, LlamaForCausalLM

    from transfer_eval.methods.loreft.model import LoreftConfig, LoreftModel

    torch.manual_seed(7)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, pad_token_id=0))
    model = LoreftModel(base, LoreftConfig(layers=(0, 1), rank=2))
    examples = [dict(input_ids=[1,2,3,4,5],labels=[-100,-100,3,4,5],n_prompt=2),
                dict(input_ids=[6,7,8],labels=[-100,7,8],n_prompt=1)]
    full, count = batch_loss(model, examples, 'cpu')
    full.backward()
    grads = {n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    optimized, optimized_count = batch_loss(model,
        [dict(e, completion_logits_only=True) for e in examples], 'cpu')
    optimized.backward()
    assert count == optimized_count == 5
    torch.testing.assert_close(full, optimized)
    for n,p in model.named_parameters():
        if n in grads:
            torch.testing.assert_close(p.grad, grads[n], atol=2e-6, rtol=2e-5)
    assert not base.get_output_embeddings()._forward_pre_hooks


def test_inference_rotation_cache_invalidates_after_weight_change():
    from transfer_eval.methods.loreft.model import LoreftIntervention

    layer = LoreftIntervention(8, 2, dtype=torch.float32)
    layer.eval()
    x = torch.randn(3, 8)
    with torch.no_grad():
        first = layer(x)
        cached = layer._rotation_cache
        torch.testing.assert_close(layer(x), first)
        assert layer._rotation_cache is cached
        layer.rotate.raw_weight.add_(torch.randn_like(layer.rotate.raw_weight) * .1)
        updated = layer(x)
        assert layer._rotation_cache is not cached
        del layer._rotation_cache_key
        torch.testing.assert_close(layer(x), updated)
    layer.train()
    layer(x).sum().backward()
    assert layer.rotate.raw_weight.grad is not None
