"""Validate the byte formula against live storages on a small CPU autograd graph."""
import torch

import eco_memory_gate as gate
from tensor_bounds import ledger

# Inspect the same quantization arithmetic without invoking a CPU compiler.
gate.row_quant = gate.row_quant.__wrapped__
torch.manual_seed(174438191)
layers, width, hidden, vocab = 2, 128, 384, 257
model = gate.Model(vocab, layers, width, 1, hidden)
tokens = torch.arange(513).remainder(vocab)
optimizer = torch.optim.AdamW(model.parameters())


def forward_loss():
    with torch.autocast("cpu", torch.bfloat16):
        logits = model(tokens[:-1][None])
        return torch.nn.functional.cross_entropy(logits[0], tokens[1:])


forward_loss().backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
forward_loss().backward()
loss = forward_loss()
storages = {}


def count(tensor, group):
    storage = tensor.untyped_storage()
    assert storage.data_ptr() not in storages, "Two terms refer to the same storage"
    storages[storage.data_ptr()] = (group, storage.nbytes())


for param in model.parameters():
    state = optimizer.state[param]
    for tensor in (param, param.grad, state["exp_avg"], state["exp_avg_sq"]):
        count(tensor, "fp32_parameters_gradients_and_two_moments")

pending = [loss.grad_fn]
visited = set()
while pending:
    node = pending.pop()
    if node in visited:
        continue
    visited.add(node)
    pending.extend(child for child, _ in node.next_functions if child is not None)
    name = type(node).__name__
    if name == "MmBackward0":
        count(node._saved_mat2, "bf16_projection_and_output_weights")
        if node._saved_mat2.shape[-1] != vocab:
            count(node._saved_self, "bf16_projection_inputs")
    if name == "SiluBackward0":
        count(node._saved_self, "bf16_swiglu_operands")
    if name == "MulBackward0" and node._saved_self is not None:
        if tuple(node._saved_self.shape) == (1, 512, hidden):
            count(node._saved_self, "bf16_swiglu_operands")
            count(node._saved_other, "bf16_swiglu_operands")

expected = ledger(layers, width, hidden, vocab)
for group, size in expected["components_bytes"].items():
    actual = sum(n for label, n in storages.values() if label == group)
    assert size == actual, (group, size, actual)
    print(group, actual)
print("unique storages", len(storages), "total bytes", sum(n for _, n in storages.values()))
