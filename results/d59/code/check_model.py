"""Check the optimized forward map against the paper's direct map and gradients."""

import torch
from torch.nn import functional as F

from train import CompositionMLP


torch.set_num_threads(1)
torch.manual_seed(20261115)
model = CompositionMLP(118).double()
a = torch.tensor([0, 2, 17, 93, 117])
b = torch.tensor([5, 37, 65, 117, 0])
target = torch.tensor([9, 3, 5, 8, 2])
optimized = model(a, b)
direct = F.relu(torch.cat([model.W_x[a], model.W_y[b]], dim=1)@model.W)@model.W_U
assert torch.allclose(optimized, direct, atol=1e-14, rtol=1e-12)
first = torch.autograd.grad(F.cross_entropy(optimized, target), tuple(model.parameters()), retain_graph=True)
second = torch.autograd.grad(F.cross_entropy(direct, target), tuple(model.parameters()))
assert all(torch.allclose(x, y, atol=1e-14, rtol=1e-11) for x, y in zip(first, second))
print('Forward logits and all parameter gradients match the direct paper formula in float64.')
