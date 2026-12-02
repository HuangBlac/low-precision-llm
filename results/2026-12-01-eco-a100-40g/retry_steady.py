"""Allow the finite training and evaluation quantizer signatures to compile."""
import torch
import steady_gate

torch._dynamo.config.recompile_limit = 64
steady_gate.main()
