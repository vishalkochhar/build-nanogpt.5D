import torch
import math

def _initWeights(module):

    if isinstance(module, torch.nn.Linear) or isinstance(module, torch.nn.Embedding):
        
        torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            torch.nn.init.zeros_(module.bias)

def _initOutProj(module, nBlocks):

    if hasattr(module, "c_proj") and isinstance(module.c_proj, torch.nn.Linear):
        torch.nn.init.normal_(module.c_proj.weight, mean = 0.0, std = 0.02 / math.sqrt(2 * nBlocks))

class _InitOutProj:

    def __init__(self, nBlocks):
        self.nBlocks = nBlocks

    def __call__(self, module):
        _initOutProj(module, self.nBlocks)

def initModuleWeights(module, nBlocks):
    module.apply(_initWeights)
    module.apply(_InitOutProj(nBlocks))
