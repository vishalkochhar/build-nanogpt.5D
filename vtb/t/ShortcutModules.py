import torch

class SimpleModule(torch.nn.Module):

    def __init__(self, dim, module):

        super().__init__()
        self.module = module

    def forward(self, x):

        y, auxInfo = self.module(x)
        return x + y, auxInfo
    
class PreLayerNormModule(torch.nn.Module):

    def __init__(self, module, dim, dropoutRate, srcModule = None):

        super().__init__()
        self.module = module
        self.layerNorm = torch.nn.LayerNorm(dim)
        self.dropout = torch.nn.Dropout(dropoutRate) if dropoutRate is not None else torch.nn.Identity()

    def forward(self, x, *args):

        y, auxInfo = self.module(self.layerNorm(x), *args)
        return x + self.dropout(y), auxInfo

    
class PostLayerNormModule(torch.nn.Module):

    def __init__(self, module, dim, dropoutRate):

        super().__init__()
        self.module = module
        self.layerNorm = torch.nn.LayerNorm(dim)
        self.dropout = torch.nn.Dropout(dropoutRate) if dropoutRate is not None else torch.nn.Identity()

    def forward(self, x):

        y, auxInfo = self.module(x)
        return self.layerNorm(x + self.dropout(y)), auxInfo
    