import torch

class NullResult:

    def __init__(self, device):

        self.loss = torch.tensor(0.0).to(device)

    def add(self, result2):
        pass

    def printStats(self, idx):
        pass

    def detach(self):
        nullResult = NullResult()
        nullResult.loss = nullResult.loss.detach()
        return nullResult

    def isMoE(self):
        return False
    

class FeedForwardA(torch.nn.Module):

    def __init__(self, dim, expansionFac = 4, bias = False, srcModule = None):

        super().__init__()

        dim2 = int(expansionFac * dim)
        self.layer1 = torch.nn.Linear(dim, dim2, bias = bias)
        self.activation = torch.nn.GELU()
        self.c_proj = torch.nn.Linear(dim2, dim, bias = bias)

        if srcModule:

            self.layer1.load_state_dict(srcModule.layer1.state_dict())
            self.c_proj.load_state_dict(srcModule.c_proj.state_dict())

    
    def forward(self, x):

        return self.c_proj(self.activation(self.layer1(x))), NullResult(x.device)


    def isMoE(self):
        return False
