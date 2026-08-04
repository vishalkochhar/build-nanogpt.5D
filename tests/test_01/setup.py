from vtb.t.Transformer import Transformer, createUpperTriangularMask
from vtb.t.FeedForward import FeedForwardA
import os 
import torch
import numpy as np
import pdb
import re

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

nHeads = 8
headDim = 4
B = 16
T = 32
D = headDim * nHeads
nLayers = 1
bias = True

def FF(layerIdx, srcModule = None):

    embeddingDim = nHeads * headDim
    return FeedForwardA(embeddingDim)

class TransformerModule(torch.nn.Module):

    def __init__(self):

        super().__init__()
        self.module = Transformer(nLayers, nHeads, headDim, ffMaker = FF, bias = bias)

    def forward(self, x):

        T = x.shape[1]
        mask = createUpperTriangularMask(T)
        return self.module(x, mask)
    

mainModule = TransformerModule()
modelHead = torch.nn.Linear(D, D)
if os.path.exists("checkpoint.pt"):
    os.remove("checkpoint.pt")
if os.path.exists("runStates.pt"):
    os.remove("runStates.pt")

runStates = {}

x = torch.randn(B, T, D, requires_grad = True)
d = {
    "mainModule": mainModule.state_dict(),
    "modelHead": modelHead.state_dict(),
    "x":   x
}
torch.save(d, "checkpoint.pt")

def lossFn(x):

    # x.shape (B, T, D)
    B, T, D = x.shape
    y = x * x
    y = y.view(B*T, D)
    y = torch.sum(y, dim = -1)   # (BT, 1)
    return y.mean()

# TODO: Need to review and refactor.
def moduleBackwardHookFn(moduleName, d):

    if moduleName == "transformer":
        
        gradInName = "dLdX"
        gradOutNames = ["dLdY", "dLdAuxLoss"]

    elif moduleName == "modelHead":
        gradInName = "dLdY"
        gradOutNames = ["dLdZ"]

    elif moduleName == "attn":
        gradInName = "dLdX1"
        gradOutNames = ["dLdY", "dLdAuxLoss"]

    elif moduleName == "ff":
        gradInName = "dLdIn_FF"
        gradOutNames = ["dLdOut_FF", "dLdAuxLoss"]

    else:
        
        assert False, f"Module name {moduleName} not supported for register_full_grad"

    def moduleHookFn(module, gradIn, gradOut):

        if moduleName == "transformer":
            assert len(gradOut) == 2 
            assert gradOut[1] == None 

        d[gradInName] = gradIn[0].clone()
        for gradOutName, gradOut_ in zip(gradOutNames, gradOut):
            d[gradOutName] = gradOut_

        print(f"moduleName: {moduleName}, len(gradIn) = {len(gradIn)}, len(gradOut) = {len(gradOut)}")
        print(f"      gradIn.shape = {gradIn[0].shape}, gradOut.shape = {gradOut[0].shape}")

    return moduleHookFn

def retainGrads(module):

    # For non-leaf tensors (such a NN parameters),
    # retain_grad() must be called, in order to
    # access their .grad member.
    
    for p in module.parameters():
        p.retain_grad()

retainGrads(modelHead)
retainGrads(mainModule)
mainModule.register_full_backward_hook(moduleBackwardHookFn("transformer", runStates))
mainModule.module.attentionModules[0].register_full_backward_hook(moduleBackwardHookFn("attn", runStates))
mainModule.module.feedForwardModules[0].register_full_backward_hook(moduleBackwardHookFn("ff", runStates))

modelHead.register_full_backward_hook(moduleBackwardHookFn("modelHead", runStates))

def recordParameterGradients():

    for name, p in mainModule.named_parameters():
        print(name)

    for name, p in mainModule.named_parameters():

        if "attentionModules" in name:

            match = re.search("\\d", name)

            if match is not None:
                digit = name[match.start() : match.end()]
                modifiedName = None
                if "wq.weight" in name:
                    modifiedName = "wq.weight"
                elif "wq.bias" in name:
                    modifiedName = "wq.bias"
                elif "wk.weight" in name:
                    modifiedName = "wk.weight"
                elif "wk.bias" in name:
                    modifiedName = "wk.bias"
                elif "wv.weight" in name:
                    modifiedName = "wv.weight"
                elif "wv.bias" in name:
                    modifiedName = "wv.bias"
                elif "c_proj.weight" in name:
                    modifiedName = "c_proj.weight"
                elif "c_proj.bias" in name:
                    modifiedName = "c_proj.bias"
                elif "layerNorm.weight" in name:
                    modifiedName = "layerNorm.weight"
                elif "layerNorm.bias" in name:
                    modifiedName = "layerNorm.bias"

                if modifiedName is not None:
                    modifiedName = digit + "." + modifiedName
                print(modifiedName)
                if modifiedName:
                    runStates[modifiedName] = p.grad


def run():

    y, auxLoss = mainModule(x)
    z = modelHead(y)
    loss = lossFn(z)
    print(f"loss = {loss.item() : .03f}")
    loss.backward()

    runStates["x"] = x
    runStates["y"] = y
    runStates["z"] = z
    runStates["loss"]  = loss
    recordParameterGradients()

    if not os.path.exists("runStates.pt"):
        torch.save(runStates, "runStates.pt")

run()    
