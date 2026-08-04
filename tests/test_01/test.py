from vtb.t.Transformer import Transformer, createUpperTriangularMask
from vtb.t.FeedForward import FeedForwardA
from vtb.t.Transformer import DropoutSchedule
import os 
import torch
import numpy as np
import pdb

from vtb.dataparallel import Group
from vtb.dataparallel import DPTransformer
from vtb.dataparallel.DPFeedForward import DPFeedForward
from vtb.dataparallel.cp.CPAttnBlock import CPEnterBlock, CPExitBlock, CPLossAllReduceFunc

import json
import sys
import datetime
from functools import partial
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
expansionFac = 4
countEq, countNEq = 0, 0
groups = None
runSettings = None
isDistributed = False
device = None
bias = True
rank = 0

def initDDP():

    global isDistributed, rank, runSettings, groups, device
    isDistributed = int(os.environ.get('RANK', -1)) != -1
    CP = TP = 1

    if isDistributed:

        if len(sys.argv) != 2:
            print("len(sys.argv) != 2; Specify runSettings.json file name")
            print("  Usage: torchrun --nproc_per_node=4 test.py runSettings_1.json ")
            print("         python3 test.py")
            sys.exit(-1)

        try:
            local_rank = int(os.environ.get("LOCAL_RANK"))
            device = f"cuda:{local_rank}"
            torch.distributed.init_process_group('nccl', device_id = torch.device(device))
        except:
            device = torch.device('cpu')
            torch.distributed.init_process_group('gloo')

        rank = torch.distributed.get_rank()

        runSettingsFile = sys.argv[1]
        with open(runSettingsFile, "r", encoding = "utf_8") as fp:
            s = fp.read()
            runSettings = json.loads(s)
        
        CP = runSettings["CP"]
        TP = runSettings["TP"]

        if CP * TP != torch.distributed.get_world_size():
            print(f"Error: CP*TP = {CP*TP}, but world size = {torch.distributed.get_world_size()}")
            sys.exit(-1)

    groups = Group.createGroups(1, 1, CP, 1, TP, timeout = datetime.timedelta(seconds=100000))

initDDP()

def FF(layerIdx, srcModule = None):

    embeddingDim = nHeads * headDim
    return FeedForwardA(embeddingDim, srcModule = srcModule)

def dpFF(layerIdx, srcModule, tpGroup):

    embeddingDim = nHeads * headDim
    return DPFeedForward(tpGroup, embeddingDim, srcModule = srcModule)

class TransformerModule(torch.nn.Module):

    def __init__(self):

        super().__init__()
        self.module = Transformer(nLayers, nHeads, headDim, ffMaker = FF, bias = bias)

    def forward(self, x):

        T = x.shape[1]
        mask = createUpperTriangularMask(T)
        return self.module(x, mask)
    

srcTransformer = TransformerModule().to(device)
modelHead = torch.nn.Linear(D, D).to(device)

runStates = {}
expectedRunStates = {}
dpTransformer = None

x = torch.randn(B, T, D, requires_grad = True).to(device)
if not os.path.exists("checkpoint.pt"):
    print(f"Error: checkpoint.pt doesn't exist. Run python setup.py to generate.")
    sys.exit(-1)
else:
    d = torch.load("checkpoint.pt", map_location=device)
    srcTransformer.load_state_dict(d["mainModule"])
    modelHead.load_state_dict(d["modelHead"])
    x = d["x"]
    expectedRunStates = torch.load("runStates.pt")

def lossFn(x):

    B, T, D = x.shape
    y = x * x
    y = y.view(B*T, D)
    y = torch.sum(y, dim = -1)   # (BT, 1)
    loss =  y.mean()
    loss = CPLossAllReduceFunc.apply(loss, groups["cp"])
    return loss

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
        gradOutNames = ["dLdY", "dLdAuxResults"]

    elif moduleName == "ff":
        gradInName = "dLdIn_FF"
        gradOutNames = ["dLdOut_FF", "dLdAuxResults"]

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
modelHead.register_full_backward_hook(moduleBackwardHookFn("modelHead", runStates))


def run(transformerModule):

    px = CPEnterBlock.apply(x, groups["cp"])  # x partitioned along T-axis
    mask = True
    py, auxLoss = transformerModule(px, mask)
    pz = modelHead(py)
    loss = lossFn(pz)

    with Group.BackwardContext(groups, model = None, transformer = transformerModule, numMicroSteps = 1):
        loss.backward()

    fullY = CPExitBlock.apply(py, groups["cp"])
    fullZ = CPExitBlock.apply(pz, groups["cp"])

    # Update dLdX, dLdY, dLdZ, which were calculated by backward_hook_fn
    runStates["dLdX"] = CPExitBlock.apply(runStates["dLdX"], groups["cp"])
    runStates["dLdY"] = CPExitBlock.apply(runStates["dLdY"], groups["cp"])
    runStates["dLdZ"] = CPExitBlock.apply(runStates["dLdZ"], groups["cp"])

    runStates["x"] = x
    runStates["y"] = fullY
    runStates["z"] = fullZ
    runStates["loss"]  = loss


def initMore():

    global dpTransformer
    FF2 = partial(dpFF, tpGroup = groups["tp"])
    ffMaker = FF2 if isDistributed else FF

    dpTransformer = DPTransformer.makeDPTransformer(groups, nLayers, nHeads, headDim, ffMaker = ffMaker,
                            dropoutSchedule = DropoutSchedule(),
                            srcTransformer = srcTransformer.module,
                            bias = bias).to(device)
    retainGrads(dpTransformer)
    dpTransformer.register_full_backward_hook(moduleBackwardHookFn("transformer", runStates))


def recordParameterGradients():

    for name, p in dpTransformer.named_parameters():
        print(name)

    for name, p in dpTransformer.named_parameters():

        if "attentionModules" in name:

            match = re.search("\\d", name)

            if match is not None:
                digit = name[match.start() : match.end()]
                modifiedName = None
                if "wq.module.weight" in name or "wq.weight" in name:
                    modifiedName = "wq.weight"
                elif "wq.module.bias" in name or "wq.bias" in name:
                    modifiedName = "wq.bias"
                elif "wk.module.weight" in name or "wk.weight" in name:
                    modifiedName = "wk.weight"
                elif "wk.module.bias" in name or "wk.bias" in name:
                    modifiedName = "wk.bias"
                elif "wv.module.weight" in name or "wv.weight" in name:
                    modifiedName = "wv.weight"
                elif "wv.module.bias" in name or "wv.bias" in name:
                    modifiedName = "wv.bias"
                elif "c_proj.module.weight" in name or "c_proj.weight" in name:
                    modifiedName = "c_proj.weight"
                elif "c_proj.module.bias" in name or "c_proj.bias" in name:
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


def equal(key, writeOut):

    global countEq, countNEq
    eps = 1e-3
    value = runStates[key]
    eq = torch.allclose(value, expectedRunStates[key].to(device), atol = eps)

    if eq:
        countEq += 1
    else:
        countNEq += 1

    if writeOut:
        print(f"{key}: {eq}")
    
def equalParameterGradientsImpl(key, writeOut):

    tpGroup = groups["tp"]    
    if "c_proj.bias" in key and tpGroup.myPos() > 0:  # c_proj is row parallelism and its bias is used only on the first rank
        return
    
    global countEq, countNEq
    eps = 1e-3

    value = runStates[key]
    expectedValue = expectedRunStates[key]

    tpSize = len(tpGroup)
    rankDim = D // tpSize
    myPos = tpGroup.myPos()
    mySlice = slice(myPos * rankDim, myPos * rankDim + rankDim)

    if "layerNorm" in key:
        pass   # No modification to expectedValue. LayerNorm is not sharded across TP raks
    elif "c_proj.weight" in key:
        expectedValue = expectedValue[:, mySlice]
    elif "weight" in key:  # wq.weight, wk.weight, wv.weight
        expectedValue = expectedValue[mySlice, :]
    elif "c_proj.bias" in key:  # c_proj.bias is used as full on the first rank, and missing on the others
        pass  # expectedValue is unmodified

    elif "bias" in key:  # wq.bias, wv.bias, ...  Sliced
        expectedValue = expectedValue[mySlice]

    eq = torch.allclose(value, expectedValue.to(device), atol = eps)

    if eq:
        countEq += 1
    else:
        countNEq += 1

    if writeOut:
        print(f"{key}: {eq}") 

def equalParameterGradients(key, writeOut):
    
    for layer in range(nLayers):
        key = str(layer) + "." + key   # wq -> 0.wq
        # print(key)
        return equalParameterGradientsImpl(key, writeOut)


def testEquality():

    writeOut = rank == 0
    equal("x", writeOut)
    equal("y", writeOut)
    equal("z", writeOut)
    equal("loss", writeOut)
    equal("dLdX",  writeOut)
    equal("dLdY",  writeOut)
    equal("dLdZ",  writeOut)

    if rank == 0:
        print("#----")

    #---

    # Names of the below are from setup.py
    equalParameterGradients("wq.weight", writeOut)
    equalParameterGradients("wk.weight", writeOut)
    equalParameterGradients("wv.weight", writeOut)
    equalParameterGradients("c_proj.weight", writeOut)
    equalParameterGradients("layerNorm.weight", writeOut)
    equalParameterGradients("layerNorm.bias", writeOut)
    
    if bias:
        equalParameterGradients("wq.bias", writeOut)
        equalParameterGradients("wk.bias", writeOut)
        equalParameterGradients("wv.bias", writeOut)
        equalParameterGradients("c_proj.bias", writeOut)

    print(f"[rank {rank}] Total = {countEq + countNEq}, Passed = {countEq}, Failed = {countNEq}")
    
try:

    initMore()
    run(dpTransformer)
    recordParameterGradients()
    testEquality()

finally:

    if isDistributed:
        torch.distributed.destroy_process_group()
