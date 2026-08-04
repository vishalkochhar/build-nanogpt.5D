import torch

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
from vtb.dataparallel import PipelineParallelism
from torch.nn.parallel import DistributedDataParallel as DDP
from vtb.dataparallel import DPGPT
from vtb.dataparallel.cp.CPAttnBlock import CPEnterBlock, CPExitBlock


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
nLayers = 4
expansionFac = 4
countEq, countNEq = 0, 0
groups = None
runSettings = None
isDistributed = False
device = None
rank = 0

def initDDP():

    global isDistributed, rank, runSettings, groups, device
    isDistributed = int(os.environ.get('RANK', -1)) != -1
    CP = TP = DP = PP = 1

    if isDistributed:

        if len(sys.argv) != 2:
            print("len(sys.argv) != 2; Specify runSettings.json file name")
            print("  Usage: torchrun --nproc_per_node=4 main.py runSettings_1.json ")
            print("         python3 main.py")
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
        DP = runSettings["DP"]
        PP = runSettings["PP"]

        if CP * TP * DP * PP != torch.distributed.get_world_size():
            print(f"Error: CP*TP*DP*PP = {CP*TP*PP*DP}, but world size = {torch.distributed.get_world_size()}")
            sys.exit(-1)

    groups = Group.createGroups(DP, PP, CP, 1, TP, timeout = datetime.timedelta(seconds=100000))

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
        self.module = Transformer(nLayers, nHeads, headDim, ffMaker = FF)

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
    print(f"Error: checkpoint.pt doesn't exist. Run python setup.py to generate")
    sys.exit(-1)
else:
    d = torch.load("checkpoint.pt", map_location = device)
    srcTransformer.load_state_dict(d["mainModule"])
    modelHead.load_state_dict(d["modelHead"])
    x = d["x"]
    expectedRunStates = torch.load("runStates.pt")


def lossFn(x, auxLoss):

    # Calculate loss on the micro-batch which may also have been partitioned
    # along the T-axis to accomodate cpGroups.

    B, T, D = x.shape
    y = x * x
    y = y.view(B*T, D)
    y = torch.sum(y, dim = -1)   # (BT, 1)
    loss =  y.mean()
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
            pass

        d[gradInName] = gradIn[0].clone()
        for gradOutName, gradOut_ in zip(gradOutNames, gradOut):
            d[gradOutName] = gradOut_

    return moduleHookFn

def retainGrads(module):

    # For non-leaf tensors (such a NN parameters),
    # retain_grad() must be called, in order to
    # access their .grad member.
    
    for p in module.parameters():
        p.retain_grad()

retainGrads(modelHead)
modelHead.register_full_backward_hook(moduleBackwardHookFn("modelHead", runStates))

def recordParameterGradients():

    ppg = groups["pp"]
    layersPerRank = nLayers // len(ppg)
    baseDigit = ppg.myPos() * layersPerRank

    model = dpTransformer.model
    for name, p in model.named_parameters():

        if "attentionModules" in name:

            match = re.search("\\d", name)

            if match is not None:
                digit = name[match.start() : match.end()] 
                digit = int(digit) + baseDigit  # Rank 3 on PP module 1 will have a digit of 0. Will be transformed to 2.
                digit = str(digit)

                modifiedName = None
                if "wq" in name:
                    modifiedName = "wq"
                elif "wk" in name:
                    modifiedName = "wk"
                elif "wv" in name:
                    modifiedName = "wv"
                elif "c_proj" in name:
                    modifiedName = "c_proj"
                elif "layerNorm.weight" in name:
                    modifiedName = "layerNorm.weight"
                elif "layerNorm.bias" in name:
                    modifiedName = "layerNorm.bias"

                if modifiedName is not None:
                    modifiedName = digit + "." + modifiedName

                if modifiedName:
                    runStates[modifiedName] = p.grad

def equalParameterGradientsImpl(key, writeOut):

    global countEq, countNEq
    eps = 1e-3
    value = runStates[key]
    expectedValue = expectedRunStates[key]

    tpGroup = groups["tp"]
    tpSize = len(tpGroup)
    rankDim = D // tpSize
    myPos = tpGroup.myPos()
    mySlice = slice(myPos * rankDim, myPos * rankDim + rankDim)

    if "layerNorm" in key:
        pass   # No modificatoin to expectedValue. LayerNorm is not sharded across TP ranks
    elif "c_proj" in key:
        expectedValue = expectedValue[:, mySlice]
    else:
        expectedValue = expectedValue[mySlice, :]

    eq = torch.allclose(value, expectedValue.to(device), atol = eps)

    if eq:
        countEq += 1
    else:
        countNEq += 1

    if writeOut:
        print(f"{key}: {eq}") 

def equalParameterGradients(key, writeOut):
    
    ppg = groups["pp"]
    layersPerRank = nLayers // len(ppg)
    baseLayer = ppg.myPos() * layersPerRank

    for layer in range(layersPerRank):
        modifiedKey = str(layer + baseLayer) + "." + key   # wq -> 0.wq
        equalParameterGradientsImpl(modifiedKey, writeOut)
    
class OutputProcessor:

    def __init__(self, ppGroup, B):

        self.ppGroup = ppGroup
        self.totalLoss = torch.zeros(1).to(device)
        self.embeddingDim = D

    def __call__(self, my, _targetIds, auxLoss):

        assert self.ppGroup.myPos() == len(self.ppGroup) - 1
        z = modelHead(my)           # With CP, z would be a partition of the full input.
        loss = lossFn(z, auxLoss)
        
        # Loss to report. Will need to incorporate partitions by pp and cp
        DIVPP = 1 if len(self.ppGroup) == 1 else len(self.ppGroup) * 2
        self.totalLoss += loss.item() / DIVPP
        if isDistributed:
            torch.distributed.all_reduce(self.totalLoss, op = torch.distributed.ReduceOp.AVG, group = groups["cp"].ptGroup())
        
        return loss

def run(ppModule):

    outputProcessor = OutputProcessor(groups["pp"], B)
    dp = groups["dp"]
    nDP = len(dp)

    chunks = x.chunk(nDP, dim = 0)
    mx = chunks[dp.myPos()]

    if isDistributed:
        transformerModule = ppModule.model.module.transformerModule if isinstance(ppModule.model, DDP) else ppModule.model.transformerModule
    else:
        transformerModule = ppModule.model.transformerModule

    rawModel = ppModule.model.module if isinstance(ppModule.model, DDP) else ppModule.model
    with Group.BackwardContext(groups, model = rawModel, 
                               transformer = transformerModule, 
                               numMicroSteps = 1) as ctx:
        ctx.nextMicroStep()
        p_mx = CPEnterBlock.apply(mx, groups["cp"])  # x partitioned along the T-axis
        ppModule(p_mx, None, mask = True, outputProcessor = outputProcessor)

    runStates["x"] = x

    if len(groups["dp"]) > 1:
        torch.distributed.all_reduce(outputProcessor.totalLoss, op = torch.distributed.ReduceOp.AVG, group = groups["dp"].ptGroup())
    
    if groups["pp"].myPos() == len(groups["pp"]) - 1:
        if isDistributed: print(f">>[rank {torch.distributed.get_rank()}] total loss = {outputProcessor.totalLoss}")
        runStates["loss"] = outputProcessor.totalLoss    

    recordParameterGradients()    

def initMore():

    global dpTransformer
    FF2 = partial(dpFF, tpGroup = groups["tp"]) if isDistributed else None
    ffMaker = FF2 if isDistributed else FF

    inputModule, outputModule = torch.nn.Identity(), torch.nn.Identity()
    dpTransformer = DPGPT.makeDPGPTWithPP(groups, inputModule, outputModule, nLayers, 
                                    nHeads, headDim, ffMaker = ffMaker,
                                    dropoutSchedule = DropoutSchedule(),
                                    srcTransformer = srcTransformer.module).to(device)
    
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

def testEquality():

    writeOut = rank == 0

    if rank == 0:
        print("#----")
    
    if groups["pp"].myPos() == len(groups["pp"]) - 1:
        equal("loss", writeOut)

    #---

    # Names of the below are from setup.py
    equalParameterGradients("wq", writeOut)
    equalParameterGradients("wk", writeOut)
    equalParameterGradients("wv", writeOut)
    equalParameterGradients("c_proj", writeOut)
    equalParameterGradients("c_proj", writeOut)
    equalParameterGradients("layerNorm.weight", writeOut)
    equalParameterGradients("layerNorm.bias", writeOut)    
    
    print(f"[rank {rank}] Total = {countEq + countNEq}, Passed = {countEq}, Failed = {countNEq}")

initMore()
run(dpTransformer)
testEquality()
if isDistributed:
    torch.distributed.destroy_process_group()