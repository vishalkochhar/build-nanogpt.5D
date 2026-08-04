# 5D parallelism for Karpathy's build-nanogpt.
# Based on amazing Raj Dandekar's assignment.

import torch
import numpy as np

seed = 437
torch.manual_seed(seed)
np.random.seed(seed)

import pdb
import sys
import os
import json
import time
from vtb.dataparallel import Group
import Initter
from SamplesGenerator import generateSamples
import math
import gc
from vtb.t import MoE

class OutputProcessor:

    def __init__(self, config, microSteps = None):

        self.optim = config["optim"]
        self.numMicroSteps = config["microSteps"] if microSteps is None else microSteps

        self.ce = torch.nn.CrossEntropyLoss()
        self.moeLossFac = config["moe"]["lossFactor"]
        self.loss = 0
        self.ppGroup = config["groups"]["pp"]
        self.cpGroup = config["groups"]["cp"]

        # Members required by PipelineParallelism module
        self.embeddingDim = config["embeddingDim"]
        

    def reset(self):
        self.loss = 0

    def __call__(self, logits, targetIds, auxLoss):

        mB, T, V = logits.shape
        loss = self.ce(logits.view(mB*T, V), targetIds.view(-1)) + self.moeLossFac * auxLoss

        # Important: Dividing the loss by number of micro-steps so the
        # avergae over the whole batch comes out right.

        loss = loss / self.numMicroSteps        
        PPDIV = 1 if len(self.ppGroup) == 1 else len(self.ppGroup) * 2
        self.loss += loss.detach() / PPDIV

        # If we are with in a CP block, then we are working with a partition of a
        # sequence, and the loss is calculated on this chunk. But, let's combine that loss
        # only at the end before reporting. 
        #

        return loss

# get_lr(): From build-nanogpt/train_gpt2.py
def get_lr(it, config):

    warmup_steps = config["warmup_steps"]
    max_lr = config["lr"]
    min_lr = max_lr * 0.1
    max_steps = config["maxSteps"]

    # 1) linear warmup for warmup_iters steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

def combineLossAcrossCP(loss, cpGroup):

    # TODO: combine. The loss should be the average over the CP group.
    return loss

def runValidation(config):

    t0 = time.time()
    model = config["model"]
    val_dataLoader = config["val_dataLoader"]
    model.eval()
    validationSteps = config["validationSteps"]
    canPrint = config["canPrint"]
    device = config["device"]
    device_type = config["device_type"]
    microSteps = config["microSteps"]
    moeStatsHookFunc = MoE.MoEStatsHookFunc(model._orig_mod.transformerModule())

    val_dataLoader.reset()
    mask = True 
    autocastEnabled = config.get("autocast", False)

    outputProcessor = OutputProcessor(config, microSteps = 1)
    for step in range(validationSteps):
        x, y = val_dataLoader.next_micro_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled = autocastEnabled):
            model(x, y, mask, outputProcessor)
    dt = time.time() - t0    

    if canPrint:

        loss = combineLossAcrossCP(outputProcessor.loss, config["groups"]["cp"]).item()

        loss /= validationSteps  
        logInfo = f"   validationStep | loss:{loss : .5f} | time = {dt : .02f} seconds\n"
        print(logInfo, end = '')

        with open(config["logFileName"], "a") as logFile:
            logFile.write(logInfo)
            moeStatsHookFunc.printStats(sys.stdout)
            moeStatsHookFunc.printStats(logFile)

    moeStatsHookFunc.clear()

def train(config):

    # For a batch size = 524288 ~ 0.5M tokens, and a total of
    # 10 billion tokens, number of steps in one epoch = 
    # 10 billion / 0.5 million = 20,000.

    maxSteps = config["maxSteps"]
    numMicroSteps = config["microSteps"]
    model = config["model"]
    train_dataLoader = config["train_dataLoader"]
    groups = config["groups"]
    optim = config["optim"]
    device_type = config["device_type"]
    tokensPerBatch = config["tokensPerBatch"]
    canPrint = config["canPrint"]
    validationFreq = config["validationFreq"]
    device = config["device"]
    autocastEnabled = config.get("autocast", False)

    mask = True

    for curStep in range(maxSteps):

        t0 = time.time()

        if curStep > 1 and curStep % validationFreq == 0:
            with torch.no_grad():
                runValidation(config)
                generateSamples(config)

        # train:
        model.train()
        optim.zero_grad(set_to_none = True)
        transformerModule = model._orig_mod.transformerModule()
        outputProcessor = OutputProcessor(config)
        with Group.BackwardContext(groups, model._orig_mod, transformerModule, numMicroSteps = numMicroSteps) as ctx:
            outputProcessor.reset()
            for _microStep in range(numMicroSteps):
                ctx.nextMicroStep()
                x, y = train_dataLoader.next_micro_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled = autocastEnabled):
                    model(x, y, mask, outputProcessor)

        lr = get_lr(curStep, config)
        for paramGroup in optim.param_groups:
            paramGroup["lr"] = lr
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optim.step()
        if device_type == "cuda":
            torch.cuda.synchronize()

        t1 = time.time()
        dt = t1 - t0
        tokensPerSec = tokensPerBatch / dt   # All GPUs combined together have finished the full batch in this time

        if canPrint:
            loss = combineLossAcrossCP(outputProcessor.loss, config["groups"]["cp"]).item()
            logInfo = f"step:{curStep:05d} | loss:{loss : .04f} | time:{dt : .02f} seconds | lr:{lr:.4e} | norm: {norm:.04f} | tokens/sec: {tokensPerSec : .02f}\n"
            print(logInfo, end = '')
            with open(config["logFileName"], "a") as logFile:
                logFile.write(logInfo)


def main():

    config = Initter.init()

    try:
        train(config)

    except MemoryError as err:

        print(f"Exiting with memory error ... {err}")
    
    except Exception as e:

        print(f"Exception: {e}")
        pdb.post_mortem()

    finally:

        if config["isDistributed"]:
            torch.distributed.destroy_process_group()

if __name__ == "__main__":
    
        main()


