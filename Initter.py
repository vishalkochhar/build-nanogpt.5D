import torch
import pdb
import sys
import os
import json
import time
import numpy as np
from vtb.dataparallel import Group
import datetime
from Model import Model
from FeedForward import feedForwardMaker
import tiktoken
import inspect

master_process = False   # From Karpathy's build-nanogpt

def initDDP(config):

    isDistributed = int(os.environ.get('RANK', -1)) != -1 and torch.cuda.is_available()    
    DP = config.get("DP", 1)
    PP = config.get("PP", 1)
    CP = config.get("CP", 1)
    EP = config.get("EP", 1)
    TP = config.get("TP", 1)
    T =  config["T"]    # Sequence Length
    config["isDistributed"] = False

    if isDistributed:

        local_rank = int(os.environ.get("LOCAL_RANK"))
        device = f"cuda:{local_rank}"
        torch.distributed.init_process_group('nccl', device_id = torch.device(device))
        config["isDistributed"] = isDistributed
        
        assert T % CP == 0, "Make sure that sequence length is divisible by CP size"

        worldSize = DP * PP * CP * EP * TP
        if  worldSize != torch.distributed.get_world_size():
            print(f"Error: DP * PP * CP * EP * TP  = {DP * PP * CP * EP * TP }, but world size = {torch.distributed.get_world_size()}")
            sys.exit(-1)

        if worldSize > torch.cuda.device_count():
            print(f"worldSize {worldSize} > deviceCount = {torch.cuda.device_count()}")
            sys.exit(-1)

    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    
    device_type = "cuda"  if device.startswith("cuda") else "cpu" # From Karpathy: "distinction between device and device_type"
    groups = Group.createGroups(DP, PP, CP, EP, TP, timeout = datetime.timedelta(seconds=100000))
    lastPPRank = groups["pp"].myPos() == len(groups["pp"]) - 1
    canPrint2 = groups["dp"].myPos() == 0 and groups["cp"].myPos() == 0 \
        and groups["ep"].myPos() == 0 and groups["tp"].myPos() == 0
    canPrint = lastPPRank and canPrint2

    config["canPrint"] = canPrint
    config["groups"] = groups
    config["device_type"] = device_type
    config["device"] = device

# class DataLoaderLite: from Karpahy's build-nanogpt/train_gpt2.py

def load_tokens(filename):
    npt = np.load(filename)
    npt = npt.astype(np.int32) # added after video
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

class DataLoaderLite:

    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B   # Micro-batch size; Number of sequences in a micro-batch
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train', 'val'}

        # get the shard filenames
        data_root = "edu_fineweb10B"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_micro_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance the position in the tensor
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, advance to next shard
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y
    
def makeModel(config):

    assert config["embeddingDim"] % config["nHeads"] == 0
    nHeads = config["nHeads"]
    headDim = config["embeddingDim"] // nHeads

    nAttentionModules = config["nAttentionModules"]
    vocabSize = config["vocabSize"]
    maxSeqLen = config["T"]
    groups = config["groups"]
    ffMaker = feedForwardMaker(config, groups)
    model = Model(groups, vocabSize, nAttentionModules, nHeads, headDim, maxSeqLen, ffMaker = ffMaker)
    config["model"] = torch.compile(model)
    model.to(config["device"])

    if config["isDistributed"] and len(groups["pp"]) > 1:
        Group.syncModuleParametersInDPGroup_simple(model, groups["dp"])


# Copied from Karpahy's build-nanogpt/train_gpt2.py
def configure_optimizers(model, weight_decay, learning_rate, device_type):
    # start with all of the candidate parameters (that require grad)
    param_dict = {pn: p for pn, p in model.named_parameters()}
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    if master_process:
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    # Create AdamW optimizer and use the fused version if it is available
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    if master_process:
        print(f"using fused AdamW: {use_fused}")
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    return optimizer    

def makeOptim(config):
    
    model = config["model"]
    optim = configure_optimizers(model, config["weight_decay"], config["lr"], config["device_type"])
    config["optim"] = optim

def makeDataLoader(config):

    groups = config["groups"]
    dp = groups["dp"]

    numProcesses = len(dp) if config["isDistributed"] else 1
    dpRank = 0 if not config["isDistributed"] else dp.myRank()
    B = config["B"]
    T = config["T"]

    trainDataLoader = DataLoaderLite(B, T, dpRank, numProcesses, "train")
    valDataLoader = DataLoaderLite(B, T, dpRank, numProcesses, "val")

    config["train_dataLoader"] = trainDataLoader
    config["val_dataLoader"] = valDataLoader

def calcMicroStepsPerBatch(config):

    B = config["B"]   # Number of sequences per micro-batch
    T = config["T"]
    tokensPerBatch = config["tokensPerBatch"] 
    dp = config["groups"]["dp"]

    tokensPerMicroBatch = B*T
    tokensPerProcess  = tokensPerBatch // len(dp)
    microSteps = tokensPerProcess // tokensPerMicroBatch
    assert microSteps * tokensPerMicroBatch == tokensPerProcess

    config["microSteps"] = microSteps
    return microSteps

def makeTokenizer():

    tok = tiktoken.get_encoding('gpt2')
    return tok

def usage():

    print("Usage: python Main.py json-file")
    print("    Or")
    print("torchrun --nproc_per_node=<world_size> Main.py json-file")
    sys.exit(-1)

def initLogFile(config):
    if config["canPrint"]:
        logFileName = config["logFile"]
        baseDir = os.path.dirname(logFileName)
        os.makedirs(baseDir, exist_ok=True)
        config["logFileName"] = logFileName
        with open(logFileName, "w") as logFile:  # create a brand-new empty file
            logFile.write(str(config))
            logFile.write("")
            print(config)
            print("")

def init():

    if len(sys.argv) != 2:
        usage()

    configFileName = sys.argv[1]
    with open(configFileName, "r") as configFile:

        configStr = configFile.read()
        config = json.loads(configStr)
        initDDP(config)
        initLogFile(config)

    global master_process   # Karpathy's build nano_gpt
    master_process = config["canPrint"]
    makeDataLoader(config)

    makeModel(config)
    makeOptim(config)
    calcMicroStepsPerBatch(config)
    config['tokenizer'] = makeTokenizer()
    torch.set_float32_matmul_precision('high')
    return config
    


