import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import pdb
import datetime
import os

class Group:

    def __init__(self, name, memberRanks, ptGroup):

        self._name = name
        self._memberRanks = memberRanks.tolist()

        self._rank = torch.distributed.get_rank()        
        assert self._rank in self._memberRanks
        self._pos = self._memberRanks.index(self._rank)

        self._ptGroup = ptGroup

    def ptGroup(self):
        return self._ptGroup

    def rankOf(self, index):

        assert index >= 0 and index < len(self._memberRanks)
        return self._memberRanks[index]
    
    def memberRanks(self):
        return self._memberRanks

    def myPos(self):
        return self._pos

    def myRank(self):
        return self.rankOf(self.myPos())

    def __len__(self):
        return len(self._memberRanks)

    def __str__(self):
        return f"group = {self._name}, member ranks = {self._memberRanks}, my_rank = {self._rank}, pos = {self._pos}, size = {len(self)}"
    
    def __repr__(self):
        return str(self)
    
    def valid(self):
        return True
    
class InvalidGroup:

    def __init__(self, name):

        self.name = name

    def valid(self):
        return False
    
    def myPos(self):
        return 0
    
    def myRank(self):
        return 0
    
    def __len__(self):
        return 1

    def __str__(self):
        return f"[INVALID] group = {self.name}"
    
    def __repr__(self):
        return str(self)
    
class BackwardContext:

    def __init__(self, groups, model, transformer, numMicroSteps):

        self.groups = groups
        self.model = model
        self.transformer = transformer
        self.numMicroSteps = numMicroSteps
        self.curStep = 0

    def __enter__(self):
        return self
    
    def nextMicroStep(self):
        self.curStep += 1

        if isinstance(self.model, DDP):
            if self.curStep == self.numMicroSteps:
                self.model.require_backward_grad_sync = True
            else:
                self.model.require_backward_grad_sync = False

    def __exit__(self, exc_type, exc_val, exc_tb):

        dpGroup = self.groups["dp"]
        cpGroup = self.groups["cp"]

        isDistributed = dpGroup.valid()
        if exc_type is None and isDistributed:
            if self.transformer and len(cpGroup) > 1:
                # Sync Context Parallelism backward pass; With in the same dp group and cp group
                self.transformer.reduceGrads(avg = False)

            if self.model and not isinstance(self.model, DDP) and len(dpGroup) > 1: 
                reduceGrads(self.model, dpGroup, avg = True)
        return False
    
def assignedModuleIndices(group, totalModules):

    membersPerRank = totalModules // len(group)
    if membersPerRank == 0:
        raise Exception(f"PipelineParallelism Exception: memberPerRank = 0. Len group = {len(group)}, totalModules = {totalModules}")
    lastPos = group.myPos() == len(group) - 1

    startIdx = group.myPos() * membersPerRank
    endIdx = startIdx + membersPerRank

    # The last rank gets the reamining modules
    moduleIndices = torch.arange(startIdx, endIdx) if not lastPos else torch.arange(startIdx, totalModules)
    moduleIndices = moduleIndices.tolist()
    return moduleIndices
    

def syncModuleParametersInDPGroup_simple(model, dpGroup):

    #---------------------------------------------------------------------
    # Sync parameters of the model across the dp group, from rank 0
    # to other ranks. Uses a simple approach to copy all the parameters
    # at once. Should later work on a version that will sync buckets of
    # parameters.
    #---------------------------------------------------------------------

    for p in model.parameters():
        if not p.is_contiguous():
            p.data = p.data.contiguous()
    flattenedParams = torch.nn.utils.parameters_to_vector(model.parameters())

    # The first rank will broadcast its parameters to others, 
    # and others will receive params from the first rank.
    torch.distributed.broadcast(flattenedParams, src = dpGroup.rankOf(0), group = dpGroup.ptGroup())
    torch.nn.utils.vector_to_parameters(flattenedParams, model.parameters())


def reduceGrads(model, group, avg):

    #---------------------------------------------------------------------
    # Sync gradients of the model across the dp group, from rank 0
    # to other ranks. Uses a simple approach to copy all the gradients
    # at once. Should later work on a version that will sync buckets of
    # gradients.
    #---------------------------------------------------------------------

    grads = [param.grad for param in model.parameters() if param.grad is not None]
    if len(grads) == 0:
        return
    flatGrads = torch.nn.utils.parameters_to_vector(grads)
    torch.distributed.all_reduce(flatGrads, op = torch.distributed.ReduceOp.SUM, group = group.ptGroup())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if avg:
        flatGrads /= len(group)
    torch.nn.utils.vector_to_parameters(flatGrads, grads)


def createGroups_(DP, PP, CP, EP, TP, timeout = datetime.timedelta(seconds=10)):

    groups = {}
    allRanks = torch.arange(DP * PP * CP * EP * TP).view(DP, PP, CP, EP, TP)
    myRank = torch.distributed.get_rank()

    def createGroup(groupName, memberRanks):
        
        # All ranks must have identical calls to distributed.new_group, even if
        # they aren't part of the group:

        ptGroup = torch.distributed.new_group(memberRanks.tolist(), timeout = timeout)
        if myRank in memberRanks:
            groups[groupName] = Group(groupName, memberRanks, ptGroup)

    # TP
    for dp in range(DP):
        for pp in range(PP):
            for cp in range(CP):
                for ep in range(EP):
                        
                    memberRanks = allRanks[dp, pp, cp, ep, :]
                    createGroup("tp", memberRanks)

    # EP
    for dp in range(DP):
        for pp in range(PP):
            for cp in range(CP):
                for tp in range(TP):

                    memberRanks = allRanks[dp, pp, cp, :, tp]
                    createGroup("ep", memberRanks)

    # CP
    for dp in range(DP):
        for pp in range(PP):
            for ep in range(EP):
                for tp in range(TP):

                    memberRanks = allRanks[dp, pp, :, ep, tp]
                    createGroup("cp", memberRanks)

    # PP
    for dp in range(DP):
        for cp in range(CP):
            for ep in range(EP):
                for tp in range(TP):

                    memberRanks = allRanks[dp, :, cp, ep, tp]
                    createGroup("pp", memberRanks)

    # DP
    for pp in range(PP):
        for cp in range(CP):
            for ep in range(EP):
                for tp in range(TP):

                    memberRanks = allRanks[:, pp, cp, ep, tp]
                    createGroup("dp", memberRanks)

    return groups

def createInvalidGroups():

    groups = {}
    groups["tp"] = InvalidGroup("tp")
    groups["ep"] = InvalidGroup("ep")
    groups["cp"] = InvalidGroup("cp")
    groups["pp"] = InvalidGroup("pp")
    groups["dp"] = InvalidGroup("dp")
    return groups

def createGroups(DP, PP, CP, EP, TP, timeout = datetime.timedelta(seconds=10)):
    ddp = int(os.environ.get('RANK', -1)) != -1
    if ddp:
        return createGroups_(DP, PP, CP, EP, TP, timeout)
    else:
        return createInvalidGroups()
