import torch
import pdb
import numpy as np

def generateZigZag_SubseqIndexes(posInCPGroup, cpGroupSize, masterSeqSize):

    # For the kth row in the CP group, we will use (k, k + CP, k + 2*CP, ...)
    return torch.arange(posInCPGroup, masterSeqSize, cpGroupSize)

def generateCausalMatrix(qIndexes, kIndexes):
    
    ii, jj = torch.meshgrid(qIndexes, kIndexes, indexing = "ij")
    result = ii - jj
    result = torch.where(result >= 0, False, True)
    return result

def zigZagPartition(M, localRank, nGPUs):
    
    #-------------------------------------------------------
    # M.shape = (B, T) or (B, T, D).
    #
    # We want to partition M along the T dimension. 
    # So, if we have T vectors, we will pick T // NGPus vectors
    # for this partition.
    #
    # localRank: position of this GPU in the CP group
    #-------------------------------------------------------

    assert M.ndim == 2 or M.ndim == 3   # (B, T) or (B, T, D)
    T = M.shape[1]
    dim = 1

    indices = torch.arange(localRank, T, nGPUs, device = M.device)
    partition = torch.index_select(M, dim, indices)
    return partition

def zigZagScatter(dest, partition, localRank, nGPUs):

    #-------------------------------------------------------
    # Eventually, we want to assemble all partitions of Q.
    # dest is the set into which we want to assemble the
    # partitions.
    #
    # localRank: position of this GPU in the CP group
    #
    # shape: (B, T, D)
    #-------------------------------------------------------
    T = dest.shape[1]
    assert dest.shape[0] ==  partition.shape[0]
    assert dest.shape[-1] == partition.shape[-1]
    dest[:, localRank : T : nGPUs, :] = partition
