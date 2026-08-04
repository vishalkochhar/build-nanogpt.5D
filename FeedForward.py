from vtb.t import MoE
from vtb.t import FFMaker
from vtb.dataparallel import DPFFMaker

def _moeConfig(env):

    envMoE = env["moe"]
    config = MoE.MoEConfig()
    config.embeddingDim = env["embeddingDim"]
    config.nSharedExerts = envMoE["nSharedExperts"]
    config.nExperts = envMoE["nExperts"]
    config.topK = envMoE["topK"]
    config.sharedExpansionFac = envMoE["sharedExpansionFac"]
    config.expansionFac = envMoE["expansionFac"]

    return config

def _feedForwardFunc(env, envMoE, linearExpansionFac):

    moeLayers = env.get("moeLayers", "")
    moeConfig = _moeConfig(env)
    print(moeConfig)
    return FFMaker.FFMaker(env["embeddingDim"], env["linearExpansionFac"], moeLayers, moeConfig, bias = False)

def _distributedFF(groups, env, envMoE, linearExpansionFac):

    moeLayers = env.get("moeLayers", "")
    moeConfig = _moeConfig(env)
    return DPFFMaker.DPFFMaker(env["groups"], env["embeddingDim"], env["linearExpansionFac"], moeLayers, moeConfig, bias = False)
    
def feedForwardMaker(env, groups):

    isDistributed = groups["tp"].valid()
    if isDistributed:
        return _distributedFF(groups, env, env["moe"], env["linearExpansionFac"])
    else:
        return _feedForwardFunc(env, env["moe"], env["linearExpansionFac"])
