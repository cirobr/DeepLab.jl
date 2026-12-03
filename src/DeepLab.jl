module DeepLab


export DeepLabV3

import Flux
import Flux: Chain, Conv, BatchNorm, Dropout, relu, AdaptiveMeanPool
import Metalhead

include("aspp.jl")
include("deeplabv3.jl")


end