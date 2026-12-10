module DeepLab


export DeepLabV3, DeepLabV3Plus, ASPP

import Flux
import Flux: Chain, Conv, BatchNorm, Dropout, relu, AdaptiveMeanPool
import Metalhead

include("aspp.jl")
include("deeplabv3.jl")
include("deeplabv3plus.jl")


end