module DeepLab


export DeepLabV3, DeepLabV3Paper

import Flux
import Flux: Chain, Conv, BatchNorm, Dropout, relu, AdaptiveMeanPool
import Metalhead

include("aspp.jl")
include("deeplabv3.jl")
include("deeplabv3_paper.jl")


end