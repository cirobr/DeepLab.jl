![alt text](https://github.com/cirobr/TinyMachines.jl/blob/main/images/logo-name-tm.png?raw=true)

# DeepLab.jl

[![Build Status](https://github.com/cirobr/TinyMachines.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/cirobr/TinyMachines.jl/actions/workflows/CI.yml?query=branch%3Amain)

DeepLab family of models for semantic segmentation.


## DeepLabV3

### Reference
* "Rethinking Atrous Convolution for Semantic Image Segmentation" ([arXiv](https://arxiv.org/abs/1706.05587)). Authors: Liang-Chieh Chen, George Papandreou, Florian Schroff, Hartwig Adam

### Implementation details
In the original paper, the ResNet encoder is modified so that the ASPP block replaces its blocks after stage four. In this implementation, the encoder (`backbone` kwarg) is kept unchanged and is chained along with the ASPP block.

Default backbone is a pretrained ResNet-101 (`timm/resnet101.tv2_in1k`) with `in_chans=ch_in`. Pass any Metalhead 0.10 model that supports `forward_intermediates` as `backbone` if you want a different one (e.g. ResNet-50).

### Syntax

```julia
# explicit backbone instantiation
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)

# model instantiation with default arguments, except for backbone
model = DeepLabV3(ch_in, ch_out;   # input/output channels
    backbone=bb,                   # backbone (if backbone=nothing, defaults to pre-trained ResNet-101)
    use_aux=false,                 # auxiliary head
    aspp_rates=(6,12,18),          # aspp dilation rates
)
```

Generalized aux head loss function detection (example):

```julia
function lossfn(model, X, y)
      if isnothing(model.aux_classifier)
            yhat = model(X)
            return Flux.mse(yhat, y)
      else
            yhat, aux = model(X, Val(:aux))
            return Flux.mse(yhat, y) + 0.4f0 * Flux.mse(aux, y)
      end
end
```

## Credits
Credits for the original architecture go to the references' authors, as aforementioned.

Credits for this implementation in Julia/Flux go to Ciro B Rosa.
* GitHub: https://github.com/cirobr
* LinkedIn: https://www.linkedin.com/in/cirobrosa/