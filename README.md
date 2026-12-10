![alt text](https://github.com/cirobr/TinyMachines.jl/blob/main/images/logo-name-tm.png?raw=true)

# DeepLab.jl

[![Build Status](https://github.com/cirobr/TinyMachines.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/cirobr/TinyMachines.jl/actions/workflows/CI.yml?query=branch%3Amain)

DeepLab family of models for semantic segmentation.

## DeepLabV3

### Reference
* "Rethinking Atrous Convolution for Semantic Image Segmentation" ([arXiv](https://arxiv.org/abs/1706.05587)).  
  Authors: Liang-Chieh Chen, George Papandreou, Florian Schroff, Hartwig Adam

### Implementation details
In the original paper the ResNet encoder is modified (atrous convolution in the later stages) so that the ASPP block effectively replaces the classification head and operates on denser feature maps.  

In this implementation the Metalhead 0.10 backbone is kept **completely untouched** (standard output stride = 32) and is simply chained with the ASPP module + final 1×1 classifier. The original classification head is discarded.

Default backbone is a pretrained ResNet-101 (`timm/resnet101.tv2_in1k`).  
Any Metalhead 0.10 model that supports `forward_intermediates` can be passed as the `backbone` argument (e.g. ResNet-50).

ASPP rates are programmable. Output stride is currently fixed at 32 (Metalhead’s ResNet port does not yet expose dilation / output-stride control).

### Syntax

```julia
using DeepLab, Metalhead

# explicit backbone (optional)
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)

# model instantiation
model = DeepLabV3(ch_in, ch_out;          # input / output channels
    backbone = bb,                        # nothing → pretrained ResNet-101
    use_aux = false,                      # auxiliary classifier head
    aspp_rates = (6, 12, 18),             # ASPP dilation rates
)
```

### Auxiliary-head loss (example)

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

## DeepLabV3Plus

### Reference
* "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation" ([arXiv](https://arxiv.org/abs/1802.02611)).  
  Authors: Liang-Chieh Chen, Yukun Zhu, George Papandreou, Florian Schroff, Hartwig Adam

### Implementation details
DeepLabV3Plus extends DeepLabV3 with a lightweight decoder and a skip connection from an early backbone stage, following the DeepLabv3+ paper.

- The ASPP module is applied to the high-level features (last residual stage).
- A low-level feature map (early stage, typically stride 4) is reduced to 48 channels with a 1×1 convolution.
- The ASPP output is bilinearly upsampled to the low-level resolution, concatenated with the reduced low-level features, and refined by two 3×3 convolutions.
- A final 1×1 classifier produces the logits, which are upsampled to the input resolution.
- The Metalhead backbone remains untouched (output stride = 32). The decoder recovers spatial detail via the skip connection.

Default backbone is a pretrained ResNet-101. Any Metalhead 0.10 model supporting `forward_intermediates` can be supplied.

### Syntax

```julia
using DeepLab, Metalhead

# explicit backbone (optional)
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)

# model instantiation
model = DeepLabV3Plus(ch_in, ch_out;      # input / output channels
    backbone = bb,                        # nothing → pretrained ResNet-101
    use_aux = false,                      # auxiliary classifier head
    aspp_rates = (6, 12, 18),             # ASPP dilation rates
)
```

### Auxiliary-head loss (example)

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
- Original architectures: Liang-Chieh Chen et al. (DeepLabv3 and DeepLabv3+ papers).
- Julia/Flux implementation: Ciro B Rosa.  
  - GitHub: https://github.com/cirobr  
  - LinkedIn: https://www.linkedin.com/in/cirobrosa/
- Design assistance and code sketches: Grok (xAI).
