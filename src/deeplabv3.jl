struct DeepLabV3
    backbone
    aspp::ASPP
    classifier::Conv
    aux_classifier::Union{Chain, Nothing}
    main_idx::Int
    aux_idx::Int
end

"""
    DeepLabV3(ch_in=3, ch_out=19; backbone=nothing, use_aux=false, aspp_rates=(6,12,18))

DeepLabV3 model.

Default backbone is a pretrained ResNet-101 (`timm/resnet101.tv2_in1k`) with
`in_chans=ch_in`. Pass any Metalhead 0.10 model that supports
`forward_intermediates` as `backbone` if you want a different one
(e.g. ResNet-50).

# Examples
```julia
model = DeepLabV3()                  # 3 → 19
model = DeepLabV3(1, 2)              # 1-channel input, 2 classes
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)
model = DeepLabV3(3, 19; backbone=bb, use_aux=true)
```
"""
function DeepLabV3(ch_in::Int=3, ch_out::Int=19;
                   backbone=nothing,
                   use_aux::Bool=false,
                   aspp_rates::NTuple{3,Int}=(6, 12, 18))

    if isnothing(backbone)
        backbone = Metalhead.create_model("timm/resnet101.tv2_in1k"; in_chans=ch_in)
    end

    info = Metalhead.feature_info(backbone)
    main_idx = length(info)
    aux_idx  = max(1, main_idx - 1)

    dummy = randn(Float32, 64, 64, ch_in, 1)
    inter = Metalhead.forward_intermediates(backbone, dummy;
                                            indices=(aux_idx, main_idx),
                                            intermediates_only=true)
    aux_feat, main_feat = inter

    in_ch = size(main_feat, 3)
    aspp = ASPP(in_ch, 256; rates=aspp_rates)
    classifier = Conv((1, 1), 256 => ch_out)

    aux_classifier = nothing
    if use_aux
        aux_ch = size(aux_feat, 3)
        aux_classifier = Chain(
            Conv((3, 3), aux_ch => 256; pad=1, bias=false),
            BatchNorm(256),
            relu,
            Dropout(0.1),
            Conv((1, 1), 256 => ch_out)
        )
    end

    DeepLabV3(backbone, aspp, classifier, aux_classifier, main_idx, aux_idx)
end

function (m::DeepLabV3)(x)
    feat = only(Metalhead.forward_intermediates(m.backbone, x;
                                       indices=(m.main_idx,),
                                       intermediates_only=true))
    logits = m.classifier(m.aspp(feat))
    return Flux.upsample_bilinear(logits; size=size(x)[1:2])
end

function (m::DeepLabV3)(x, ::Val{:aux})
    isnothing(m.aux_classifier) &&
        error("Model was built without auxiliary head (use_aux=false)")

    inter = Metalhead.forward_intermediates(m.backbone, x;
                                  indices=(m.aux_idx, m.main_idx),
                                  intermediates_only=true)
    aux_feat, feat = inter

    main_logits = Flux.upsample_bilinear(m.classifier(m.aspp(feat)); size=size(x)[1:2])
    aux_logits  = Flux.upsample_bilinear(m.aux_classifier(aux_feat); size=size(x)[1:2])
    return main_logits, aux_logits
end
