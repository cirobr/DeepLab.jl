struct DeepLabV3Plus
    backbone
    aspp::ASPP
    low_level_conv::Chain          # 1×1 to reduce early features
    decoder::Chain                 # refinement after concat
    classifier::Conv
    aux_classifier::Union{Chain, Nothing}
    main_idx::Int
    low_idx::Int                   # early stage for skip
    aux_idx::Int
end

"""
    DeepLabV3Plus(ch_in=3, ch_out=19; backbone=nothing, use_aux=false, aspp_rates=(6,12,18))

DeepLabV3+ model.

Default backbone is a pretrained ResNet-101. Pass any Metalhead 0.10 model
that supports `forward_intermediates` as `backbone` if desired.

The auxiliary head (when enabled) is attached to an intermediate feature map
and can be used during training via `model(x, Val(:aux))`.
"""
function DeepLabV3Plus(ch_in::Int=3, ch_out::Int=19;
                       backbone=nothing,
                       use_aux::Bool=false,
                       aspp_rates::NTuple{3,Int}=(6,12,18))

    if isnothing(backbone)
        backbone = Metalhead.create_model("timm/resnet101.tv2_in1k"; in_chans=ch_in)
    end

    info = Metalhead.feature_info(backbone)
    main_idx = length(info)          # last stage (for ASPP)
    low_idx  = 2                     # early stage (typically stride 4)
    aux_idx  = max(1, main_idx - 1)

    dummy = randn(Float32, 64, 64, ch_in, 1)
    inter = Metalhead.forward_intermediates(backbone, dummy;
                                            indices=(low_idx, aux_idx, main_idx),
                                            intermediates_only=true)
    low_feat, aux_feat, main_feat = inter

    # ASPP on high-level features
    aspp = ASPP(size(main_feat, 3), 256; rates=aspp_rates)

    # 1×1 to reduce low-level channels (paper uses 48)
    low_level_conv = Chain(
        Conv((1,1), size(low_feat, 3) => 48; bias=false),
        BatchNorm(48),
        relu
    )

    # Decoder: concat + a few 3×3
    decoder = Chain(
        Conv((3,3), 256+48 => 256; pad=1, bias=false),
        BatchNorm(256),
        relu,
        Conv((3,3), 256 => 256; pad=1, bias=false),
        BatchNorm(256),
        relu
    )

    classifier = Conv((1,1), 256 => ch_out)

    aux_classifier = nothing
    if use_aux
        aux_classifier = Chain(
            Conv((3,3), size(aux_feat, 3) => 256; pad=1, bias=false),
            BatchNorm(256),
            relu,
            Dropout(0.1),
            Conv((1,1), 256 => ch_out)
        )
    end

    DeepLabV3Plus(backbone, aspp, low_level_conv, decoder, classifier,
                  aux_classifier, main_idx, low_idx, aux_idx)
end

function (m::DeepLabV3Plus)(x)
    inter = Metalhead.forward_intermediates(m.backbone, x;
                                            indices=(m.low_idx, m.main_idx),
                                            intermediates_only=true)
    low_feat, main_feat = inter

    # ASPP path
    aspp_out = m.aspp(main_feat)
    aspp_out = Flux.upsample_bilinear(aspp_out; size=size(low_feat)[1:2])

    # Low-level path
    low = m.low_level_conv(low_feat)

    # Decode
    cat_feat = cat(aspp_out, low; dims=3)
    decoded = m.decoder(cat_feat)
    logits = m.classifier(decoded)

    return Flux.upsample_bilinear(logits; size=size(x)[1:2])
end

function (m::DeepLabV3Plus)(x, ::Val{:aux})
    isnothing(m.aux_classifier) &&
        error("Model was built without auxiliary head (use_aux=false)")

    inter = Metalhead.forward_intermediates(m.backbone, x;
                                            indices=(m.low_idx, m.aux_idx, m.main_idx),
                                            intermediates_only=true)
    low_feat, aux_feat, main_feat = inter

    # Main path (same as above)
    aspp_out = m.aspp(main_feat)
    aspp_out = Flux.upsample_bilinear(aspp_out; size=size(low_feat)[1:2])
    low = m.low_level_conv(low_feat)
    cat_feat = cat(aspp_out, low; dims=3)
    decoded = m.decoder(cat_feat)
    main_logits = Flux.upsample_bilinear(m.classifier(decoded); size=size(x)[1:2])

    # Auxiliary path
    aux_logits = Flux.upsample_bilinear(m.aux_classifier(aux_feat); size=size(x)[1:2])

    return main_logits, aux_logits
end
