struct DilatedBottleneck
    conv1::Conv
    bn1::BatchNorm
    conv2::Conv
    bn2::BatchNorm
    conv3::Conv
    bn3::BatchNorm
    downsample::Union{Chain, Nothing}
end

function DilatedBottleneck(inplanes::Int, planes::Int; stride::Int=1, rate::Int=2, expansion::Int=4)
    outplanes = planes * expansion
    conv1 = Conv((1,1), inplanes => planes; bias=false)
    bn1   = BatchNorm(planes)
    conv2 = Conv((3,3), planes => planes; stride=stride, pad=rate, dilation=rate, bias=false)
    bn2   = BatchNorm(planes)
    conv3 = Conv((1,1), planes => outplanes; bias=false)
    bn3   = BatchNorm(outplanes)

    downsample = nothing
    if stride != 1 || inplanes != outplanes
        downsample = Chain(
            Conv((1,1), inplanes => outplanes; stride=stride, bias=false),
            BatchNorm(outplanes)
        )
    end

    DilatedBottleneck(conv1, bn1, conv2, bn2, conv3, bn3, downsample)
end

function (b::DilatedBottleneck)(x)
    residual = x
    out = relu.(b.bn1(b.conv1(x)))
    out = relu.(b.bn2(b.conv2(out)))
    out = b.bn3(b.conv3(out))
    if !isnothing(b.downsample)
        residual = b.downsample(x)
    end
    return relu.(out .+ residual)
end

struct DeepLabV3Paper
    backbone
    dilated_stage
    aspp::ASPP
    classifier::Conv
    aux_classifier::Union{Chain, Nothing}
    stop_idx::Int
end

"""
    DeepLabV3Paper(ch_in=3, ch_out=19; backbone=nothing, use_aux=false,
                      aspp_rates=(6,12,18), os=16)

Paper-faithful DeepLabV3 restricted to ResNet backbones.

Extracts features via `forward_intermediates` and optionally replaces
the final stage(s) with dilated Bottleneck blocks to control output stride.

- `os=32`: full unmodified backbone
- `os=16`: cut after layer3 + dilated stage (rate=2)
- `os=8` : cut after layer2 + dilated stage (rate=4)

Default backbone is pretrained ResNet-101.
"""
function DeepLabV3Paper(ch_in::Int=3, ch_out::Int=19;
                           backbone=nothing,
                           use_aux::Bool=false,
                           aspp_rates::NTuple{3,Int}=(6, 12, 18),
                           os::Int=16)

    os in (8, 16, 32) || error("os must be 8, 16 or 32")

    if isnothing(backbone)
        backbone = Metalhead.create_model("timm/resnet101.tv2_in1k"; in_chans=ch_in)
    end

    info = Metalhead.feature_info(backbone)
    length(info) >= 5 || error("Backbone does not look like a ResNet")

    if os == 32
        stop_idx = length(info)
        dil_rate = 1
        n_dilated = 0
    elseif os == 16
        stop_idx = 4
        dil_rate = 2
        n_dilated = 3
    else # os == 8
        stop_idx = 3
        dil_rate = 4
        n_dilated = 3
    end

    dummy = randn(Float32, 64, 64, ch_in, 1)
    feat = only(Metalhead.forward_intermediates(backbone, dummy;
                                                 indices=(stop_idx,),
                                                 intermediates_only=true,
                                                 stop_early=true))
    in_ch = size(feat, 3)

    if n_dilated == 0
        dilated_stage = identity
        aspp_in = in_ch
    else
        blocks = [DilatedBottleneck(i == 1 ? in_ch : 2048, 512; rate=dil_rate) for i in 1:n_dilated]
        dilated_stage = Chain(blocks...)
        aspp_in = 2048
    end

    # Scale ASPP rates with output stride (paper convention)
    rates = if os == 8
        aspp_rates .* 2
    elseif os == 32
        max.(aspp_rates .÷ 2, 1)
    else
        aspp_rates
    end

    aspp = ASPP(aspp_in, 256; rates=rates)
    classifier = Conv((1,1), 256 => ch_out)

    aux_classifier = nothing
    if use_aux
        aux_classifier = Chain(
            Conv((3,3), in_ch => 256; pad=1, bias=false),
            BatchNorm(256),
            relu,
            Dropout(0.1),
            Conv((1,1), 256 => ch_out)
        )
    end

    DeepLabV3Paper(backbone, dilated_stage, aspp, classifier, aux_classifier, stop_idx)
end

function (m::DeepLabV3Paper)(x)
    feat = only(Metalhead.forward_intermediates(m.backbone, x;
                                                 indices=(m.stop_idx,),
                                                 intermediates_only=true,
                                                 stop_early=true))
    feat = m.dilated_stage(feat)
    logits = m.classifier(m.aspp(feat))
    return Flux.upsample_bilinear(logits; size=size(x)[1:2])
end

function (m::DeepLabV3Paper)(x, ::Val{:aux})
    isnothing(m.aux_classifier) &&
        error("Model was built without auxiliary head (use_aux=false)")

    feat = only(Metalhead.forward_intermediates(m.backbone, x;
                                                 indices=(m.stop_idx,),
                                                 intermediates_only=true,
                                                 stop_early=true))

    aux_logits = Flux.upsample_bilinear(m.aux_classifier(feat); size=size(x)[1:2])

    feat = m.dilated_stage(feat)
    main_logits = Flux.upsample_bilinear(m.classifier(m.aspp(feat)); size=size(x)[1:2])

    return main_logits, aux_logits
end
