x = randn(Float32, (256, 256, 3, 1))

# default: ResNet-101
model = DeepLabV3(3, 19)
yhat = model(x)
@test size(yhat) == (256, 256, 19, 1)

model = DeepLabV3(3, 19; use_aux=true)
yhat, aux = model(x, Val(:aux))
@test size(yhat) == (256, 256, 19, 1)
@test size(aux) == (256, 256, 19, 1)

model = DeepLabV3Plus(3, 19)
yhat = model(x)
@test size(yhat) == (256, 256, 19, 1)

model = DeepLabV3Plus(3, 19; use_aux=true)
yhat, aux = model(x, Val(:aux))
@test size(yhat) == (256, 256, 19, 1)
@test size(aux) == (256, 256, 19, 1)


# Resnet-50
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)
model = DeepLabV3(3, 19; backbone=bb)
yhat = model(x)
@test size(yhat) == (256, 256, 19, 1)

model = DeepLabV3Plus(3, 19; backbone=bb)
yhat = model(x)
@test size(yhat) == (256, 256, 19, 1)