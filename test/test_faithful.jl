# Quick smoke test for DeepLabV3Paper
# Run from the DeepLab.jl package root after adding the new file

using DeepLab
using Metalhead

function smoke_test()
    println("=== DeepLabV3Paper smoke test ===")

    for os in (32, 16, 8)
        println("\n--- OS = $os ---")
        model = DeepLabV3Paper(3, 19; os=os, use_aux=true)
        x = randn(Float32, 128, 128, 3, 1)

        y = model(x)
        println("main output size: ", size(y))

        y_main, y_aux = model(x, Val(:aux))
        println("aux  output size: ", size(y_aux))

        @assert size(y)[1:2] == size(x)[1:2]
        @assert size(y_aux)[1:2] == size(x)[1:2]
        @assert size(y, 3) == 19
    end

    println("\nAll OS variants passed.")
end

smoke_test()
