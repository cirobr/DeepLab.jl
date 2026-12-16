using DeepLab
using Flux, Metalhead
using Test

@testset "DeepLab.jl" begin
    include("deeplabv3_tests.jl")
end
