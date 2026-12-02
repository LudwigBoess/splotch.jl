# Colour maps and image output.

"""C++ Splotch `linearMap::getVal_const` for evenly spaced colours."""
function cpp_linear_map(cols::Vector{NTuple{3,Float64}}, x::Float64)
    n = length(cols)
    n == 1 && return cols[1]
    xs = [i * (1.0 / (n - 1)) for i in 0:n-1]
    x >= xs[end] && return cols[end]
    x <= xs[1] && return cols[1]
    idx = searchsortedfirst(xs, x) - 1          # lower_bound - begin
    idx > 0 && (idx -= 1)
    idx = min(n - 2, idx)
    frac = (x - xs[idx+1]) / (xs[idx+2] - xs[idx+1])
    return (1 - frac) .* cols[idx+1] .+ frac .* cols[idx+2]
end

@testset "colour maps" begin
    rng = StableRNG(7)
    for name in ("OldSplotch", "Stars", "M51", "LongFancy", "WhiteWhite")
        cs = splotch.get_colormap(name)
        path = isfile(joinpath(splotch.PALETTE_DIR, name * ".pal")) ? joinpath(splotch.PALETTE_DIR, name * ".pal") :
               joinpath(splotch.PALETTE_DIR, "absorption_palettes", name * ".pal")
        toks = split(read(path, String))
        n = parse(Int, toks[3])
        cols = [Tuple(parse.(Float64, toks[3+3i-2:3+3i]) ./ 255) for i in 1:n]
        xs = vcat(rand(rng, 100_000) .* 1.2 .- 0.1, [0.0, 1.0, 0.5])
        err = maximum(xs) do x
            a = splotch.colormap_rgb(cs, x)
            b = cpp_linear_map(cols, x)
            maximum(abs.(Float64.(a) .- b))
        end
        @test err <= 1e-6
    end
    @test splotch.get_colormap("inferno") isa ColorScheme
    r = splotch.get_colormap("OldSplotch"; reverse=true)
    @test splotch.colormap_rgb(r, 0.0) == splotch.colormap_rgb(splotch.get_colormap("OldSplotch"), 1.0)
    @test_throws ArgumentError splotch.get_colormap("no_such_map")
end

@testset "image output" begin
    dir = mktempdir()
    img8 = rand(StableRNG(3), UInt8, 7, 5, 3)
    for fmt in ("png", "ppm")
        p = splotch.write_image(joinpath(dir, "img"), img8, fmt)
        back = splotch.read_image(p)
        @test size(back) == (7, 5, 3)
        @test round.(UInt8, back .* 255) == img8
    end
    p = splotch.write_image(joinpath(dir, "flip"), img8, "png"; flip_y=true)
    back = splotch.read_image(p)
    @test round.(UInt8, back[:, end:-1:1, :] .* 255) == img8
    @test splotch.quantize8(1.0f0) == 0xff
    @test splotch.quantize8(0.5f0) == 0x80
    @test splotch.quantize8(-0.1f0) == 0x00
    raw = rand(Float32, 4, 3, 3)
    splotch.write_raw(joinpath(dir, "r.f32"), raw)
    b = reinterpret(Float32, read(joinpath(dir, "r.f32")))
    @test reshape(b, 3, 4, 3)[2, 3, 1] == raw[3, 1, 2]
end
