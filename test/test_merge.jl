# Frame merging: TGA reading (the formats C++ Splotch writes, plus orientation, alpha and grey
# variants) and the per-channel weighted sum of two renders, against independently written files
# and exact rational arithmetic.

using splotch: PNGFiles, RGB, RGBA, N0f8, red, green, blue, alpha

"""Bytes of a TGA file of `img` (rows top first): `type` 2/10 colour or 3/11 grey, `depth` 24/32."""
function tga_bytes(img::Matrix{RGB{N0f8}}; type=2, depth=24, top=true, rtl=false)
    h, w = size(img)
    grey = type in (3, 11)
    hdr = UInt8[0, 0, type, 0, 0, 0, 0, 0, 0, 0, 0, 0, w % 256, w ÷ 256, h % 256, h ÷ 256,
                grey ? 8 : depth, (top ? 0x20 : 0x00) | (rtl ? 0x10 : 0x00)]
    pix = Vector{Vector{UInt8}}()                     # pixels in file order
    for r in 1:h, c in 1:w
        p = img[top ? r : h - r + 1, rtl ? w - c + 1 : c]
        v = reinterpret.(UInt8, (blue(p), green(p), red(p)))
        push!(pix, grey ? [v[3]] : depth == 32 ? [v..., 0x80] : collect(v))
    end
    body = UInt8[]
    if type in (2, 3)
        foreach(p -> append!(body, p), pix)
    else
        # runs of equal pixels (packets of at most 128), other pixels in raw packets
        i = 1
        while i <= length(pix)
            j = i
            while j < length(pix) && pix[j+1] == pix[i] && j - i < 127
                j += 1
            end
            if j > i
                push!(body, UInt8(0x80 | (j - i))); append!(body, pix[i]); i = j + 1
            else
                j = i
                while j < length(pix) && pix[j+1] != pix[j] && j - i < 127
                    j += 1
                end
                push!(body, UInt8(j - i)); foreach(p -> append!(body, p), pix[i:j]); i = j + 1
            end
        end
    end
    return vcat(hdr, body)
end

"""Random 8-bit image with flat areas (so that run-length packets occur)."""
function test_image(rng, h, w)
    img = [RGB{N0f8}(reinterpret(N0f8, rand(rng, UInt8)), reinterpret(N0f8, rand(rng, UInt8)),
                     reinterpret(N0f8, rand(rng, UInt8))) for _ in 1:h, _ in 1:w]
    img[2:4, :] .= RGB{N0f8}(0.2, 0.4, 0.6)
    img[:, 1:3] .= RGB{N0f8}(1, 1, 1)
    return img
end

"""Exact `clamp(round(wa·a + wb·b), 0, 255)` with rational weights, rounding halves up."""
exact8(wa::Rational, a, wb::Rational, b) = clamp(floor(Int, wa * Int(a) + wb * Int(b) + 1 // 2), 0, 255)
istie(wa::Rational, a, wb::Rational, b) = denominator(wa * Int(a) + wb * Int(b) + 1 // 2) == 1

@testset "frame merging" begin
    rng = StableRNG(11)
    dir = mktempdir()
    img = test_image(rng, 37, 300)                    # width > 256: two-byte header fields
    @testset "TGA type $type, $depth bit, top $top, right-to-left $rtl" for type in (2, 10), depth in (24, 32),
                                                                          top in (true, false), rtl in (false, true)
        p = joinpath(dir, "t.tga")
        write(p, tga_bytes(img; type, depth, top, rtl))
        @test splotch.read_tga(p) == img
    end
    @testset "grey TGA type $type" for type in (3, 11)
        p = joinpath(dir, "g.tga")
        write(p, tga_bytes(img; type))
        @test splotch.read_tga(p) == [RGB{N0f8}(red(c), red(c), red(c)) for c in img]
    end
    @testset "truncated TGA files are rejected" begin
        for type in (2, 10)
            b = tga_bytes(img; type)
            p = joinpath(dir, "short.tga")
            write(p, b[1:end-5])
            @test_throws ArgumentError splotch.read_tga(p)
        end
        write(joinpath(dir, "cmap.tga"), UInt8[0, 1, 1, zeros(UInt8, 15)...])
        @test_throws ArgumentError splotch.read_tga(joinpath(dir, "cmap.tga"))
    end

    @testset "merged frames equal the exact weighted sums" begin
        nf = 4
        A = [test_image(rng, 40, 64) for _ in 1:nf]
        B = [test_image(rng, 40, 64) for _ in 1:nf]
        for k in 1:nf                                   # TGA flavours of C++ Splotch and PNG inputs
            write(joinpath(dir, "gas_$(lpad(k - 1, 4, '0')).tga"), tga_bytes(A[k]; type=isodd(k) ? 2 : 10))
            PNGFiles.save(joinpath(dir, "shocks_$(lpad(k - 1, 4, '0')).png"), B[k])
        end
        weights = [(1 // 1, 3 // 20), (4 // 5, 1 // 5)]   # -blend 100x15, -dissolve 20
        outs = [joinpath(dir, "blended", "dome_%04d.png"), joinpath(dir, "dissolved", "dome_%04d.ppm")]
        files = merge_frames(joinpath(dir, "gas_%04d.tga"), joinpath(dir, "shocks_%04d.png"), 0:nf-1,
                             (outs[j] => Float64.(weights[j]) for j in 1:2)...; io=nothing)
        @test length(files) == 2nf && all(isfile, files)
        nties = 0; nbad = 0
        for k in 1:nf, (j, (wa, wb)) in enumerate(weights)
            f = splotch.snapshot_name(outs[j], k - 1)
            M = splotch.read_rgb8(f)
            for i in eachindex(M), ch in (red, green, blue)
                a, b = reinterpret(UInt8, ch(A[k][i])), reinterpret(UInt8, ch(B[k][i]))
                d = Int(reinterpret(UInt8, ch(M[i]))) - exact8(wa, a, wb, b)
                tie = istie(wa, a, wb, b)
                nties += tie
                nbad += tie ? abs(d) > 1 : d != 0
            end
        end
        @test nbad == 0
        @test nties > 0                                  # the tie rule was exercised
        # opaque alpha channel on request
        f = merge_frames(joinpath(dir, "gas_%04d.tga"), joinpath(dir, "shocks_%04d.png"), 0:0,
                         joinpath(dir, "alpha_%04d.png") => (1.0, 0.15); alpha=true, io=nothing)
        P = PNGFiles.load(only(f))
        @test eltype(P) <: RGBA && all(c -> alpha(c) == 1, P)
        @test RGB{N0f8}.(P) == splotch.read_rgb8(splotch.snapshot_name(outs[1], 0))
    end

    @testset "mismatched sizes and patterns without frame numbers are rejected" begin
        PNGFiles.save(joinpath(dir, "small_0000.png"), test_image(rng, 10, 10))
        PNGFiles.save(joinpath(dir, "small_0001.png"), test_image(rng, 10, 10))
        @test_throws Exception merge_frames(joinpath(dir, "gas_%04d.tga"), joinpath(dir, "small_%04d.png"), 0:0,
                                            joinpath(dir, "x_%04d.png") => (1.0, 1.0); io=nothing)
        @test_throws ArgumentError merge_frames(joinpath(dir, "gas_%04d.tga"), joinpath(dir, "small_%04d.png"), 0:1,
                                                joinpath(dir, "same.png") => (1.0, 1.0); io=nothing)
    end
end
