# Combining the frames of two renders pixel by pixel (e.g. gas and shocks rendered separately):
# each pair of input frames is read once, every requested combination is written, and frames are
# processed on all Julia threads.

"""
    read_tga(path) -> Matrix{RGB{N0f8}}

Read an 8-bit grey or 24/32-bit true-colour TGA file, uncompressed or run-length encoded (the
files C++ Splotch writes with `pictype` 0 and 3). Rows run from the top of the image; an alpha
channel is dropped.
"""
function read_tga(path::AbstractString)
    data = read(path)
    bad(msg) = throw(ArgumentError("$path: $msg"))
    length(data) >= 18 || bad("not a TGA file (shorter than its header)")
    idlen, cmaptype, itype = Int(data[1]), data[2], data[3]
    w = Int(data[13]) | Int(data[14]) << 8
    h = Int(data[15]) | Int(data[16]) << 8
    depth, desc = data[17], data[18]
    cmaptype == 0 || bad("colour-mapped TGA files are not supported")
    itype in (2, 3, 10, 11) || bad("TGA image type $itype is not supported (only true-colour and grey)")
    grey = itype in (3, 11)
    (grey ? depth == 8 : depth in (24, 32)) || bad("$depth bits per pixel are not supported for TGA type $itype")
    bpp = Int(depth) ÷ 8
    npix = w * h
    px = Vector{UInt8}(undef, npix * bpp)              # pixels in file order
    pos = 19 + idlen
    if itype in (2, 3)
        length(data) >= pos - 1 + npix * bpp || bad("truncated pixel data")
        copyto!(px, 1, data, pos, npix * bpp)
    else
        i = 0
        @inbounds while i < npix
            pos <= length(data) || bad("truncated run-length data")
            hdr = data[pos]; pos += 1
            n = Int(hdr & 0x7f) + 1
            i + n <= npix || bad("run-length packet runs past the end of the image")
            if hdr & 0x80 != 0                          # run: one pixel repeated n times
                pos + bpp - 1 <= length(data) || bad("truncated run-length data")
                for k in 0:n-1, c in 1:bpp
                    px[(i+k)*bpp+c] = data[pos+c-1]
                end
                pos += bpp
            else                                        # raw: n pixels
                pos + n * bpp - 1 <= length(data) || bad("truncated run-length data")
                copyto!(px, i * bpp + 1, data, pos, n * bpp)
                pos += n * bpp
            end
            i += n
        end
    end
    top = desc & 0x20 != 0                              # first stored row is the top row
    rtl = desc & 0x10 != 0                              # rows stored right to left
    img = Matrix{RGB{N0f8}}(undef, h, w)
    # rows of the matrix are contiguous in memory, rows of the file in the other direction: blocks of
    # 64 file rows keep both sides in cache
    @inbounds for r0 in 0:64:h-1, c in 0:w-1, r in r0:min(r0 + 63, h - 1)
        k = (r * w + c) * bpp
        row = top ? r + 1 : h - r
        col = rtl ? w - c : c + 1
        img[row, col] = grey ? RGB{N0f8}(reinterpret(N0f8, px[k+1]), reinterpret(N0f8, px[k+1]), reinterpret(N0f8, px[k+1])) :
                        RGB{N0f8}(reinterpret(N0f8, px[k+3]), reinterpret(N0f8, px[k+2]), reinterpret(N0f8, px[k+1]))
    end
    return img
end

"""Read a TGA, PNG or binary PPM image as a `height × width` matrix of `RGB{N0f8}` (alpha dropped)."""
function read_rgb8(path::AbstractString)
    ext = lowercase(splitext(path)[2])
    img = ext == ".tga" ? read_tga(path) :
          ext == ".png" ? PNGFiles.load(path) :
          ext == ".ppm" ? FileIO.load(FileIO.File{FileIO.format"PPMBinary"}(path)) :
          throw(ArgumentError("$path: unknown image format (TGA, PNG or PPM)"))
    return img isa Matrix{RGB{N0f8}} ? img : RGB{N0f8}.(img)
end

@inline wsum8(wa::Float32, a::N0f8, wb::Float32, b::N0f8) =
    reinterpret(N0f8, unsafe_trunc(UInt8, clamp(wa * Float32(reinterpret(UInt8, a)) + wb * Float32(reinterpret(UInt8, b)),
                                                 0.0f0, 255.0f0) + 0.5f0))

"""`clamp(wa·A + wb·B)` per channel of two 8-bit images, rounded to the nearest 8-bit value."""
function combine_images(A::Matrix{RGB{N0f8}}, B::Matrix{RGB{N0f8}}, wa::Real, wb::Real; alpha::Bool=false)
    out = Matrix{alpha ? RGBA{N0f8} : RGB{N0f8}}(undef, size(A))
    fa, fb = Float32(wa), Float32(wb)
    @inbounds for i in eachindex(A, B, out)
        a, b = A[i], B[i]
        r = wsum8(fa, red(a), fb, red(b)); g = wsum8(fa, green(a), fb, green(b)); bl = wsum8(fa, blue(a), fb, blue(b))
        out[i] = alpha ? RGBA{N0f8}(r, g, bl, one(N0f8)) : RGB{N0f8}(r, g, bl)
    end
    return out
end

function write_merged(path::AbstractString, img)
    ext = lowercase(splitext(path)[2])
    isempty(dirname(path)) || mkpath(dirname(path))
    if ext == ".png"
        PNGFiles.save(path, img)
    elseif ext == ".ppm"
        FileIO.save(FileIO.File{FileIO.format"PPMBinary"}(path), RGB{N0f8}.(img))
    else
        throw(ArgumentError("$path: merged frames are written as PNG or PPM"))
    end
    return path
end

"""
    merge_frames(a, b, frames, outputs...; alpha=false, io=stdout) -> Vector{String}

Combine the frames of two renders pixel by pixel. `a` and `b` are file name patterns with an
integer format (`"gas/dome_%04d.tga"`), `frames` the frame numbers, and each output is
`pattern => (wa, wb)`: that file gets `clamp(wa·A + wb·B, 0, 1)` per colour channel, rounded to
8 bits. Inputs are TGA (as written by C++ Splotch, uncompressed or run-length encoded), PNG or
PPM; outputs PNG (with an opaque alpha channel if `alpha`) or PPM. Both inputs of a frame must
have the same size. Each input frame is read once for all outputs; frames are processed on all
Julia threads. Returns the written files.

For opaque frames the ImageMagick operations of a per-frame shell loop are weighted sums:

    composite -blend 100x15 A.tga B.tga -alpha Set out.png     →  "out.png" => (1.0, 0.15)
    composite -dissolve 20 B.tga A.tga -alpha Set out.png      →  "out.png" => (0.8, 0.2)

(`-blend s x d` weights the first image by s %, the second by d %; `-dissolve p` lays the first
image with opacity p % over the second.) For example

    merge_frames("gas/dome_%04d.tga", "shocks/dome_%04d.tga", 0:962,
                 "blended/dome_%04d.png" => (1.0, 0.15), "dissolved/dome_%04d.png" => (0.8, 0.2);
                 alpha=true)
"""
function merge_frames(a::AbstractString, b::AbstractString, frames, outputs::Pair{<:AbstractString,<:Tuple{Real,Real}}...;
                      alpha::Bool=false, io::Union{Nothing,IO}=stdout)
    isempty(outputs) && throw(ArgumentError("merge_frames: no outputs given"))
    frames = collect(frames)
    n = length(frames)
    if n > 1
        for p in (a, b, first.(outputs)...)
            occursin(r"%0?\d*d", p) || throw(ArgumentError("merge_frames: pattern \"$p\" has no frame number (%d, %04d, …)"))
        end
    end
    written = Vector{Vector{String}}(undef, n)
    done = Threads.Atomic{Int}(0)
    step = max(1, n ÷ 20)
    iolock = ReentrantLock()
    t0 = time()
    Threads.@threads :dynamic for k in 1:n
        f = frames[k]
        fa, fb = snapshot_name(a, f), snapshot_name(b, f)
        A = read_rgb8(fa); B = read_rgb8(fb)
        size(A) == size(B) ||
            throw(DimensionMismatch("frame $f: $fa is $(size(A, 2))×$(size(A, 1)) pixels, $fb is $(size(B, 2))×$(size(B, 1))"))
        written[k] = [write_merged(snapshot_name(p, f), combine_images(A, B, w[1], w[2]; alpha)) for (p, w) in outputs]
        d = Threads.atomic_add!(done, 1) + 1
        if !isnothing(io) && (d % step == 0 || d == n)
            lock(iolock) do
                @printf(io, "merged %d / %d frames (%.1f s)\n", d, n, time() - t0)
            end
        end
    end
    return reduce(vcat, written; init=String[])
end
