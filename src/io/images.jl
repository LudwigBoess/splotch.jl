# Image output. Images are `xres × yres × 3` arrays indexed by pixel (x, y); row y = 0 is the top
# of the written image (C++ Splotch orientation) unless `flip_y` is set.

"""8-bit quantisation of C++ Splotch: `clamp(trunc(256 c), 0, 255)`."""
@inline quantize8(c::Float32) = unsafe_trunc(UInt8, clamp(256.0f0 * c, 0.0f0, 255.0f0))

"""Convert an `xres × yres × 3` UInt8 image to a `yres × xres` matrix of `RGB{N0f8}`."""
function to_rgb_matrix(img8::AbstractArray{UInt8,3}; flip_y::Bool=false)
    xres, yres = size(img8, 1), size(img8, 2)
    out = Matrix{RGB{N0f8}}(undef, yres, xres)
    @inbounds for y in 1:yres, x in 1:xres
        row = flip_y ? yres - y + 1 : y
        out[row, x] = RGB{N0f8}(reinterpret(N0f8, img8[x, y, 1]), reinterpret(N0f8, img8[x, y, 2]),
                                reinterpret(N0f8, img8[x, y, 3]))
    end
    return out
end

"""TGA writer, provided by the ImageMagick extension."""
function write_tga end

"""Write an 8-bit image in `format` (`"png"`, `"ppm"`, `"tga"`); returns the file name."""
function write_image(path_noext::AbstractString, img8::AbstractArray{UInt8,3}, format::AbstractString;
                     flip_y::Bool=false)
    img = to_rgb_matrix(img8; flip_y)
    path = path_noext * "." * format
    if format == "png"
        PNGFiles.save(path, img)
    elseif format == "ppm"
        FileIO.save(FileIO.File{FileIO.format"PPMBinary"}(path), img)
    elseif format == "tga"
        hasmethod(write_tga, Tuple{String,typeof(img)}) ||
            throw(ArgumentError("output.format = \"tga\" needs the ImageMagick package: add it and `using ImageMagick`"))
        write_tga(path, img)
    else
        throw(ArgumentError("unknown output format $format"))
    end
    return path
end

"""Write the linear Float32 image as raw little-endian data (`3 × xres × yres`, channel fastest)."""
function write_raw(path::AbstractString, img::AbstractArray{Float32,3})
    xres, yres = size(img, 1), size(img, 2)
    buf = Array{Float32}(undef, 3, xres, yres)
    @inbounds for y in 1:yres, x in 1:xres, c in 1:3
        buf[c, x, y] = img[x, y, c]
    end
    open(path, "w") do io
        write(io, htol.(buf))
    end
    return path
end

"""Read an image written by C++ Splotch or by this package as an `xres × yres × 3` Float32 array in [0, 1]."""
function read_image(path::AbstractString)
    ext = lowercase(splitext(path)[2])
    img = ext == ".png" ? PNGFiles.load(path) :
          ext == ".ppm" ? FileIO.load(FileIO.File{FileIO.format"PPMBinary"}(path)) : FileIO.load(path)
    yres, xres = size(img)
    out = Array{Float32}(undef, xres, yres, 3)
    @inbounds for y in 1:yres, x in 1:xres
        c = RGB{N0f8}(img[y, x])
        out[x, y, 1] = Float32(red(c)); out[x, y, 2] = Float32(green(c)); out[x, y, 3] = Float32(blue(c))
    end
    return out
end
