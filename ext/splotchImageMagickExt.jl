module splotchImageMagickExt

using splotch, ImageMagick, FileIO

splotch.write_tga(path::String, img::AbstractMatrix) = ImageMagick.save(FileIO.File{FileIO.format"TGA"}(path), img)

end
