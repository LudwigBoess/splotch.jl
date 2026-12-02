# Assemble rendered frames into an H.264 MP4 with FFMPEG.jl (add FFMPEG to your environment).

using FFMPEG

function main(pattern, out; fps=30, crf=18)
    isfile(out) && error("$out exists; remove it first")
    FFMPEG.exe(`-framerate $fps -i $pattern -c:v libx264 -pix_fmt yuv420p -crf $crf $out`)
end

pattern = "frames/r1_orbit_%05d.png"
out = "r1_orbit.mp4"
fps = 30
main(pattern, out; fps)
