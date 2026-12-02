# Write a legacy scene table for a camera orbit around `center` (one row per frame), with the
# snapshot index running from `fidx0` to `fidx1` for time interpolation.

function main(file, center, radius, nframes, fidx0, fidx1; degrees=360.0)
    isfile(file) && error("$file exists; remove it first")
    open(file, "w") do io
        println(io, "camera_x camera_y camera_z lookat_x lookat_y lookat_z fidx")
        for k in 0:nframes-1
            φ = deg2rad(degrees * k / nframes)
            f = fidx0 + (fidx1 - fidx0) * k / max(nframes - 1, 1)
            println(io, join(round.((center[1] + radius * sin(φ), center[2], center[3] + radius * cos(φ),
                                     center[1], center[2], center[3], f); digits=4), " "))
        end
    end
    println("wrote $file")
end

file = "orbit.txt"
center = (1532.72, -2891.99, -1286.36)
radius = 20000.0
nframes = 240
fidx0 = 43.0
fidx1 = 45.0
main(file, center, radius, nframes, fidx0, fidx1)
