# Dome and panorama projections through cube maps.

function render_cubemap!(state, cfg::Config)
    throw(ArgumentError("camera.projection = \"$(cfg.camera.projection)\" is not available yet"))
end
