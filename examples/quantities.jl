# User functions for examples/r2_cosmic_rays.toml. Each function receives a
# `splotch.QuantityContext` for one read slice and returns `ctx.n` values.
# `splotch`, `GadgetIO`, `GadgetUnits` and `Cosmology` are available without `using`.

"""Gas temperature in keV from the internal energy (GadgetUnits conversion for this snapshot)."""
function temperature_keV(ctx)
    u = splotch.read_block(ctx, "U")
    return u .* ctx.units.T_eV ./ 1.0e3
end

"""Ratio of cosmic-ray electron pressure to thermal pressure, (CReP) / ((γ − 1) ρ u)."""
function cre_to_thermal_pressure(ctx)
    γ = get(ctx.args, "gamma", 5 / 3)
    ρ = splotch.read_block(ctx, "RHO")
    u = splotch.read_block(ctx, "U")
    pcr = splotch.read_block(ctx, "CReP")
    return pcr ./ max.((γ - 1) .* ρ .* u, floatmin(Float32))
end

"""Shocked gas only: keep particles with Mach number above `ctx.args["mach_min"]`."""
shocked(ctx) = splotch.read_block(ctx, "MACH") .> get(ctx.args, "mach_min", 1.0)
