# Gadget reader through the port, user hooks, normalisation.

function s2_config(snap; extra_gas="", extra="", ptypes=(0, 4))
    sp = Dict(0 => """
    [[species]]
    name = "gas"
    ptype = 0
    size = { block = "HSML", fac = 0.5 }
    color = { block = "U", log = true }
    intensity = { block = "RHO", log = true }
    colormap = "OldSplotch"
    $extra_gas
    """, 4 => """
    [[species]]
    name = "stars"
    ptype = 4
    size = { block = "HSMS" }
    color = { block = "AGE", log = true }
    colormap = "Stars"
    """)
    t = """
    [input]
    snapshot = "$snap"
    $extra
    $(join([sp[p] for p in ptypes], "\n"))
    [camera]
    position = [500, 500, 1600]
    lookat = [500, 500, 500]
    sky = [0, 1, 0]
    fov = 50
    [output]
    file = "t"
    xres = 128
    """
    return splotch.config_from_dict(TOML.parse(t)), TOML.parse(t)
end

species_concat(slices, t) = splotch.concat_species([s for (k, s) in slices if k == t])

@testset "reader" begin
    d = syn_s2_data()
    @testset "S2 through the port" begin
        cfg, _ = s2_config(SNAPS.s2)
        slices, meta = splotch.read_snapshot_species(cfg, 0)
        gas = species_concat(slices, 1); st = species_concat(slices, 2)
        @test gas.pos == Float32.(d.gpos)
        @test gas.r == Float32.(d.ghsml) .* 0.5f0
        @test vec(gas.color) == Float32.(d.gu)
        @test gas.intensity == Float32.(d.grho)
        @test st.r == Float32.(d.shsms)
        @test vec(st.color) == Float32.(d.sage)
        @test all(==(1.0f0), st.intensity)              # XXXX -> fix = 1
        @test meta.boxsize == SYN_BOX
    end
    @testset "S3 per-file INFO and S5 Float64" begin
        cfg3, _ = s2_config(SNAPS.s3)
        s3, _ = splotch.read_snapshot_species(cfg3, 0)
        @test species_concat(s3, 2).pos == Float32.(d.spos)
        @test vec(species_concat(s3, 2).color) == Float32.(d.sage)
        @test species_concat(s3, 1).r == Float32.(d.ghsml) .* 0.5f0
        # file order: species order within each file
        @test first.(s3) == [1, 1, 1, 2, 1, 2]
        cfg5, _ = s2_config(SNAPS.s5)
        s5, _ = splotch.read_snapshot_species(cfg5, 0)
        @test species_concat(s5, 1).pos == Float32.(d.gpos)
    end
    @testset "read planning" begin
        cfg3, _ = s2_config(SNAPS.s3)
        files = splotch.snapshot_files(SNAPS.s3)
        for np in (1, 2, 3, 4, 7)
            parts = splotch.plan_slices(files, cfg3.species, np)
            @test length(parts) == np
            @test sum(sl -> sl.n, reduce(vcat, parts)) == SYN_NGAS + SYN_NSTAR
            counts = [sum(sl -> sl.n, p; init=0) for p in parts]
            @test maximum(counts) - minimum(counts) <= 1
            all3 = [splotch.read_snapshot_species(cfg3, 0; part=k, nparts=np)[1] for k in 1:np]
            gas = splotch.concat_species([s for sl in all3 for (t, s) in sl if t == 1])
            @test gas.pos == Float32.(d.gpos)
        end
    end
    @testset "missing block falls back" begin
        cfg, _ = s2_config(SNAPS.s2; ptypes=(4,))
        cfgm = splotch.config_from_dict(splotch.deep_merge(splotch.config_to_dict(cfg),
                                        Dict("species" => [Dict("color" => Dict("block" => "RHO"))])))
        slices, _ = splotch.read_snapshot_species(cfgm, 0)
        @test all(==(1.0f0), slices[1][2].color)
    end
    @testset "quantity hooks" begin
        splotch.register_functions!(Dict("twice_rho" => ctx -> 2 .* splotch.read_block(ctx, "RHO"),
                                         "wrong_len" => ctx -> zeros(ctx.n + 1),
                                         "with_nan" => ctx -> fill(NaN, ctx.n),
                                         "argscale" => ctx -> ctx.args["k"] .* splotch.read_block(ctx, "U"),
                                         "hot" => ctx -> splotch.read_block(ctx, "U") .> 500))
        cfg, _ = s2_config(SNAPS.s2; ptypes=(0,), extra_gas="")
        a, _ = splotch.read_snapshot_species(cfg, 0)
        mk(field, kv...) = splotch.config_from_dict(splotch.deep_merge(splotch.config_to_dict(cfg),
                                                    Dict("species" => [Dict(field => Dict(kv...))])))
        cf = mk("intensity", "block" => "XXXX", "function" => "twice_rho")
        b, _ = splotch.read_snapshot_species(cf, 0)
        cfac = mk("intensity", "fac" => 2.0)
        c, _ = splotch.read_snapshot_species(cfac, 0)
        @test b[1][2].intensity == c[1][2].intensity
        @test b[1][2].intensity == 2 .* a[1][2].intensity
        cw = mk("intensity", "block" => "XXXX", "function" => "wrong_len")
        err = try splotch.read_snapshot_species(cw, 0); nothing catch e; e end
        @test err isa ArgumentError && occursin("wrong_len", err.msg) && occursin("expected", err.msg)
        cn = mk("intensity", "block" => "XXXX", "function" => "with_nan")
        @test_throws ArgumentError splotch.read_snapshot_species(cn, 0)
        cna = mk("intensity", "block" => "XXXX", "function" => "with_nan", "allow_nonfinite" => true,
                 "nonfinite_value" => 3.0)
        @test all(==(3.0f0), splotch.read_snapshot_species(cna, 0)[1][1][2].intensity)
        ca = mk("color", "block" => "XXXX", "function" => "argscale", "args" => Dict("k" => 3.0))
        @test vec(splotch.read_snapshot_species(ca, 0)[1][1][2].color) ≈ 3 .* Float32.(d.gu)
        cfil = splotch.config_from_dict(splotch.deep_merge(splotch.config_to_dict(cfg),
                                                           Dict("species" => [Dict("filter" => Dict("function" => "hot"))])))
        f, _ = splotch.read_snapshot_species(cfil, 0)
        @test length(f[1][2]) == count(>(500), d.gu)
        @test_throws ArgumentError splotch.user_function("not_defined_anywhere")
    end
    @testset "normalisation" begin
        v = Float32[-1, 0, 1, 10, 100]
        r = splotch.transform!(v, true, false)
        @test v == Float32[-38, -38, 0, 1, 2]
        @test (r.min, r.max) == (0.0f0, 2.0f0)
        splotch.normclamp!(v, r)
        @test v == Float32[0, 0, 0, 0.5, 1]
        w = Float32[3, 3]
        splotch.normclamp!(w, splotch.transform!(w, false, false))
        @test w == Float32[1, 1]
        e = Float32[-5, -5]                       # nothing collected: C++ empty range gives 0
        re = splotch.transform!(e, true, false)
        splotch.normclamp!(e, re)
        @test e == Float32[0, 0]
        a = Float32[0, 1]
        splotch.transform!(a, false, true)
        @test a ≈ Float32[0, asinh(1)]
        # first_frame freezing and min/max overrides
        cfg, _ = s2_config(SNAPS.s2; ptypes=(0,), extra_gas="")
        cf = splotch.config_from_dict(splotch.deep_merge(splotch.config_to_dict(cfg),
            Dict("species" => [Dict("color" => Dict("range" => "first_frame"), "intensity" => Dict("min" => -4.0))])))
        st = splotch.RangeState()
        r1 = splotch.final_ranges([splotch.SpeciesRanges(splotch.FieldRange(1, 2), splotch.FieldRange(-5, -1),
                                                          splotch.FieldRange(), splotch.FieldRange())], cf, st)
        r2 = splotch.final_ranges([splotch.SpeciesRanges(splotch.FieldRange(0, 5), splotch.FieldRange(-6, 0),
                                                          splotch.FieldRange(), splotch.FieldRange())], cf, st)
        @test (r2[1].color.min, r2[1].color.max) == (1.0f0, 2.0f0)
        @test (r2[1].intensity.min, r2[1].intensity.max) == (-4.0f0, 0.0f0)
    end
end
