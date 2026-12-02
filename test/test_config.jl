# TOML schema, legacy conversion, snapshot name templates.

@testset "config" begin
    minimal = """
    [input]
    snapshot = "snap_%03d"
    [[species]]
    colormap = "inferno"
    [camera]
    lookat = [1, 2, 3]
    fov = 30
    [output]
    file = "f"
    """
    @testset "schema defaults and strict keys" begin
        c = splotch.config_from_dict(TOML.parse(minimal))
        @test c.camera.lookat == [1.0, 2.0, 3.0]
        @test c.camera.fov === 30.0
        @test c.camera.sky == [0.0, 0.0, 1.0]
        @test c.render.gray_absorption == 0.2
        @test c.input.periodic
        @test c.output.format == "png"
        @test splotch.yres(c.output) == 800
        @test c.species[1].size.block == "XXXX"
        @test splotch.fixvalue(c.species[1].size, :size) == 1.0
        @test splotch.fixvalue(c.species[1].color, :absorption) == 0.0
        @test_throws ArgumentError splotch.config_from_dict(TOML.parse(minimal * "\n[render]\nbackendd = \"cpu\"\n"))
        @test_throws ArgumentError splotch.config_from_dict(TOML.parse(replace(minimal, "fov = 30" => "fov = 30\nfoo = 1")))
        bad = TOML.parse(replace(minimal, "colormap = \"inferno\"" => "colormap = \"inferno\"\ncolor = { blok = \"U\" }"))
        @test_throws ArgumentError splotch.config_from_dict(bad)
        bad2 = TOML.parse(replace(minimal, "colormap = \"inferno\"" => "colormap = \"inferno\"\ncolor = { range = \"fixed\" }"))
        @test_throws ArgumentError splotch.config_from_dict(bad2)
        bad3 = TOML.parse(replace(minimal, "file = \"f\"" => "file = \"f\"\nformat = \"jpg\""))
        @test_throws ArgumentError splotch.config_from_dict(bad3)
    end

    @testset "snapshot templates" begin
        @test splotch.snapshot_name("a/snapdir_%03d/snap_%03d", 45) == "a/snapdir_045/snap_045"
        @test splotch.snapshot_name("snap_%d", 7) == "snap_7"
        @test splotch.snapshot_name("snap", 7) == "snap"
    end

    @testset "deep merge" begin
        base = Dict("camera" => Dict("position" => [1.0, 2.0, 3.0], "fov" => 30.0),
                    "species" => [Dict("brightness" => 1.0, "name" => "gas"), Dict("name" => "stars")])
        m = splotch.deep_merge(base, Dict("camera" => Dict("position" => [nothing, 5.0, nothing]),
                                          "species" => [Dict("brightness" => 2.0)]))
        @test m["camera"]["position"] == [1.0, 5.0, 3.0]
        @test m["camera"]["fov"] == 30.0
        @test m["species"][1] == Dict("brightness" => 2.0, "name" => "gas")
        @test m["species"][2] == Dict("name" => "stars")
        @test base["camera"]["position"] == [1.0, 2.0, 3.0]
    end

    @testset "legacy parser" begin
        dir = mktempdir()
        p = joinpath(dir, "t.par")
        write(p, "a = 1 # comment\r\n#full comment\nb=TRUE\nc= x = y\nnokey\n=3\na=2\n")
        params, w = splotch.parse_par(p)
        @test params == ["a" => "2", "b" => "TRUE", "c" => "x = y"]
        @test length(w) == 3
        for s in ("t", "T", "y", "true", "TRUE", ".true.")
            @test splotch.legacy_bool(s)
        end
        for s in ("f", "n", "FALSE", ".false.")
            @test !splotch.legacy_bool(s)
        end
        @test_throws ArgumentError splotch.legacy_bool("maybe")
        @test splotch.present_list(16) == [4]
        @test splotch.present_list(1 + 16) == [0, 4]
    end

    @testset "legacy decks convert" begin
        dir = mktempdir()
        for f in ("demo.par", "g51.par", "sample.par", "explore_simulation.par", "show_palette.par")
            cp(joinpath(@__DIR__, "data", f), joinpath(dir, f))
            w = splotch.convert_par(joinpath(dir, f))
            toml = joinpath(dir, replace(f, ".par" => ".toml"))
            @test isfile(toml)
            d = TOML.parsefile(toml)
            c = splotch.config_from_dict(d)
            @test c isa splotch.Config
            # refuses to overwrite
            @test_throws ArgumentError splotch.convert_par(joinpath(dir, f))
        end
        demo = splotch.config_from_dict(TOML.parsefile(joinpath(dir, "demo.toml")))
        @test demo.input.snapshot == "/afs/mpa-garching.mpg.de/project/hydrosims/Leia/csf/snap_%03d"
        @test demo.input.fidx == 92
        @test !demo.input.periodic
        @test length(demo.species) == 2
        @test demo.species[1].size == splotch.FieldSpec(block="HSML", fac=0.5, fix=0.0, present=[0])
        @test demo.species[1].intensity.min ≈ -11.8784
        @test demo.species[2].ptype == 4
        @test demo.species[2].intensity.block == "XXXX"
        @test demo.camera.projection == "panorama"
        @test demo.camera.position == [235000.0, 222000.0, 246600.0]
        @test demo.render.sort == "z"
        @test demo.render.gray_absorption == 0.0001
        @test demo.output.format == "tga"
        @test demo.output.xres == 256 && demo.output.yres == 64
        @test endswith(demo.species[1].colormap, "palettes/OldSplotch.pal")
        pal = splotch.config_from_dict(TOML.parsefile(joinpath(dir, "show_palette.toml")))
        @test pal.input.format == "none"
        @test pal.output.colorbar
        g51 = TOML.parsefile(joinpath(dir, "g51.toml"))
        @test g51["output"]["file"] == "Ersol-result.tga"
    end

    @testset "legacy scene table" begin
        dir = mktempdir()
        p = joinpath(dir, "scenes.txt")
        write(p, "camera_x fidx brightness1\n1 44 2\n2 44 3\n3 45 4\n4 45 5\n")
        rows = splotch.read_scene_table(p; start=1, increment=2)
        @test first.(rows) == [1, 3]
        @test rows[1][2]["camera"]["position"] == [2.0, nothing, nothing]
        @test rows[1][2]["input"]["fidx"] == 44.0
        @test rows[2][2]["species"][2]["brightness"] == 5.0
        p10 = joinpath(dir, "old.txt")
        write(p10, "1 2 3 4 5 6 0 0 1 44\n7 8 9 4 5 6 0 0 1 45\n")
        rows = splotch.read_scene_table(p10)
        @test length(rows) == 2
        @test rows[2][2]["camera"]["position"] == [7.0, 8.0, 9.0]
        @test rows[2][2]["input"]["fidx"] == 45.0
    end
end
