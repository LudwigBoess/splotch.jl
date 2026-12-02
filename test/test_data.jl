# Real snapshots (SPLOTCH_TEST_DATA=1, Aurora paths): per-file INFO handling.

const R1_ORIG = "/lus/flare/projects/CRsInCosmoSims/Gadget/Dianoga/d239105/agn_myvisc/snapdir_%03d/snap_%03d"
const R1_FIXED = "/lus/flare/projects/CRsInCosmoSims/libs/splotch_testdata/d239105_agn_myvisc_infofix/snapdir_%03d/snap_%03d"

function r1_config(snap)
    sp(t, size, col, int) = """
    [[species]]
    ptype = $t
    size = { block = "$size" }
    color = { block = "$col" }
    intensity = { block = "$int" }
    colormap = "OldSplotch"
    """
    t = """
    [input]
    snapshot = "$snap"
    fidx = 45
    $(sp(0, "HSML", "MASS", "U"))
    $(sp(1, "XXXX", "MASS", "XXXX"))
    $(sp(2, "XXXX", "MASS", "XXXX"))
    $(sp(3, "XXXX", "MASS", "XXXX"))
    $(sp(4, "HSMS", "MASS", "AGE"))
    $(sp(5, "XXXX", "MASS", "BHMA"))
    [camera]
    lookat = [0, 0, 0]
    [output]
    file = "t"
    """
    return splotch.config_from_dict(TOML.parse(t))
end

@testset "real snapshots: per-file INFO (R1 original vs INFO-corrected)" begin
    a, _ = splotch.read_snapshot_species(r1_config(R1_ORIG), 45; ids=true, vel=true)
    b, _ = splotch.read_snapshot_species(r1_config(R1_FIXED), 45; ids=true, vel=true)
    @test first.(a) == first.(b)
    for ((ta, sa), (tb, sb)) in zip(a, b)
        for f in (:pos, :r, :color, :intensity, :id, :vel)
            @test getfield(sa, f) == getfield(sb, f)
        end
    end
    stars = splotch.concat_species([s for (t, s) in a if t == 5])
    @test length(stars) == 540_395
    @test maximum(stars.color) < 1e-2                      # star masses; type-3 masses are ~273
    t3 = splotch.concat_species([s for (t, s) in a if t == 4])
    @test length(t3) == 2_168_845
    @test minimum(t3.color) > 1                       # type-3 masses (minimum 6.2) are far above star masses
end
