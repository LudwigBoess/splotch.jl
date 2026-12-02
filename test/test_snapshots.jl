# Exact read-back of the synthetic snapshots through GadgetIO.

@testset "synthetic snapshots: exact read-back" begin
    snaps = SNAPS
    d = syn_s2_data()

    @testset "S2 single file, Float32/UInt32" begin
        h = read_header(snaps.s2)
        @test h.npart == Int32[SYN_NGAS, 0, 0, 0, SYN_NSTAR, 0]
        @test h.boxsize == SYN_BOX
        @test read_block(snaps.s2, "POS"; parttype=0) == Float32.(d.gpos)
        @test read_block(snaps.s2, "POS"; parttype=4) == Float32.(d.spos)
        @test read_block(snaps.s2, "HSML"; parttype=0) == Float32.(d.ghsml)
        @test read_block(snaps.s2, "RHO"; parttype=0) == Float32.(d.grho)
        @test read_block(snaps.s2, "U"; parttype=0) == Float32.(d.gu)
        @test read_block(snaps.s2, "HSMS"; parttype=4) == Float32.(d.shsms)
        @test read_block(snaps.s2, "AGE"; parttype=4) == Float32.(d.sage)
        @test read_block(snaps.s2, "VEL"; parttype=4) == Float32.(d.svel)
        @test read_block(snaps.s2, "ID"; parttype=0) == UInt32.(d.gid)
        @test read_block(snaps.s2, "ID"; parttype=4) == UInt32.(d.sid)
        @test eltype(read_block(snaps.s2, "POS"; parttype=0)) == Float32
    end

    @testset "S5 single file, Float64/UInt64" begin
        @test read_block(snaps.s5, "POS"; parttype=0) == d.gpos
        @test read_block(snaps.s5, "HSMS"; parttype=4) == d.shsms
        @test read_block(snaps.s5, "ID"; parttype=4) == d.sid
        @test eltype(read_block(snaps.s5, "RHO"; parttype=0)) == Float64
    end

    @testset "S3 four sub-files with per-file INFO" begin
        infos = [read_info("$(snaps.s3).$k") for k in 0:3]
        pos_info(k) = only(filter(l -> l.block_name == "POS", infos[k+1]))
        @test pos_info(0).is_present[5] == 0
        @test pos_info(2).is_present[5] == 1
        @test !any(l -> l.block_name == "HSMS", infos[1])
        gas = reduce(hcat, [read_block("$(snaps.s3).$k", "POS"; parttype=0) for k in 0:3])
        @test gas == Float32.(d.gpos)
        stars = reduce(hcat, [read_block("$(snaps.s3).$k", "POS"; parttype=4) for k in 2:3])
        @test stars == Float32.(d.spos)
        @test read_block(snaps.s3, "POS"; parttype=0) == Float32.(d.gpos)
        # GadgetIO's multi-file read takes INFO from sub-file 0, which has no AGE block here,
        # so blocks missing from file 0 are read per sub-file.
        age = reduce(vcat, [read_block("$(snaps.s3).$k", "AGE"; parttype=4) for k in 2:3])
        @test age == Float32.(d.sage)
    end

    @testset "S4 shuffled sub-files" begin
        tr = S4TRUTH
        for (snap, f) in ((0, 0.0), (1, 1.0))
            base = "$(snaps.s4)_$(lpad(snap, 3, '0'))"
            pos = read_block(base, "POS"; parttype=0)
            ids = read_block(base, "ID"; parttype=0)
            x = tr.c0 .+ tr.c1 .* f .+ tr.c2 .* f^2 .+ tr.c3 .* f^3
            for (j, id) in enumerate(ids)
                i = (Int(id) - 3) ÷ 7
                @test pos[:, j] == Float32.(mod.(x[:, i], SYN_BOX))
            end
            @test length(ids) == tr.ngas - 100
        end
    end
end
