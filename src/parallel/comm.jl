# Communication between processes (Distributed.jl). A `Comm` is a group of worker processes that
# renders frames together (data-parallel); `LocalComm` is the single-process case.

abstract type Comm end

"""Single process: everything runs locally."""
struct LocalComm <: Comm end

"""A group of worker processes `pids` (the first one leads)."""
struct DistributedComm <: Comm
    pids::Vector{Int}
end

nranks(::LocalComm) = 1
nranks(c::DistributedComm) = length(c.pids)

"""Call `f(rank, args...)` on every member (rank = 1 … n); results in rank order."""
run_all(::LocalComm, f, args...) = [f(1, args...)]
function run_all(c::DistributedComm, f, args...)
    tasks = [Threads.@spawn remotecall_fetch(f, p, k, args...) for (k, p) in enumerate(c.pids)]
    return fetch.(tasks)
end

"""Reduce per-species ranges (vectors of `SpeciesRanges`) by elementwise min/max."""
allreduce_minmax(rs::AbstractVector) = reduce((a, b) -> merge.(a, b), rs)

"""
    sum_images!(c)

Binary-tree sum of the host float images held by the members (`WORKER_STATE[].himg`): in round
k, member i adds the image of member i + 2^k. The total ends up on the leader (`c.pids[1]`).
"""
function sum_images!(c::DistributedComm)
    n = length(c.pids)
    step = 1
    while step < n
        @sync for i in 1:2step:n
            j = i + step
            j <= n || continue
            pi, pj = c.pids[i], c.pids[j]
            @async remotecall_fetch(pull_add_image!, pi, pj)
        end
        step *= 2
    end
    return nothing
end

"""Bucket `r` of this worker's outgoing ID-exchange buckets."""
take_bucket(r::Int) = WORKER_STATE[].outbox[r]
