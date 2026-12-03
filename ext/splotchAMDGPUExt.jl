module splotchAMDGPUExt

using splotch, AMDGPU

splotch.gpu_backend(::Val{:rocm}) = ROCBackend()
splotch.device_name(::ROCBackend) = "ROCm: " * string(AMDGPU.device())
splotch.device_count(::Val{:rocm}) = length(AMDGPU.devices())
splotch.select_device!(::Val{:rocm}, i::Integer) = AMDGPU.device!(AMDGPU.devices()[i+1])
splotch.device_memory(::ROCBackend) = Int(AMDGPU.HIP.properties(AMDGPU.device()).totalGlobalMem)

end
