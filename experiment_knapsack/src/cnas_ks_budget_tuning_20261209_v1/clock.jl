# One integer Windows QPC clock, shared with Python perf_counter_ns.
if !isdefined(@__MODULE__, :CN_QPC_FREQUENCY)
    const CN_QPC_FREQUENCY = if Sys.iswindows()
        frequency=Ref{Int64}(0)
        ccall((:QueryPerformanceFrequency,"kernel32"),Int32,(Ref{Int64},),frequency)!=0 || error("QPC frequency unavailable")
        frequency[]>0 || error("Invalid QPC frequency")
        frequency[]
    else
        Int64(1_000_000_000)
    end
    function cn_qpc_ns()
        if Sys.iswindows()
            counter=Ref{Int64}(0)
            ccall((:QueryPerformanceCounter,"kernel32"),Int32,(Ref{Int64},),counter)!=0 || error("QPC counter unavailable")
            return Int64(div(Int128(counter[])*1_000_000_000,CN_QPC_FREQUENCY))
        end
        return Int64(time_ns())
    end
    cn_now()=Float64(cn_qpc_ns())/1e9
end
