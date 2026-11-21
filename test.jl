const CONDA_ENV_DIR = "/home/jacneto/tcc/Modeling-test-judi.jl/.CondaPkg/.pixi/envs/default"

ENV["DEVITO_OPT"] = "advanced"
ENV["DEVITO_AUTOTUNING"] = "off"
ENV["DEVITO_LANGUAGE"] = "openmp"
ENV["PYTHONWARNINGS"] = "ignore"
ENV["DEVITO_PLATFORM"] = "intel64"
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"] = "$CONDA_ENV_DIR/bin/python"
ENV["JULIA_PYTHONCALL_LIB"] = "$CONDA_ENV_DIR/lib/libpython3.12.so"
ENV["PATH"] = "$CONDA_ENV_DIR/bin:" * get(ENV, "PATH", "")

using SegyIO
using JUDI, LinearAlgebra
using Printf
using Dates

function main()
    nsrc = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 64
    nsrc >= 1 || error("nsrc deve ser >= 1")

    total_start_time = time()
    JUDI.set_serial()

    println("--------------------------------------------------")
    println("Iniciando Simulação de Modeling Serial (Batch)")
    println("Scheduler: SERIAL_BATCH | Workers: 1 | Fontes: $nsrc")
    println("--------------------------------------------------")
    println("Definindo modelos e geometria...")

    shape   = (201, 201, 201)
    spacing = (10f0, 10f0, 10f0)
    origin  = (0f0, 0f0, 0f0)

    vp = ones(Float32, shape) .* 1.4f0
    vp[:, :, 40:end] .= 5f0

    model = Model(shape, spacing, origin, (1f0 ./ vp) .^ 2f0)
    opt = Options(space_order=8)

    # Diagonal 3D do modelo (distância máxima fonte -> receptor)
    model_size_x = (shape[1] - 1) * spacing[1]
    model_size_y = (shape[2] - 1) * spacing[2]
    model_size_z = (shape[3] - 1) * spacing[3]

    max_dist_m = sqrt(model_size_x^2 + model_size_y^2 + model_size_z^2)
    v_min_ms   = minimum(vp) * 1000f0
    record_time_raw = (max_dist_m / v_min_ms) * 1000f0 + 200f0

    # Garante divisibilidade exata por sampling_rate
    sampling_rate = 2f0
    record_time = ceil(record_time_raw / sampling_rate) * sampling_rate
    nt_samples  = ceil(Int, record_time / sampling_rate)

    println("Tempo ajustado: $record_time ms ($nt_samples amostras)")

    f0      = 0.01f0
    wavelet = ricker_wavelet(record_time, sampling_rate, f0)

    # --- Fontes ---
    xsrc_vec = nsrc == 1 ? [0f0] : range(0f0, (shape[1]-1)*spacing[1], length=nsrc)
    ysrc_vec = nsrc == 1 ? [0f0] : range(0f0, (shape[2]-1)*spacing[2], length=nsrc)
    zsrc_vec = range(20f0, stop=20f0, length=nsrc)
    xsrc_all = convertToCell(xsrc_vec)
    ysrc_all = convertToCell(ysrc_vec)
    zsrc_all = convertToCell(zsrc_vec)

    # --- Receptores 3D ---
    nxrec = shape[1]
    nyrec = shape[2]
    xrec  = range(2f0*spacing[1], (shape[1]-3)*spacing[1], length=nxrec)
    yrec  = range(2f0*spacing[2], (shape[2]-3)*spacing[2], length=nyrec)
    zrec  = spacing[3]

    xrec_g, yrec_g, zrec_g = setup_3D_grid(xrec, yrec, zrec)

    exec_id = "$(Dates.format(now(), "yyyymmdd_HHMMSS"))_SERIAL_BATCH_$(rand(UInt32))"
    log_dir = "out/serial_batch_$(exec_id)/SERIAL_BATCH"
    mkpath(log_dir)

    logfile = joinpath(log_dir, "worker_0_tasks.log")
    open(logfile, "w") do io
        @printf(io, "=========================================\n")
        @printf(io, "Scheduler: SERIAL_BATCH\n")
        @printf(io, "Worker (rank): 0\n")
        @printf(io, "Hostname: %s\n", gethostname())
        @printf(io, "Total workers: 1\n")
        @printf(io, "Total shots (batch): %d\n", nsrc)
        @printf(io, "=========================================\n")
        @printf(io, "task_id,setup_time,compute_wall,judi_kernel_time,compute_overhead,total_time\n")
    end

    println("Iniciando simulação serial em batch ($nsrc fontes)...")
    flush(stdout)

    setup_start = time()
    src_geom = Geometry(xsrc_all, ysrc_all, zsrc_all; dt=sampling_rate, t=record_time)
    rec_geom = Geometry(xrec_g, yrec_g, zrec_g; dt=sampling_rate, t=record_time, nsrc=nsrc)
    q = judiVector(src_geom, wavelet)
    F = judiModeling(model, src_geom, rec_geom; options=opt)
    setup_time = time() - setup_start

    tmpfile = tempname()
    compute_start = time()
    open(tmpfile, "w") do f
        redirect_stderr(f) do
            _ = F * q
        end
    end
    compute_wall = time() - compute_start

    log_str = read(tmpfile, String)
    rm(tmpfile, force=true)
    print(stderr, log_str)
    flush(stderr)

    kernel_matches = collect(eachmatch(r"forward.*?(\d+\.\d+)\s*s", log_str))
    judi_kernel_time = sum(parse(Float64, m.captures[1]) for m in kernel_matches; init=0.0)
    compute_overhead = compute_wall - judi_kernel_time
    total_time = setup_time + compute_wall

    open(logfile, "a") do io
        @printf(io, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                1, setup_time, compute_wall,
                judi_kernel_time, compute_overhead, total_time)
    end

    GC.gc(false)

    total_elapsed = time() - total_start_time
    println("--------------------------------------------------")
    @printf("Tempo total de execução: %.2f s\n", total_elapsed)
    println("Execução identificador: $exec_id")
    println("--------------------------------------------------")
end

main()
