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

using Distributed, ClusterManagers
using Printf
using Dates

using SegyIO
using JUDI
using LinearAlgebra

mkpath("out-distributed")

# 1. Configuração de Processos (Workers multinode via SLURM)
if nworkers() == 1
    ntasks = parse(Int, get(ENV, "SLURM_NTASKS", "4"))
    cpus_per_task = get(ENV, "SLURM_CPUS_PER_TASK", "32")
    addprocs(
        SlurmManager(ntasks);
        topology=:master_worker,
        job_file_loc="out-distributed",
        exeflags=["--project=.", "-t", cpus_per_task],
        env=[
            "DEVITO_OPT" => "advanced",
            "DEVITO_AUTOTUNING" => "off",
            "DEVITO_LANGUAGE" => "openmp",
            "PYTHONWARNINGS" => "ignore",
            "DEVITO_PLATFORM" => "intel64",
            "OMP_NUM_THREADS" => cpus_per_task,
            "JULIA_NUM_THREADS" => cpus_per_task,
            "JULIA_CONDAPKG_BACKEND" => "Null",
            "JULIA_PYTHONCALL_EXE" => "$CONDA_ENV_DIR/bin/python",
            "JULIA_PYTHONCALL_LIB" => "$CONDA_ENV_DIR/lib/libpython3.12.so",
            "PATH" => "$CONDA_ENV_DIR/bin:" * get(ENV, "PATH", "")
        ]
    )
end

@everywhere begin
    ENV["DEVITO_OPT"] = "advanced"
    ENV["DEVITO_AUTOTUNING"] = "off"
    ENV["DEVITO_LANGUAGE"] = "openmp"
    ENV["PYTHONWARNINGS"] = "ignore"
    ENV["DEVITO_PLATFORM"] = "intel64"
    ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
    ENV["JULIA_PYTHONCALL_EXE"] = "/home/jacneto/tcc/Modeling-test-judi.jl/.CondaPkg/.pixi/envs/default/bin/python"
    ENV["JULIA_PYTHONCALL_LIB"] = "/home/jacneto/tcc/Modeling-test-judi.jl/.CondaPkg/.pixi/envs/default/lib/libpython3.12.so"
end

println("\n=== Workers ativos ===")
for w in workers()
    host = remotecall_fetch(gethostname, w)
    omp_t = remotecall_fetch(() -> get(ENV, "OMP_NUM_THREADS", "?"), w)
    println("  Worker $w → nó: $host (OMP_NUM_THREADS=$omp_t)")
end
println("=====================\n")

@everywhere using Printf
@everywhere using SegyIO
@everywhere using JUDI
@everywhere using LinearAlgebra

@everywhere begin
    const WORKER_CFG = Ref{Any}(nothing)

    function init_worker_cfg(cfg)
        # Cada worker executa seu shot localmente (sem redistribuir para outros workers)
        JUDI.set_serial()
        WORKER_CFG[] = cfg
        logfile = joinpath(cfg.log_dir, "worker_$(cfg.rank)_tasks.log")
        mkpath(dirname(logfile))
        open(logfile, "w") do io
            @printf(io, "=========================================\n")
            @printf(io, "Scheduler: DISTRIBUTED\n")
            @printf(io, "Worker (rank): %d\n", cfg.rank)
            @printf(io, "Hostname: %s\n", gethostname())
            @printf(io, "Total workers: %d\n", cfg.nw)
            @printf(io, "=========================================\n")
            @printf(io, "task_id,setup_time,compute_wall,judi_kernel_time,compute_overhead,total_time\n")
        end
        return nothing
    end

    function run_single_shot(shot_idx::Int)
        cfg = WORKER_CFG[]
        setup_start = time()

        src_geom_i = Geometry(
            [cfg.xsrc_all[shot_idx]], [cfg.ysrc_all[shot_idx]], [cfg.zsrc_all[shot_idx]];
            dt=cfg.sampling_rate, t=cfg.record_time
        )
        rec_geom_i = Geometry(
            cfg.xrec_g, cfg.yrec_g, cfg.zrec_g;
            dt=cfg.sampling_rate, t=cfg.record_time, nsrc=1
        )
        q_i = judiVector(src_geom_i, cfg.wavelet)
        F_i = judiModeling(cfg.model, src_geom_i, rec_geom_i; options=cfg.opt)

        setup_time = time() - setup_start

        tmpfile = tempname()
        compute_start = time()
        open(tmpfile, "w") do f
            redirect_stderr(f) do
                _ = F_i * q_i
            end
        end
        compute_wall = time() - compute_start

        log_str = read(tmpfile, String)
        rm(tmpfile, force=true)
        print(stderr, log_str)
        flush(stderr)

        m = match(r"forward.*?(\d+\.\d+)\s*s", log_str)
        judi_kernel_time = m !== nothing ? parse(Float64, m.captures[1]) : 0.0
        compute_overhead = compute_wall - judi_kernel_time
        total_time = setup_time + compute_wall

        logfile = joinpath(cfg.log_dir, "worker_$(cfg.rank)_tasks.log")
        open(logfile, "a") do io
            @printf(io, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    shot_idx, setup_time, compute_wall,
                    judi_kernel_time, compute_overhead, total_time)
        end

        GC.gc(false)
        return nothing
    end
end

function main()
    total_start_time = time()
    w_list = workers()
    nw = length(w_list)

    println("--------------------------------------------------")
    println("Iniciando Simulação de Modeling com Distributed (@distributed)")
    println("Scheduler: DISTRIBUTED | Workers: $nw")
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

    # --- Fontes (64 fontes por worker, igual ao test_schedis.jl) ---
    nsrc     = 64 * nw
    xsrc_all = convertToCell(range(0f0, (shape[1]-1)*spacing[1], length=nsrc))
    ysrc_all = convertToCell(range(0f0, (shape[2]-1)*spacing[2], length=nsrc))
    zsrc_all = convertToCell(range(20f0, stop=20f0, length=nsrc))

    # --- Receptores 3D ---
    nxrec = shape[1]
    nyrec = shape[2]
    xrec  = range(2f0*spacing[1], (shape[1]-3)*spacing[1], length=nxrec)
    yrec  = range(2f0*spacing[2], (shape[2]-3)*spacing[2], length=nyrec)
    zrec  = spacing[3]

    xrec_g, yrec_g, zrec_g = setup_3D_grid(xrec, yrec, zrec)

    exec_id = "$(Dates.format(now(), "yyyymmdd_HHMMSS"))_DISTRIBUTED_$(rand(UInt32))"
    log_dir = "out-distributed/schedis_$(exec_id)/DISTRIBUTED"
    mkpath(log_dir)

    # Inicializa os cabeçalhos dos logs e dados imutáveis em cada worker
    @sync for (idx, w) in enumerate(w_list)
        rank = idx - 1
        cfg = (
            rank = rank,
            nw = nw,
            log_dir = log_dir,
            model = model,
            opt = opt,
            wavelet = wavelet,
            xsrc_all = xsrc_all,
            ysrc_all = ysrc_all,
            zsrc_all = zsrc_all,
            xrec_g = xrec_g,
            yrec_g = yrec_g,
            zrec_g = zrec_g,
            sampling_rate = sampling_rate,
            record_time = record_time
        )
        @async remotecall_fetch(init_worker_cfg, w, cfg)
    end

    println("Iniciando simulação paralela ($nsrc fontes em $nw workers via @distributed)...")
    flush(stdout)

    @sync @distributed for shot_idx in 1:nsrc
        run_single_shot(shot_idx)
    end

    total_elapsed = time() - total_start_time
    println("--------------------------------------------------")
    @printf("Tempo total de execução: %.2f s\n", total_elapsed)
    println("Execução identificador: $exec_id")
    println("--------------------------------------------------")
end

main()
rmprocs(workers())
