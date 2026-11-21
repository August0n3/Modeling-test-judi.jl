

ENV["DEVITO_OPT"] = "advanced"
ENV["DEVITO_AUTOTUNING"] = "off"
ENV["DEVITO_LANGUAGE"] = "openmp"
ENV["PYTHONWARNINGS"] = "ignore"
ENV["DEVITO_PLATFORM"] = "intel64"
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"] = "$CONDA_ENV_DIR/bin/python"
ENV["JULIA_PYTHONCALL_LIB"] = "$CONDA_ENV_DIR/lib/libpython3.12.so"
ENV["PATH"] = "$CONDA_ENV_DIR/bin:" * get(ENV, "PATH", "")

using MPI
using SegyIO
using JUDI, LinearAlgebra
using ScheDISWrapper
using Printf
using Dates

const WORKER_CFG = Ref{Any}(nothing)

function init_worker_cfg(cfg)
    JUDI.set_serial()
    WORKER_CFG[] = cfg
    logfile = joinpath(cfg.log_dir, "worker_$(cfg.rank)_tasks.log")
    mkpath(dirname(logfile))
    open(logfile, "w") do io
        @printf(io, "=========================================\n")
        @printf(io, "Scheduler: %s\n", uppercase(cfg.scheduler_name))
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
    return shot_idx
end

function pump_iprobe_barrier(comm)
    req = MPI.Ibarrier(comm)
    while !MPI.Test(req)
        MPI.Iprobe(MPI.ANY_SOURCE, MPI.ANY_TAG, comm)
        sleep(0.001)
    end
end

function main()

    scheduler_name = length(ARGS) >= 1 ? ARGS[1] : "STATIC"

    if uppercase(scheduler_name) == "LW"
        MPI.Init(threadlevel=:multiple)
    else
        MPI.Init()
    end

    total_start_time = time()

    comm = MPI.COMM_WORLD
    my_rank = MPI.Comm_rank(comm)
    comm_sz = MPI.Comm_size(comm)


    if my_rank == 0
        println("--------------------------------------------------")
        println("Iniciando Simulação de Modeling com ScheDIS e MPI (Teste Rápido 3D)")
        println("Scheduler: $scheduler_name | Workers: $comm_sz")
        println("--------------------------------------------------")
        println("Definindo modelos e geometria...")
    end

    shape   = (120, 100, 80)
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

    if my_rank == 0
        println("Tempo ajustado: $record_time ms ($nt_samples amostras)")
    end

    f0      = 0.01f0
    wavelet = ricker_wavelet(record_time, sampling_rate, f0)

    # --- Fontes (4 fontes por worker para teste rápido) ---
    shots_per_worker = 4
    nsrc     = shots_per_worker * Int(comm_sz)
    xsrc_all = convertToCell(range(400f0, stop=800f0, length=nsrc))
    ysrc_all = convertToCell(range(200f0, stop=1000f0, length=nsrc))
    zsrc_all = convertToCell(range(20f0, stop=20f0, length=nsrc))

    # --- Receptores 3D ---
    nxrec = 120
    nyrec = 100
    xrec  = range(50f0, stop=1150f0, length=nxrec)
    yrec  = range(100f0, stop=900f0, length=nyrec)
    zrec  = 50f0

    xrec_g, yrec_g, zrec_g = setup_3D_grid(xrec, yrec, zrec)

    const_name = Symbol("ScheDIS_", uppercase(scheduler_name))
    if !isdefined(ScheDISWrapper, const_name)
        if my_rank == 0
            println("Erro: Scheduler $scheduler_name desconhecido.")
        end
        MPI.Finalize()
        exit(1)
    end
    scheduler_type_int = getfield(ScheDISWrapper, const_name)
    println("[Worker $my_rank] Scheduler numérico: $scheduler_type_int")

    MPI.Barrier(comm)

    ntasks = nsrc
    sched_ptr = ScheDIS_Init(Int32(scheduler_type_int), Int32(ntasks),
                             Int32(comm_sz), Int32(my_rank))

    nome_do_no = gethostname()

    exec = ""
    if my_rank == 0
        exec = "$(Dates.format(now(), "yyyymmdd_HHMMSS"))_$(scheduler_name)_$(rand(UInt32))"
    end
    exec = MPI.bcast(exec, 0, comm)

    log_dir = "out/test_3d_judi_$(exec)/$(scheduler_name)"
    cfg = (
        rank = Int(my_rank),
        nw = Int(comm_sz),
        scheduler_name = scheduler_name,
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
    init_worker_cfg(cfg)

    overhead_time_schedis = 0.0
    tasks_done = 0
    last_get_dt = 0.0
    start_time = time()

    @printf(stderr, "[%d | %s] iniciando loop (thread_level=%s)\n",
            my_rank, nome_do_no, string(MPI.Query_thread()))
    flush(stderr)

    while true
        t_loop = time() - start_time
        @printf(stderr, "[%d | t=%.2fs] chamando get_task (tasks_done=%d)\n",
                my_rank, t_loop, tasks_done)
        flush(stderr)

        t0 = time()
        while time() - t0 < 0.08
            MPI.Iprobe(MPI.ANY_SOURCE, MPI.ANY_TAG, comm)
        end
        t1 = time()
        task_idx = ScheDIS_Get_task(sched_ptr)
        t2 = time()

        dt_iprobe = t1 - t0
        dt_get = t2 - t1
        last_get_dt = dt_get
        overhead_time_schedis += (t2 - t0)

        @printf(stderr, "[%d | t=%.2fs] get_task -> %d (dt_get=%.4fs, dt_iprobe=%.4fs, tasks_done=%d)\n",
                my_rank, t2 - start_time, task_idx, dt_get, dt_iprobe, tasks_done)
        flush(stderr)

        if task_idx < 0
            break
        end

        shot_idx = Int(task_idx) + 1
        run_single_shot(shot_idx)
        tasks_done += 1

      #  t_ref = time()
      #  while time() - t_ref < 0.08
      #      MPI.Iprobe(MPI.ANY_SOURCE, MPI.ANY_TAG, comm)
      #  end
      if tasks_done == shots_per_worker
        ScheDIS_Refresh(sched_ptr)
      end
    end

    @printf(stderr, "[%d | t=%.2fs] saiu do loop, tasks_done=%d, overhead_sched=%.4fs, last_get_task=%.4fs\n",
            my_rank, time() - start_time, tasks_done, overhead_time_schedis, last_get_dt)
    flush(stderr)

    @printf(stderr, "[%d | t=%.2fs] entrando em MPI.Barrier\n", my_rank, time() - start_time)
    flush(stderr)
    pump_iprobe_barrier(comm)
    @printf(stderr, "[%d | t=%.2fs] passou da MPI.Barrier\n", my_rank, time() - start_time)
    flush(stderr)

    # --- Tempo total de execução ---
    local_elapsed = time() - total_start_time
    max_elapsed = MPI.Reduce(local_elapsed, MPI.MAX, 0, comm)

    if my_rank == 0
        println("--------------------------------------------------")
        @printf("Tempo total de execução: %.2f s\n", max_elapsed)
        @printf("Execução identificador: %s\n", exec)
        println("--------------------------------------------------")
    end

    pump_iprobe_barrier(comm)
    ScheDIS_Finalize(sched_ptr)
    MPI.Finalize()
end

main()
