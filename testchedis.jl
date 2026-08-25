ENV["DEVITO_OPT"] = "advanced"
ENV["DEVITO_AUTOTUNING"] = "off"       
ENV["DEVITO_LANGUAGE"] = "openmp"
ENV["OMP_NUM_THREADS"] = "32"
ENV["PYTHONWARNINGS"] = "ignore"    
ENV["DEVITO_PLATFORM"] = "intel64" 

using MPI
using SegyIO
using JUDI, LinearAlgebra
using ScheDISWrapper
using Printf

function setup_3D_grid(xrec, yrec, zrec)
    nx = length(xrec)
    ny = length(yrec)
    xg = repeat(collect(xrec), inner=ny)
    yg = repeat(collect(yrec), outer=nx)
    zg = fill(zrec, length(xg))
    return (xg, yg, zg)
end

function main()

    MPI.Init()

    comm     = MPI.COMM_WORLD
    my_rank  = MPI.Comm_rank(comm)
    comm_sz  = MPI.Comm_size(comm)

    scheduler_name = length(ARGS) >= 1 ? ARGS[1] : "STATIC"

    if my_rank == 0
        println("--------------------------------------------------")
        println("Iniciando Simulação de Modeling com ScheDIS e MPI")
        println("Scheduler: $scheduler_name | Workers: $comm_sz")
        println("--------------------------------------------------")
    end

    if my_rank == 0
        println("Definindo modelos e geometria...")
    end

    shape   = (201, 201, 201) # mudar para 201³
    spacing = (10f0, 10f0, 10f0)
    origin  = (0f0, 0f0, 0f0)

    vp = ones(Float32, shape) .* 1.4f0
    vp[:, :, 40:end] .= 5f0

    model = Model(shape, spacing, origin, (1f0 ./ vp) .^ 2f0)

    # Diagonal 3D do modelo (distância máxima fonte -> receptor)
    model_size_x = (shape[1] - 1) * spacing[1]   
    model_size_y = (shape[2] - 1) * spacing[2]
    model_size_z = (shape[3] - 1) * spacing[3]
    
    max_dist_m = sqrt(model_size_x^2 + model_size_y^2 + model_size_z^2)  # metros
    v_min_ms   = minimum(vp) * 1000f0   # km/s -> m/s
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
   

    # --- Fontes ---
    nsrc     = 64 * 4
    xsrc_all = convertToCell(range(0f0, (shape[1] - 1) * spacing[1], length=nsrc))
    ysrc_all = convertToCell(range(0f0, (shape[2] - 1) * spacing[2], length=nsrc))
    zsrc_all = convertToCell(fill(spacing[3], nsrc))  # superfície

    # --- Receptores ---
    nxrec = shape[1] - 4   # margem de 2 células em cada lado
    nyrec = shape[2] - 4
    xrec  = range(2f0*spacing[1], stop=(shape[1] - 1) * spacing[1] - 2f0*spacing[1], length=nxrec)
    yrec  = range(2f0*spacing[2], stop=(shape[2] - 1) * spacing[2] - 2f0*spacing[2], length=nyrec)
    zrec  = spacing[3]     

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

    if my_rank == 0 && !isdir("out/schedis")
        mkpath("out/schedis")
    end

    MPI.Barrier(comm)

    nt       = nsrc
    sched_ptr = ScheDIS_Init(Int32(scheduler_type_int), Int32(nt),
                              Int32(comm_sz), Int32(my_rank))

    logfile = "out/schedis/worker_$(my_rank)_tasks.log"
    io      = open(logfile, "a")

    nome_do_no = gethostname()
    @printf(io, "=========================================\n")
    @printf(io, "Scheduler: %s\n",   uppercase(scheduler_name))
    @printf(io, "Worker (rank): %d\n", my_rank)
    @printf(io, "Hostname: %s\n",    nome_do_no)
    @printf(io, "Total workers: %d\n", comm_sz)
    @printf(io, "=========================================\n")
    @printf(io, "task_id,setup_time,compute_wall,judi_kernel_time,compute_overhead,total_time\n")

    local_results        = Vector{Any}()
    overhead_time_schedis = 0.0
    tasks_done           = 0
    start_time           = time()

    while true

        # 1. Solicita tarefa ao scheduler
        t1       = time()
        task_idx = ScheDIS_Get_task(sched_ptr)
        overhead_time_schedis += time() - t1

        if task_idx < 0
            println("[Worker $my_rank] Recebeu sinal de término (task_idx=$task_idx).")
            break
        end

        shot_idx = task_idx + 1

        # 2. Setup da geometria do shot
        setup_start = time()

        src_geom_i = Geometry(
            [xsrc_all[shot_idx]], [ysrc_all[shot_idx]], [zsrc_all[shot_idx]];
            dt=sampling_rate, t=record_time
        )
        rec_geom_i = Geometry(
            xrec_g, yrec_g, zrec_g;  
            dt=sampling_rate, t=record_time, nsrc=1
        )   
        q_i = judiVector(src_geom_i, wavelet)

        # Operador com geometria embutida — evita recomposição por shot
        F_i = judiModeling(model, src_geom_i, rec_geom_i)

        setup_time = time() - setup_start

        # 3. Compute — captura stderr do JUDI para medir tempo interno
        d_obs_i = nothing
        tmpfile  = tempname()

        compute_start = time()

        open(tmpfile, "w") do f
            redirect_stderr(f) do
                d_obs_i = F_i * q_i
            end
        end

        compute_wall = time() - compute_start

        # 4. Extrai tempo interno do JUDI do log capturado
        log_str = read(tmpfile, String)
        rm(tmpfile, force=true)
        print(stderr, log_str)   # reimprime no terminal

        m = match(r"forward.*?(\d+\.\d+)\s*s", log_str)
        judi_kernel_time = m !== nothing ? parse(Float64, m.captures[1]) : 0.0

        compute_overhead = compute_wall - judi_kernel_time
        total_time       = setup_time + compute_wall

        if my_rank == 0
            push!(local_results, (shot_idx, d_obs_i, q_i))
        else
            req = MPI.isend((shot_idx, d_obs_i, q_i), 0, 0, comm)
            MPI.wait(req)
        end
        tasks_done += 1

        println("[Worker $my_rank][nó $nome_do_no] Task $shot_idx | " *
                "total=$(round(total_time,      digits=4)) s | " *
                "wall=$(round(compute_wall,     digits=4)) s | " *
                "judi=$(round(judi_kernel_time, digits=4)) s | " *
                "overhead=$(round(compute_overhead, digits=4)) s")

        @printf(io, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                shot_idx,
                setup_time,
                compute_wall,
                judi_kernel_time,
                compute_overhead,
                total_time)
    end

    close(io)

    # ------------------------------------------------------------------ #
    # Consolidação no rank 0
    # ------------------------------------------------------------------ #
    MPI.Barrier(comm)

    task_counts = MPI.gather(tasks_done, comm; root=0)

    if my_rank == 0
        elapsed = time() - start_time
        println("Workers finalizados em $(round(elapsed, digits=2)) s. Consolidando dados no Rank 0...")

        all_data = local_results
        for src_rank in 1:comm_sz-1
            for _ in 1:task_counts[src_rank+1]
                task_res = MPI.recv(comm; source=src_rank, tag=0)
                push!(all_data, task_res)
            end
        end

        flat_data = sort!(all_data, by = x -> x[1])

        d_obs_list_sorted = [x[2] for x in flat_data]
        q_list_sorted     = [x[3] for x in flat_data]

        d_obs_final = vcat(d_obs_list_sorted...)
        q_final     = vcat(q_list_sorted...)

        println("Salvando SEGY...")
        block = JUDI.judiVector_to_SeisBlock(d_obs_final, q_final)
        segy_write("dados_simulados_schedis.segy", block)
        println("Dados salvos em 'dados_simulados_schedis.segy'")
    end

    MPI.Finalize()
end

main()