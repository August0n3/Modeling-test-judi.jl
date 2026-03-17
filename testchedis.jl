using MPI
using SegyIO
using JUDI, LinearAlgebra
using ScheDISWrapper
using Printf


function main()

    # Necessário usar Init_thread para evitar SegFault no scheduler 'ws'
    MPI.Init_thread(MPI.THREAD_MULTIPLE)
    
    comm = MPI.COMM_WORLD
    my_rank = MPI.Comm_rank(comm)
    comm_sz = MPI.Comm_size(comm)

    scheduler_name = length(ARGS) >= 1 ? ARGS[1] : "STATIC"

    if my_rank == 0
        println("--------------------------------------------------")
        println("Iniciando Simulação FWI com ScheDIS e MPI")
        println("Scheduler: $scheduler_name | Workers: $comm_sz")
        println("--------------------------------------------------")
    end


    if my_rank == 0 println("Definindo modelos e geometria...") end

    x = 804
    shape = (x, x)      
    spacing = (10f0, 10f0)  # Note o 'f0' -> Float32
    origin = (0f0, 0f0)     # Note o 'f0' -> Float32

    # Matriz de velocidade (Float32)
    vp = 1.5f0 .* ones(Float32, shape)
    vp[:, Int(x/3):end] .= 2.0f0
    vp[:, Int(x*(2/3)):end] .= 2.5f0

    model = Model(shape, spacing, origin, 1f0./vp.^2f0)

    # --- AJUSTE DE TEMPO (Cálculo dinâmico igual à referência) ---
    sampling_rate = 4f0
    
    # Cálculo das dimensões reais e velocidade mínima
    total_x = (shape[1] - 1) * spacing[1]
    total_z = (shape[2] - 1) * spacing[2]
    max_dist = sqrt(total_x^2 + total_z^2)
    v_min_ms = minimum(vp) * 1000f0 

    # Fórmula: Distância / Velocidade + Margem de 0.2s
    record_time_s = (max_dist / v_min_ms) + 0.2f0
    
    # Ajuste para número inteiro de amostras
    nt_samples = ceil(Int, (record_time_s * 1000f0) / sampling_rate)
    record_time = Float32(nt_samples * sampling_rate)

    if my_rank == 0
        println("Tempo ajustado: $record_time ms ($nt_samples amostras)")
    end
    # -------------------------------------------------------------

    f0 = 0.010f0  
    wavelet = ricker_wavelet(record_time, sampling_rate, f0)

    # Geometria das Fontes (Total)
    nsrc = 11
    xsrc_all = range(0f0, (shape[1] -1)*spacing[1], length=nsrc)
    ysrc_all = 0f0 .* xsrc_all
    zsrc_all = 12.5f0 .* ones(Float32, nsrc)

    # Geometria dos Receptores
    nrec = 101
    xrec = range(0f0, (shape[1] -1)*spacing[1], length=nrec)
    yrec = 0f0
    zrec = (66*spacing[1]) .* ones(Float32, nrec)

    Ainv = judiModeling(model)

    MPI.Barrier(comm)


    const_name = Symbol("ScheDIS_", uppercase(scheduler_name))
    if !isdefined(ScheDISWrapper, const_name)
        if my_rank == 0 println("Erro: Scheduler $scheduler_name desconhecido.") end
        MPI.Finalize()
        exit(1)
    end
    scheduler_type_int = getfield(ScheDISWrapper, const_name)

    if my_rank == 0 && !isdir("out/schedis")
        mkpath("out/schedis")
    end
    MPI.Barrier(comm)

    nt = nsrc 
    sched_ptr = ScheDIS_Init(Int32(scheduler_type_int), Int32(nt), Int32(comm_sz), Int32(my_rank))

    local_results = Vector{Any}()

    overhead_time_schedis = 0.0
    tasks_done = 0
    start_time = time()


    while true
        t1 = time()
        task_idx = ScheDIS_Get_task(sched_ptr) 
        overhead_time_schedis += time() - t1

        if task_idx < 0
            break
        end

        shot_idx = task_idx + 1
        
        xsrc_i = [xsrc_all[shot_idx]]
        ysrc_i = [ysrc_all[shot_idx]]
        zsrc_i = [zsrc_all[shot_idx]]
        
        xsrc_c, ysrc_c, zsrc_c = convertToCell.([xsrc_i, ysrc_i, zsrc_i])
        src_geom_i = Geometry(xsrc_c, ysrc_c, zsrc_c; dt=sampling_rate, t=record_time)
        rec_geom_i = Geometry(xrec, yrec, zrec; dt=sampling_rate, t=record_time, nsrc=1)

        q_i = judiVector(src_geom_i, wavelet)
        Pr_i = judiProjection(rec_geom_i)
        Ps_i = judiProjection(src_geom_i)

        # Simulação
        d_obs_i = Pr_i * Ainv * Ps_i' * q_i

        push!(local_results, (shot_idx, d_obs_i, q_i))
        tasks_done += 1
    end

    exec_time = time() - start_time

    open("out/schedis/worker_$(my_rank)_fwi.log", "a") do io
        @printf(io, "[Worker %d][%s] Tasks: %d | Time: %.4fs | Overhead: %.4fs\n", 
                my_rank, uppercase(scheduler_name), tasks_done, exec_time, overhead_time_schedis)
    end
    
    MPI.Barrier(comm)

    all_data_nested = MPI.gather(local_results, comm; root=0)

    if my_rank == 0
        println("Workers finalizados. Consolidando dados no Rank 0...")
        
        flat_data = vcat(all_data_nested...)
        sort!(flat_data, by = x -> x[1])
        
        d_obs_list_sorted = [x[2] for x in flat_data]
        q_list_sorted     = [x[3] for x in flat_data]
        
        d_obs_final = vcat(d_obs_list_sorted...)
        q_final = vcat(q_list_sorted...)
        
        println("Salvando SEGY...")
        block = JUDI.judiVector_to_SeisBlock(d_obs_final, q_final)
        segy_write("dados_simulados_schedis.segy", block)
        println("Dados salvos em 'dados_simulados_schedis.segy'")

        println("Carregando biblioteca gráfica (apenas Rank 0)...")
        @eval import PythonPlot
        
    
        function gerar_grafico()
            plt = Main.PythonPlot
            plt.matplotlib.use("Agg") 

            data_extent = [xrec[1], xrec[end], 1f-3*record_time, 0]

            println("Gerando figura...")
            plt.figure(figsize=(20, 5))
            plot_indices = [2, 4, 6, 8, 10]
            
            valid_indices = filter(x -> x <= length(d_obs_final), plot_indices)

            for (j, i) in enumerate(valid_indices)
                plt.subplot(1, 5, j)
                plt.imshow(d_obs_final.data[i], vmin=-1, vmax=1, cmap="Greys", extent=data_extent, aspect="auto")
                plt.xlabel("Posição do Receptor (m)")
                plt.ylabel("Tempo (s)")
                plt.title("Fonte x = $(1f-3*xsrc_all[i]) km")
            end
            plt.tight_layout()
            plt.savefig("resultado_fwi_schedis.png")
            println("Gráfico salvo com sucesso: 'resultado_fwi_schedis.png'")
        end
        
        Base.invokelatest(gerar_grafico)
    end

    MPI.Finalize()
end

main()