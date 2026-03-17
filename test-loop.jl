using SegyIO
using JUDI, PythonPlot, LinearAlgebra

println("Bibliotecas importadas...")

shape = (801, 801)   # (nx, nz)
# ...
spacing = (10f0, 10f0) # (dx, dz) - Espaçamento em metros
origin = (0f0, 0f0)    # (ox, oz) - Origem em metros
# ...

println("Grade definida.")

vp = 1.5f0 .* ones(Float32, shape)
vp[:, 66:end] .= 2.0f0
vp[:, 134:end] .= 2.5f0

model = Model(shape, spacing, origin, 1f0./vp.^2f0)

# Configurações de tempo
record_time = 4000f0
sampling_rate = 4f0;

nsrc = 11
xsrc_all = range(0f0, (shape[1] -1)*spacing[1], length=nsrc)
ysrc_all = 0f0 .* xsrc_all
zsrc_all = 12.5f0 .* ones(Float32, nsrc);

nrec = 101
xrec = range(0f0, (shape[1] -1)*spacing[1], length=nrec)
yrec = 0f0
zrec = (66*spacing[1]) .* ones(Float32, nrec);

println("Geometria base definida.")
f0 = 0.010f0  
wavelet = ricker_wavelet(record_time, sampling_rate, f0)

Ainv = judiModeling(model)



d_obs_list = Vector{judiVector{Float32, Matrix{Float32}}}(undef, nsrc)
q_list = Vector{judiVector{Float32, Matrix{Float32}}}(undef, nsrc)

for i = 1:nsrc #implemente aqui
    println("Processando tiro $i de $nsrc...")

    # 1. Geometria da Fonte (para 1 tiro)
    # Precisamos de vetores de 1 elemento para o construtor
    xsrc_i = [xsrc_all[i]]
    ysrc_i = [ysrc_all[i]]
    zsrc_i = [zsrc_all[i]]
    
    # Converter para 'cell' (formato JUDI)
    xsrc_c, ysrc_c, zsrc_c = convertToCell.([xsrc_i, ysrc_i, zsrc_i])
    
    # Geometria para nsrc=1
    src_geom_i = Geometry(xsrc_c, ysrc_c, zsrc_c; dt=sampling_rate, t=record_time)

    # 2. Geometria do Receptor (para 1 tiro)
    # Mesmas coordenadas, mas explicitamente para nsrc=1
    rec_geom_i = Geometry(xrec, yrec, zrec; dt=sampling_rate, t=record_time, nsrc=1)

    # 3. Vetor da Fonte (para 1 tiro)
    q_i = judiVector(src_geom_i, wavelet)

    # 4. Operadores de Projeção (para 1 tiro)
    Pr_i = judiProjection(rec_geom_i)
    Ps_i = judiProjection(src_geom_i)

    # 5. Simulação (para 1 tiro)
    d_obs_i = Pr_i * Ainv * Ps_i' * q_i

    # 6. Guardar os resultados
    d_obs_list[i] = d_obs_i
    q_list[i] = q_i
end

println("Simulação sequencial concluída.")


d_obs_final = vcat(d_obs_list...)
q_final = vcat(q_list...)

block = JUDI.judiVector_to_SeisBlock(d_obs_final, q_final)
segy_write("dados_simulados_loop.segy", block)
println("Dados salvos em 'dados_simulados_loop.segy'")

# --- PLOTAGEM ---
# O plot funciona da mesma forma, usando os dados finais
data_extent = [xrec[1], xrec[end], 1f-3*record_time, 0]

figure(figsize=(20, 5))
# Plotando 5 tiros (índices 2, 4, 6, 8, 10)
plot_indices = [2, 4, 6, 8, 10]
for (j, i) in enumerate(plot_indices)
    subplot(1, 5, j)
    
    # d_obs_final.data é um vetor de matrizes, usamos o índice 'i'
    imshow(d_obs_final.data[i], vmin=-1, vmax=1, cmap="Greys", extent=data_extent, aspect="auto")
    
    xlabel("Posição do Receptor (m)")
    ylabel("Tempo de Gravação (s)")
    
    # Usamos o vetor de coordenadas original
    title("Fonte x = $(1f-3*xsrc_all[i]) km")
end
tight_layout()
println("Mostrando gráfico...")
PythonPlot.show()
println("Script finalizado.")