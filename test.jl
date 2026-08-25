using SegyIO
using JUDI, PythonPlot, LinearAlgebra

println("Bibliotecas importadas...")

# --- ADICIONAR VARIAVEIS PARA CONTROLE --- 

x = 804
z = 804
shape = (x, z)      
spacing = (10f0, 10f0)  # Note o 'f0' -> Float32
origin = (0f0, 0f0)     # Note o 'f0' -> Float32

println("Grade definida.")

# Matriz de velocidade (Float32)
vp = 1.5f0 .* ones(Float32, shape)
vp[:, Int(z/3):end] .= 2.0f0
vp[:, Int(z*(2/3)):end] .= 2.5f0

model = Model(shape, spacing, origin, 1f0./vp.^2f0)

# --- CÁLCULO AUTOMÁTICO DO TEMPO ---

sampling_rate = 4f0; # ms

# Dimensões (agora garantidamente Float32)
total_x = (shape[1] - 1) * spacing[1]
total_z = (shape[2] - 1) * spacing[2]

# Velocidade mínima (km/s -> m/s)
v_min_ms = minimum(vp) * 1000f0 

# Fórmula do tempo
max_dist = sqrt(total_x^2 + total_z^2)
record_time_s = (max_dist / v_min_ms) + 0.2f0

# Ajuste JUDI
record_time_raw_ms = record_time_s * 1000f0
nt = ceil(Int, record_time_raw_ms / sampling_rate)
record_time = Float32(nt * sampling_rate)

println("--- Configuração de Tempo ---")
println("Distância: $(max_dist) m")
println("Tempo: $(record_time) ms")
println("---------------------------")

# --- CONFIGURAÇÃO DA GEOMETRIA (CORREÇÃO DE TIPOS) ---

nsrc = 11
# Garante que o range e os vetores sejam Float32 explicitamente
xsrc = Float32.(range(0f0, (shape[1] -1)*spacing[1], length=nsrc))
ysrc = zeros(Float32, nsrc) # Zeros explícitos Float32
zsrc = 12.5f0 .* ones(Float32, nsrc)

# Converte para Células (o JUDI exige isso)
xsrc_cell = convertToCell(collect(xsrc))
ysrc_cell = convertToCell(collect(ysrc))
zsrc_cell = convertToCell(collect(zsrc))

nrec = 101
xrec = Float32.(range(0f0, (shape[1] -1)*spacing[1], length=nrec))
yrec = zeros(Float32, nrec)
zrec = (66f0*spacing[1]) .* ones(Float32, nrec) # Note o 66f0

# Converte receptores para células (repetido para cada fonte)
xrec_cell = [collect(xrec) for _ = 1:nsrc]
yrec_cell = [collect(yrec) for _ = 1:nsrc]
zrec_cell = [collect(zrec) for _ = 1:nsrc]

# Criação da Geometria (Agora tudo é Float32)
src_geom = Geometry(xsrc_cell, ysrc_cell, zsrc_cell; dt=sampling_rate, t=record_time)
rec_geom = Geometry(xrec_cell, yrec_cell, zrec_cell; dt=sampling_rate, t=record_time)


figure();
imshow(vp', cmap="jet", extent=[0, (shape[1]-1)*spacing[1], (shape[2]-1)*spacing[2], 0])
scatter(xsrc, zsrc, label=:sources)
scatter(xrec, zrec, label="OBN")
legend()


println("Geometria definida com sucesso (Float32).")

# --- SIMULAÇÃO ---

f0 = 0.010f0 
wavelet = ricker_wavelet(record_time, sampling_rate, f0)
q = judiVector(src_geom, wavelet)

Pr = judiProjection(rec_geom)
Ps = judiProjection(src_geom)
Ainv = judiModeling(model)


println("Iniciando simulação...")
d_obs = Pr * Ainv * Ps' * q
println("Simulação concluída.")

# --- SALVAMENTO ---
block = JUDI.judiVector_to_SeisBlock(d_obs, q)
segy_write("dados_simulados.segy", block)
println("Dados salvos em 'dados_simulados.segy'")

# --- PLOTAGEM (COM CORREÇÃO DE TAMANHO DINÂMICO) ---

data_extent = [xrec[1], xrec[end], 1f-3*record_time, 0]

figure(figsize=(20, 5))
num_plots = min(5, nsrc)
plot_indices = round.(Int, range(1, nsrc, length=num_plots))

for (j, i) in enumerate(plot_indices)
    subplot(1, num_plots, j)
    
    # Pega os dados e detecta o tamanho real retornado pelo JUDI
    shot_data = d_obs.data[i]
    real_nt = Int(length(shot_data) / length(xrec))
    
    # Reshape seguro
    shot_matrix = reshape(shot_data, real_nt, length(xrec))

    imshow(shot_matrix, vmin=-1, vmax=1, cmap="Greys", extent=data_extent, aspect="auto")
    xlabel("Receptores (m)")
    if j == 1; ylabel("Tempo (s)"); end
    title("Fonte $(i)")
end

tight_layout()
println("Mostrando gráfico...")
PythonPlot.show()
println("Script finalizado.")


# ... (Mantenha todo o código anterior até a parte de "PLOTTING") ...

println("Preparando visualização do Modelo e Geometria...")

figure(figsize=(10, 8))

# Plotar o Modelo de Velocidade

plot_extent = [0, total_x, total_z, 0]

imshow(vp', cmap="jet", vmin=minimum(vp), vmax=maximum(vp), extent=plot_extent, aspect="auto")
cb = colorbar()
cb.set_label("Velocidade (km/s)")

# Plotar a Geometria (Sobreposição)
# Receptores 
scatter(xrec, zrec, s=10, c="black", marker="v", label="Receptores", alpha=0.6)

# Fontes (estrelas vermelhas maiores)
scatter(xsrc, zsrc, s=100, c="red", marker="*", label="Fontes", edgecolors="black")

# Configurações do Gráfico
title("Modelo de Velocidade e Geometria de Aquisição")
xlabel("Distância X (m)")
ylabel("Profundidade Z (m)")
legend(loc="upper right")
grid(color="white", linestyle="--", alpha=0.3)

tight_layout()
println("Mostrando gráfico do modelo...")
PythonPlot.show()