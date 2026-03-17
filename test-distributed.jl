using Distributed

# 1. Configuração de Processos (Workers)
if nworkers() == 1
    addprocs(4, exeflags="--project") 
end

@everywhere using SegyIO
@everywhere using JUDI
@everywhere using LinearAlgebra
using PythonPlot 

println("Ambiente configurado com $(nworkers()) workers.")

# --- DEFINIÇÃO DO MODELO (COM TIPAGEM ESTRITA) ---

# Mantive o tamanho grande (801x801) original do teste distribuído
x = 804
shape = (x, x)      
spacing = (10f0, 10f0)  # Note o 'f0' -> Float32
origin = (0f0, 0f0)     # Note o 'f0' -> Float32

println("Grade definida.")

# Matriz de velocidade (Float32)
vp = 1.5f0 .* ones(Float32, shape)
vp[:, Int(x/3):end] .= 2.0f0
vp[:, Int(x*(2/3)):end] .= 2.5f0

model = Model(shape, spacing, origin, 1f0./vp.^2f0)

# --- CÁLCULO AUTOMÁTICO DO TEMPO ---

sampling_rate = 4f0 # ms

# 1. Dimensões físicas (metros)
total_x = (shape[1] - 1) * spacing[1]
total_z = (shape[2] - 1) * spacing[2]
o_x = origin[1]
o_z = origin[2]

# 2. Velocidade mínima (km/s -> m/s)
v_min_ms = minimum(vp) * 1000f0 

# 3. Aplicação da Fórmula
max_distance = sqrt((total_x - o_x)^2 + (total_z - o_z)^2)
record_time_s = (max_distance / v_min_ms) + 0.2f0

# 4. Ajuste JUDI (Múltiplo exato do sampling_rate)
record_time_raw_ms = record_time_s * 1000f0
nt = ceil(Int, record_time_raw_ms / sampling_rate)
record_time = Float32(nt * sampling_rate)

println("--- Diagnóstico de Tempo ---")
println("Distância Máxima: $(max_distance) m")
println("Tempo calculado: $(record_time) ms ($(record_time_s) s)")
println("---------------------------")

# --- CONFIGURAÇÃO DA GEOMETRIA (CORREÇÃO DE TIPOS) ---
println("Configurando geometria distribuída...")

nsrc = 11
# Garante que o range e os vetores sejam Float32 explicitamente para evitar MethodError
xsrc_val = Float32.(range(0f0, (shape[1] -1)*spacing[1], length=nsrc))
ysrc_val = zeros(Float32, nsrc)
zsrc_val = 12.5f0 .* ones(Float32, nsrc)

# Converte para Células (JUDI requirement)
xsrc_cell = convertToCell(collect(xsrc_val))
ysrc_cell = convertToCell(collect(ysrc_val))
zsrc_cell = convertToCell(collect(zsrc_val))

# Receptores
nrec = 101
xrec_val = Float32.(range(0f0, (shape[1] -1)*spacing[1], length=nrec))
yrec_val = zeros(Float32, nrec)
zrec_val = (66f0*spacing[1]) .* ones(Float32, nrec)

# Replicando receptores para cada fonte
xrec_cell = [collect(xrec_val) for _ = 1:nsrc]
yrec_cell = [collect(yrec_val) for _ = 1:nsrc]
zrec_cell = [collect(zrec_val) for _ = 1:nsrc]

# Objetos Geometry (Float32 garantido)
src_geom = Geometry(xsrc_cell, ysrc_cell, zsrc_cell; dt=sampling_rate, t=record_time)
rec_geom = Geometry(xrec_cell, yrec_cell, zrec_cell; dt=sampling_rate, t=record_time)

# --- SIMULAÇÃO ---

f0 = 0.010f0  
wavelet = ricker_wavelet(record_time, sampling_rate, f0)

q = judiVector(src_geom, wavelet)

Ainv = judiModeling(model)
Pr = judiProjection(rec_geom)
Ps = judiProjection(src_geom)

println("Iniciando simulação paralela...")

# O JUDI distribuirá o cálculo automaticamente
d_obs = Pr * Ainv * Ps' * q

println("Simulação concluída.")

# --- SALVAR E PLOTAR ---

# Salvar SEGY
block = JUDI.judiVector_to_SeisBlock(d_obs, q)
segy_write("dados_simulados_distribuido.segy", block)
println("Dados salvos em 'dados_simulados_distribuido.segy'")

# Plotagem Robusta (Correção DimensionMismatch)
data_extent = [xrec_val[1], xrec_val[end], 1f-3*record_time, 0]

figure(figsize=(20, 5))
num_plots = min(5, nsrc)
plot_indices = round.(Int, range(1, nsrc, length=num_plots))

for (j, i) in enumerate(plot_indices)
    subplot(1, num_plots, j)
    
    # Pega os dados do tiro i
    shot_data = d_obs.data[i]
    
    # Calcula o tempo real baseado no tamanho do vetor retornado (evita erro de arredondamento)
    real_nt = Int(length(shot_data) / length(xrec_val))
    
    # Reshape seguro
    shot_matrix = reshape(shot_data, real_nt, length(xrec_val))
    
    imshow(shot_matrix, vmin=-1, vmax=1, cmap="Greys", extent=data_extent, aspect="auto")
    xlabel("Receptores (m)")
    if j == 1
        ylabel("Tempo (s)")
    end
    title("Fonte $(i)")
end

tight_layout()
println("Mostrando gráfico...")
PythonPlot.show()
println("Script finalizado.")