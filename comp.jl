using SegyIO, LinearAlgebra, Statistics, Printf

println("Lendo arquivos SEGY...")
dados_serial = segy_read("dados_simulados.segy").data
dados_dist   = segy_read("dados_simulados_schedis.segy").data

# ----------------------------------------------------------------------
# Verificações básicas
# ----------------------------------------------------------------------
if size(dados_serial) != size(dados_dist)
    error("ERRO CRÍTICO: Dimensões incompatíveis.")
end

@assert eltype(dados_serial) == eltype(dados_dist)

N = length(dados_serial)

# ----------------------------------------------------------------------
# Diferença ponto a ponto
# ----------------------------------------------------------------------
diff = dados_serial .- dados_dist

# ----------------------------------------------------------------------
# Métricas numéricas
# ----------------------------------------------------------------------
l2_error = norm(diff)                     # Norma L2 (erro global)
mse      = mean(abs2, diff)               # MSE ponto a ponto
rmse     = sqrt(mse)                      # RMSE
max_err  = maximum(abs.(diff))            # Erro máximo pontual

# Normalizações (erro relativo)
energia_l2 = norm(dados_serial)
erro_rel_l2 = (l2_error / energia_l2) * 100.0

println("\n" * "="^70)
println("RELATÓRIO DE PRECISÃO NUMÉRICA ($(eltype(dados_serial)))")
println("Comparação: Execução Serial × Execução Paralela")
println("="^70)

@printf("Número total de amostras:        %d\n", N)
println("-"^70)

@printf("Norma L2 do erro (global):       %.10e\n", l2_error)
@printf("Erro relativo L2:                %.10e %%\n", erro_rel_l2)
println("-"^70)

@printf("MSE (ponto a ponto):             %.10e\n", mse)
@printf("RMSE:                            %.10e\n", rmse)
@printf("Erro máximo pontual:             %.10e\n", max_err)
println("-"^70)

if erro_rel_l2 < 1e-4
    println("RESULTADO: SUCESSO ABSOLUTO.")
    println("As diferenças são compatíveis com ruído de ponto flutuante.")
    println("Efeitos esperados de não associatividade em somas paralelas.")

else
    println("RESULTADO: ERRO GRAVE.")
    println("As execuções produzem resultados matematicamente distintos.")
end

println("="^70)
