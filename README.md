# Modeling-test-judi.jl

Scripts de teste e benchmark para modelagem sísmica acústica 3D utilizando **JUDI.jl** (com Devito/OpenMP), comparando execuções seriais, distribuídas com `Distributed.jl` e escalonadas via **MPI + ScheDIS** em cluster HPC (SLURM).

## Scripts

### Simulação Serial (Baseline)

- **`test.jl`**: Executa a modelagem 3D (`201 × 201 × 201`) de forma serial em **lote (batch)**, processando todas as fontes (`nsrc`, padrão `64` via argumento) em uma única chamada `F * q` com `JUDI.set_serial()`. Registra tempos de setup, kernel e overhead em `out/serial_batch_*/`.
- **`test-loop.jl`**: Mesma configuração física e número de fontes de `test.jl`, mas executa a modelagem serial **tiro a tiro** em um laço (`for`), medindo o tempo e o overhead de cada disparo individualmente em `out/serial_loop_*/`.

### Simulação Paralela com `Distributed.jl`

- **`test-distributed-pmap.jl`**: Executa a modelagem 3D (`201 × 201 × 201`, `64` fontes por worker) em múltiplos nós via `Distributed` + `ClusterManagers.SlurmManager`, distribuindo os disparos dinamicamente com `pmap`. Cada worker executa seus tiros localmente com OpenMP e salva logs em `out-distributed/`.
- **`test-distributed-nopmap.jl`**: Variante de `test-distributed-pmap.jl` com a mesma configuração de modelo, geometria e workers via SLURM, mas utilizando `@sync @distributed for` em vez de `pmap` para comparar a distribuição de tarefas sem `pmap`.

### Simulação Paralela com MPI e ScheDIS

- **`test_schedis.jl`**: Benchmark distribuído completo (`201 × 201 × 201`, `64` fontes por worker) usando `MPI.jl` e `ScheDISWrapper`. Recebe o nome do escalonador por argumento (padrão `STATIC`; ex.: `LW`), inicializa MPI com suporte a múltiplas threads quando necessário, faz *polling* com `MPI.Iprobe` para progresso RMA e gera logs por worker em `out/schedis_*/`.
- **`test_3d_judi.jl`**: Versão reduzida de `test_schedis.jl` para **testes rápidos** da integração 3D entre `JUDI`, `MPI` e `ScheDISWrapper`, usando malha menor (`120 × 100 × 80`) e `4` fontes por worker, com logs salvos em `out/test_3d_judi_*/`.

### Validação Numérica

- **`comp.jl`**: Compara os sismogramas salvos em `dados_simulados.segy` (serial) e `dados_simulados_schedis.segy` (paralelo) usando `SegyIO`, verificando dimensões/tipos e exibindo um relatório de precisão numérica (norma L2 do erro, erro relativo L2 em %, MSE, RMSE e erro máximo pontual).

### Scripts de Submissão SLURM

- **`run.sh`**: Script SLURM (configurado para N nós, 1 task por nó, 32 CPUs por task na partição `intel-128`) para executar `test_schedis.jl` via `mpirun`. Carrega módulos do cluster, configura o ambiente Python/Devito (`.CondaPkg`) e UCX/InfiniBand, compila e pré-carrega um wrapper PMPI (`.pmpi_progress.so`) para progresso RMA em `MPI_Win_unlock`, e ajusta `OMP_NUM_THREADS` no Rank 0 ao usar o escalonador `STATIC`, `LW`, `WS` e `CTWS`.
- **`2run.sh`**: Script SLURM (configurado para N nós, 1 task por nó, 32 CPUs por task na partição `intel-128`) para lançar `test-distributed-nopmap.jl` e `test-distributed-pmap.jl`, carregando os módulos do cluster e configurando threads OpenMP/Julia e o ambiente Python pré-instalado em `.CondaPkg`.
