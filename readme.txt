K-MEANS EM C, OPENMP E CUDA

Estado atual
Este commit cria apenas a estrutura do trabalho. Os arquivos C contem pontos
de entrada que informam que a implementacao esta pendente e retornam falha.
Ainda nao ha algoritmo funcional, base real ou resultados de desempenho.

Estrutura
Sequencial/kmeans_sequencial.c - futura implementacao sequencial em C.
OpenMP/kmeans_paralelo.c       - futura implementacao paralela com OpenMP.
CUDA/                        - reservada para a implementacao em CUDA.
Database/                    - reservada para os arquivos da base real.
Os arquivos .gitkeep permitem versionar as pastas inicialmente vazias.

Aplicacao
K-means divide pontos em K grupos. A cada iteracao, atribui cada ponto ao
centroide mais proximo e recalcula os centroides pela media dos pontos do
grupo. Repete ate o criterio de convergencia ou o limite de iteracoes.
As tres versoes deverao usar a mesma base, inicializacao e criterio de parada.
O tratamento de grupos vazios e o formato de entrada ainda serao definidos.

Compilacao da estrutura atual
Requer GCC com suporte a OpenMP (Linux, WSL ou ambiente equivalente).
Na raiz do repositorio, criar a pasta de saida:
    mkdir build
Compilar:
    gcc -O3 -std=c11 -Wall -Wextra -Wpedantic Sequencial/kmeans_sequencial.c -o build/kmeans_sequencial -lm
    gcc -O3 -std=c11 -Wall -Wextra -Wpedantic -fopenmp OpenMP/kmeans_paralelo.c -o build/kmeans_paralelo -lm

Execucao da estrutura atual (ainda retorna falha por falta de implementacao)
    ./build/kmeans_sequencial
    ./build/kmeans_paralelo
No Windows, os executaveis podem receber o sufixo .exe.
Argumentos para base, K, semente e limite de iteracoes serao adicionados junto
com o algoritmo. CUDA exigira o toolkit e uma GPU compativel; comandos de
compilacao e execucao serao documentados quando essa versao for implementada.

Base de dados - PENDENTE
Adicionar uma base real em Database/ e documentar origem, URL, licenca,
formato, numero de pontos, dimensoes e eventuais etapas de pre-processamento.
Selecionar base e parametros que demandem no minimo 10 segundos na versao
sequencial no computador de teste. Nao incluir esperas artificiais.

Medicoes - PENDENTES
Documentar CPU, nucleos fisicos/logicos, RAM, GPU, sistema operacional,
compiladores e flags. Usar a mesma base, K, semente e criterio de parada.
Definir e informar o trecho cronometrado. Em CUDA, sincronizar a GPU antes
de encerrar a medicao e informar se transferencias estao incluidas.
Repetir as medicoes e registrar a quantidade de repeticoes e a estatistica
utilizada. Conferir tambem os resultados e a inercia, considerando as
diferencas numericas de ponto flutuante entre as versoes.

Versao                 Tempo (s)    Speedup (Tseq / Tversao)
Sequencial             PENDENTE     1,00
OpenMP  1 thread       PENDENTE     PENDENTE
OpenMP  2 threads      PENDENTE     PENDENTE
OpenMP  4 threads      PENDENTE     PENDENTE
OpenMP  8 threads      PENDENTE     PENDENTE
OpenMP 16 threads      PENDENTE     PENDENTE
OpenMP 32 threads      PENDENTE     PENDENTE
CUDA                   PENDENTE     PENDENTE

Na implementacao OpenMP, configurar OMP_NUM_THREADS para cada medicao.
Exemplo em Bash:      OMP_NUM_THREADS=8 ./build/kmeans_paralelo
Exemplo em PowerShell:
    $env:OMP_NUM_THREADS = "8"
    ./build/kmeans_paralelo.exe
Copiar os tempos medidos para os comentarios iniciais dos codigos.
Comentar as mudancas de paralelizacao nos locais em que forem realizadas.
Escalabilidade e speedup ainda precisam ser medidos; nao estao garantidos
por esta estrutura. Nao e obrigatorio testar diferentes tamanhos de blocos
CUDA, conforme o enunciado.
