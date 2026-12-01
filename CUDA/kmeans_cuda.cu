/*
 * K-means em CUDA: 16 sensores da base Gas Sensor.
 * Mesma base, mesma semente e mesmos criterios nas tres versoes.
 *
 * MEDICOES
 *
 * Maquina A (com GPU) - usada para as tres versoes:
 *   AMD Ryzen 3 2200G, 4 nucleos fisicos (sem SMT)
 *   NVIDIA GeForce RTX 3050, 8 GB, compute capability 8.6
 *   Ubuntu 24.04 no WSL2; GCC 13.3.0 -O3 -std=c11; nvcc 12.0 -O3 -arch=sm_86
 *
 * Versao       Threads   K-means (s)   Total real (s)   Speedup real   Speedup k-means
 * Sequencial      1      32.337188      81.296236       1.000x         1.000x
 * OpenMP          1      32.188288      79.970996       1.017x         1.005x
 * OpenMP          2      17.039296      65.805214       1.235x         1.898x
 * OpenMP          4      10.871846      59.523776       1.366x         2.974x
 * OpenMP          8      11.203828      60.910931       1.335x         2.886x
 * OpenMP         16      10.906431      59.934693       1.356x         2.965x
 * OpenMP         32      10.875040      59.588979       1.364x         2.974x
 * CUDA          GPU       3.400837      52.850934       1.538x         9.509x
 *
 * Maquina B (sem GPU) - apenas sequencial e OpenMP:
 *   AMD Ryzen 5 5500, 6 nucleos / 12 threads
 *   Ubuntu 26.04 no WSL2; GCC 15.2.0 -O3 -std=c11
 *
 * Sequencial      1      24.721413      57.366509       1.000x         1.000x
 * OpenMP          1      25.169311      57.700547       0.994x         0.982x
 * OpenMP          2      12.894710      45.442433       1.262x         1.917x
 * OpenMP          4       7.278949      39.760901       1.443x         3.396x
 * OpenMP          8       4.645916      37.051594       1.548x         5.321x
 * OpenMP         16       4.291753      36.873170       1.556x         5.760x
 * OpenMP         32       3.989375      36.449459       1.574x         6.197x
 *
 * Base ethylene_CO.txt completa (642 MB, lida de /mnt/c nas duas maquinas):
 * 4.208.261 pontos, K=32, semente 42, sensores padronizados,
 * limite de 30 iteracoes (atingido em todas).
 * Piso de ruido medido na maquina A (mesma configuracao 3 vezes): 1,3%.
 * As tres versoes produzem a mesma inercia: 5511444.37668 (as diferencas
 * ficam a partir do 13o digito, por causa da ordem das somas).
 * Analise completa no readme.txt.
 * ==========================================================================
 * O QUE MUDOU PARA PARALELIZAR EM CUDA
 * ==========================================================================
 *
 * 1) A base inteira e copiada UMA VEZ para a memoria da GPU, antes do laco.
 *    Sao 269 MB, cerca de 0,05 s. Como o laco executa 30 iteracoes sobre os
 *    mesmos dados, essa transferencia e amortizada e nao domina o tempo.
 *    (Nos exercicios de somatorio e scan a transferencia dominava justamente
 *    porque havia um unico passo sobre os dados.)
 *
 * 2) A etapa de atribuicao, que e O(n * K * DIM) e representa quase todo o
 *    tempo, virou o kernel_atribuir: uma thread por ponto.
 *
 * 3) O acumulo de somas e contagens e o mesmo problema de condicao de corrida
 *    resolvido no OpenMP com acumuladores por thread. Na GPU seriam milhoes de
 *    threads, entao os acumuladores sao POR BLOCO, em memoria compartilhada:
 *    as threads do bloco somam ali com atomicAdd, e no fim apenas uma thread
 *    por posicao leva o resultado para a memoria global. Isso troca milhoes de
 *    atomicAdd globais por alguns milhares.
 *
 * 4) A contagem de mudancas tambem e reduzida por bloco antes de ir para a
 *    memoria global, pelo mesmo motivo: na primeira iteracao TODOS os pontos
 *    mudam de grupo, o que geraria 4,2 milhoes de atomicAdd globais.
 *
 * 5) O recalculo dos centroides continua no host. Sao apenas K*DIM = 512
 *    valores por iteracao; levar isso para a GPU nao compensaria, e manter no
 *    host garante exatamente a mesma regra de grupo vazio e o mesmo criterio
 *    de parada das outras duas versoes.
 *
 * 6) A inercia final usa reducao em arvore na memoria compartilhada, com um
 *    unico atomicAdd por bloco.
 *
 * DECISAO DE PROJETO: as distancias sao calculadas em double, como nas outras
 * versoes. Em placas GeForce o desempenho em double e 1/64 do desempenho em
 * float, entao usar float deixaria o kernel varias vezes mais rapido. Optou-se
 * por double para que o resultado seja numericamente comparavel ao da CPU: a
 * comparacao de tempo so faz sentido se as tres versoes fizerem a mesma conta.
 */

#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <errno.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#define DIM 16
#define TOLERANCIA 0.0001
#define THREADS_POR_BLOCO 256

static void erro(const char *mensagem)
{
    fprintf(stderr, "Erro: %s\n", mensagem);
    exit(EXIT_FAILURE);
}

/* Toda chamada CUDA e verificada: um erro silencioso aqui apareceria mais
 * tarde como resultado errado, nao como falha. */
#define CUDA_OK(chamada)                                                      \
    do {                                                                      \
        cudaError_t codigo = (chamada);                                       \
        if (codigo != cudaSuccess) {                                          \
            fprintf(stderr, "Erro CUDA (%s:%d): %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(codigo));          \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

static void *alocar(size_t quantidade, size_t tamanho)
{
    if (quantidade > SIZE_MAX / tamanho) erro("tamanho muito grande.");
    void *memoria = calloc(quantidade, tamanho);
    if (!memoria) erro("memoria insuficiente.");
    return memoria;
}

/* Tempo de parede: clock() nao serve para comparar execucoes paralelas. */
static double tempo(void)
{
#ifdef _WIN32
    LARGE_INTEGER contador, frequencia;
    QueryPerformanceFrequency(&frequencia);
    QueryPerformanceCounter(&contador);
    return (double)contador.QuadPart / (double)frequencia.QuadPart;
#else
    struct timespec instante;
    if (clock_gettime(CLOCK_MONOTONIC, &instante)) erro("falha no relogio.");
    return instante.tv_sec + instante.tv_nsec / 1e9;
#endif
}

static int inteiro(const char *texto)
{
    char *fim;
    errno = 0;
    long valor = strtol(texto, &fim, 10);
    if (errno || fim == texto || *fim || valor <= 0 || valor > INT_MAX)
        erro("K e iteracoes devem ser inteiros positivos.");
    return (int)valor;
}

static float *ler_dados(const char *caminho, long long *n)
{
    FILE *arquivo = fopen(caminho, "r");
    if (!arquivo) erro("nao foi possivel abrir a base.");
    char linha[4096];
    size_t capacidade = 65536;
    float *dados = (float *)alocar(capacidade, DIM * sizeof(float));
    *n = 0;

    /* A base Gas Sensor possui uma linha de cabecalho e 19 colunas. */
    if (!fgets(linha, sizeof linha, arquivo)) erro("base vazia.");
    while (fgets(linha, sizeof linha, arquivo)) {
        if (!strchr(linha, '\n') && !feof(arquivo)) erro("linha muito longa.");
        char *p = linha;
        float sensores[DIM];
        for (int coluna = 0; coluna < DIM + 3; coluna++) {
            char *fim;
            double valor = strtod(p, &fim);
            if (fim == p || !isfinite(valor) || fabs(valor) > FLT_MAX ||
                (*fim && *fim != ' ' && *fim != '\t' && *fim != '\r' && *fim != '\n'))
                erro("linha invalida; esperadas 19 colunas numericas.");
            /* Descarta tempo e duas concentracoes; usa apenas os sensores. */
            if (coluna >= 3) sensores[coluna - 3] = (float)valor;
            p = fim;
        }
        if (strspn(p, " \t\r\n") != strlen(p)) erro("colunas extras na entrada.");
        if ((size_t)*n == capacidade) {
            if (capacidade > SIZE_MAX / (2 * DIM * sizeof(float)))
                erro("base muito grande.");
            capacidade *= 2;
            float *novos = (float *)realloc(dados, capacidade * DIM * sizeof(float));
            if (!novos) erro("memoria insuficiente.");
            dados = novos;
        }
        memcpy(dados + (size_t)*n * DIM, sensores, sizeof sensores);
        (*n)++;
    }
    if (ferror(arquivo)) erro("falha ao ler a base.");
    fclose(arquivo);
    if (!*n) erro("base sem pontos.");
    return dados;
}

static void normalizar(float *dados, long long n)
{
    double media[DIM] = {0}, variancia[DIM] = {0};
    /* Media e variancia incremental (Welford) para cada sensor. */
    for (long long i = 0; i < n; i++)
        for (int d = 0; d < DIM; d++) {
            double diferenca = dados[(size_t)i * DIM + d] - media[d];
            media[d] += diferenca / (double)(i + 1);
            variancia[d] += diferenca * (dados[(size_t)i * DIM + d] - media[d]);
        }
    for (int d = 0; d < DIM; d++) {
        double desvio = sqrt(variancia[d] / (double)n);
        if (desvio == 0) desvio = 1;
        for (long long i = 0; i < n; i++)
            dados[(size_t)i * DIM + d] =
                (float)((dados[(size_t)i * DIM + d] - media[d]) / desvio);
    }
}

/* Gerador fixo para iniciar as tres versoes com os mesmos pontos. */
static uint64_t aleatorio(uint64_t *semente)
{
    uint64_t x = (*semente += UINT64_C(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void iniciar_centroides(const float *dados, long long n, int k, double *centroides)
{
    uint64_t semente = 42;
    size_t faltam = (size_t)k;
    int grupo = 0;
    /* Escolhe K indices distintos sem copiar ou embaralhar a base. */
    for (size_t i = 0; faltam; i++)
        if (aleatorio(&semente) % ((size_t)n - i) < faltam) {
            for (int d = 0; d < DIM; d++)
                centroides[(size_t)grupo * DIM + d] = dados[i * DIM + d];
            grupo++;
            faltam--;
        }
}


/* ==========================================================================
 * KERNEL 1: atribuicao dos pontos e acumulo das somas
 *
 * Uma thread por ponto. Equivale ao laco "for (i = 0; i < n; i++)" que no
 * OpenMP recebe o "#pragma omp for schedule(static)".
 * ========================================================================== */
__global__ void kernel_atribuir(const float *dados, const double *centroides,
                                int *grupos, double *somas,
                                unsigned long long *contagens,
                                unsigned long long *mudancas,
                                long long n, int k)
{
    /* Acumuladores do bloco. Fazem o papel dos acumuladores por thread da
     * versao OpenMP: evitam que milhoes de threads disputem as mesmas
     * posicoes na memoria global. */
    extern __shared__ unsigned char area_compartilhada[];
    double *somas_bloco = (double *)area_compartilhada;
    unsigned long long *contagens_bloco =
        (unsigned long long *)(somas_bloco + (size_t)k * DIM);
    __shared__ unsigned long long mudancas_bloco;

    for (int i = threadIdx.x; i < k * DIM; i += blockDim.x) somas_bloco[i] = 0.0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) contagens_bloco[i] = 0;
    if (threadIdx.x == 0) mudancas_bloco = 0;
    __syncthreads();

    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float *ponto = dados + (size_t)i * DIM;

        /* Mesmo criterio de mais_proximo(): menor distancia euclidiana ao
         * quadrado e, em empate, o grupo de menor indice. */
        int grupo = 0;
        double menor_distancia = DBL_MAX;
        for (int c = 0; c < k; c++) {
            double distancia = 0;
            for (int d = 0; d < DIM; d++) {
                double diferenca = ponto[d] - centroides[(size_t)c * DIM + d];
                distancia += diferenca * diferenca;
            }
            if (distancia < menor_distancia) {
                menor_distancia = distancia;
                grupo = c;
            }
        }

        if (grupos[i] != grupo) atomicAdd(&mudancas_bloco, 1ULL);
        grupos[i] = grupo;

        atomicAdd(&contagens_bloco[grupo], 1ULL);
        for (int d = 0; d < DIM; d++)
            atomicAdd(&somas_bloco[(size_t)grupo * DIM + d], (double)ponto[d]);
    }
    __syncthreads();

    /* Um atomicAdd global por posicao e por bloco, em vez de um por ponto. */
    for (int j = threadIdx.x; j < k * DIM; j += blockDim.x)
        if (somas_bloco[j] != 0.0) atomicAdd(&somas[j], somas_bloco[j]);
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        if (contagens_bloco[j]) atomicAdd(&contagens[j], contagens_bloco[j]);
    if (threadIdx.x == 0 && mudancas_bloco) atomicAdd(mudancas, mudancas_bloco);
}


/* ==========================================================================
 * KERNEL 2: avaliacao final (inercia)
 *
 * Equivale ao laco com "reduction(+:inercia)" da versao OpenMP. Aqui a
 * reducao e feita em arvore na memoria compartilhada e cada bloco contribui
 * com um unico atomicAdd.
 * ========================================================================== */
__global__ void kernel_inercia(const float *dados, const double *centroides,
                               int *grupos, double *inercia, long long n, int k)
{
    __shared__ double parciais[THREADS_POR_BLOCO];
    int t = threadIdx.x;
    parciais[t] = 0.0;

    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float *ponto = dados + (size_t)i * DIM;
        int grupo = 0;
        double menor_distancia = DBL_MAX;
        for (int c = 0; c < k; c++) {
            double distancia = 0;
            for (int d = 0; d < DIM; d++) {
                double diferenca = ponto[d] - centroides[(size_t)c * DIM + d];
                distancia += diferenca * diferenca;
            }
            if (distancia < menor_distancia) {
                menor_distancia = distancia;
                grupo = c;
            }
        }
        grupos[i] = grupo;
        parciais[t] = menor_distancia;
    }
    __syncthreads();

    /* Reducao em arvore: a distancia entre as parcelas dobra a cada passo. */
    for (int passo = blockDim.x / 2; passo > 0; passo /= 2) {
        if (t < passo) parciais[t] += parciais[t + passo];
        __syncthreads();
    }
    if (t == 0) atomicAdd(inercia, parciais[0]);
}


int main(int argc, char **argv)
{
    double inicio_total = tempo();
    if (argc != 4) {
        fprintf(stderr, "Uso: %s arquivo K max_iteracoes\n", argv[0]);
        return EXIT_FAILURE;
    }
    int k = inteiro(argv[2]), max_iteracoes = inteiro(argv[3]);
    long long n;
    float *dados = ler_dados(argv[1], &n);
    if (k > n) erro("K maior que o numero de pontos.");
    normalizar(dados, n);

    /* A medicao exclui a leitura e a normalizacao, como nas outras versoes. */
    double inicio = tempo();

    /* Memoria compartilhada necessaria por bloco: somas (K*DIM doubles) e
     * contagens (K inteiros de 64 bits). */
    size_t bytes_compartilhados =
        (size_t)k * DIM * sizeof(double) + (size_t)k * sizeof(unsigned long long);

    int dispositivo = 0;
    cudaDeviceProp propriedades;
    CUDA_OK(cudaSetDevice(dispositivo));
    CUDA_OK(cudaGetDeviceProperties(&propriedades, dispositivo));
    if (bytes_compartilhados > propriedades.sharedMemPerBlock)
        erro("K grande demais para os acumuladores em memoria compartilhada.");
    /* Inicializa o contexto agora, para nao contar esse custo na primeira
     * transferencia. */
    CUDA_OK(cudaFree(0));

    double *centroides = (double *)alocar((size_t)k, DIM * sizeof(double));
    double *somas = (double *)alocar((size_t)k, DIM * sizeof(double));
    unsigned long long *contagens =
        (unsigned long long *)alocar((size_t)k, sizeof(unsigned long long));
    iniciar_centroides(dados, n, k, centroides);

    /* ---- copia unica da base para a GPU ---- */
    float *d_dados;
    double *d_centroides, *d_somas, *d_inercia;
    int *d_grupos;
    unsigned long long *d_contagens, *d_mudancas;

    size_t bytes_dados = (size_t)n * DIM * sizeof(float);
    CUDA_OK(cudaMalloc(&d_dados, bytes_dados));
    CUDA_OK(cudaMalloc(&d_centroides, (size_t)k * DIM * sizeof(double)));
    CUDA_OK(cudaMalloc(&d_somas, (size_t)k * DIM * sizeof(double)));
    CUDA_OK(cudaMalloc(&d_contagens, (size_t)k * sizeof(unsigned long long)));
    CUDA_OK(cudaMalloc(&d_grupos, (size_t)n * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_mudancas, sizeof(unsigned long long)));
    CUDA_OK(cudaMalloc(&d_inercia, sizeof(double)));

    double inicio_copia = tempo();
    CUDA_OK(cudaMemcpy(d_dados, dados, bytes_dados, cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());
    double segundos_copia = tempo() - inicio_copia;

    /* grupos comecam em -1, como nas outras versoes, para que a primeira
     * iteracao conte todos os pontos como mudanca. */
    CUDA_OK(cudaMemset(d_grupos, 0xFF, (size_t)n * sizeof(int)));

    long long blocos = (n + THREADS_POR_BLOCO - 1) / THREADS_POR_BLOCO;
    int iteracoes = 0, convergiu = 0;

    while (iteracoes < max_iteracoes) {
        CUDA_OK(cudaMemset(d_somas, 0, (size_t)k * DIM * sizeof(double)));
        CUDA_OK(cudaMemset(d_contagens, 0, (size_t)k * sizeof(unsigned long long)));
        CUDA_OK(cudaMemset(d_mudancas, 0, sizeof(unsigned long long)));
        CUDA_OK(cudaMemcpy(d_centroides, centroides,
                           (size_t)k * DIM * sizeof(double), cudaMemcpyHostToDevice));

        kernel_atribuir<<<(unsigned)blocos, THREADS_POR_BLOCO, bytes_compartilhados>>>(
            d_dados, d_centroides, d_grupos, d_somas, d_contagens, d_mudancas, n, k);
        CUDA_OK(cudaGetLastError());

        /* Traz de volta apenas os acumuladores: K*DIM + K + 1 valores. */
        unsigned long long mudancas = 0;
        CUDA_OK(cudaMemcpy(somas, d_somas, (size_t)k * DIM * sizeof(double),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(contagens, d_contagens, (size_t)k * sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&mudancas, d_mudancas, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost));

        /* Recalculo dos centroides no host: mesma regra das outras versoes. */
        double maior_deslocamento = 0;
        for (int c = 0; c < k; c++) {
            unsigned long long quantidade = contagens[c];
            double deslocamento = 0;
            for (int d = 0; d < DIM; d++) {
                size_t posicao = (size_t)c * DIM + d;
                double soma = somas[posicao];
                /* Grupo vazio conserva seu centroide anterior. */
                double novo = quantidade ? soma / (double)quantidade : centroides[posicao];
                double diferenca = novo - centroides[posicao];
                deslocamento += diferenca * diferenca;
                centroides[posicao] = novo;
            }
            if (deslocamento > maior_deslocamento) maior_deslocamento = deslocamento;
        }
        iteracoes++;
        if (!mudancas || maior_deslocamento <= TOLERANCIA * TOLERANCIA) {
            convergiu = 1;
            break;
        }
    }

    /* Avalia os centroides finais, mesmo quando parar pelo limite. */
    double inercia = 0;
    CUDA_OK(cudaMemset(d_inercia, 0, sizeof(double)));
    CUDA_OK(cudaMemcpy(d_centroides, centroides, (size_t)k * DIM * sizeof(double),
                       cudaMemcpyHostToDevice));
    kernel_inercia<<<(unsigned)blocos, THREADS_POR_BLOCO>>>(
        d_dados, d_centroides, d_grupos, d_inercia, n, k);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(&inercia, d_inercia, sizeof(double), cudaMemcpyDeviceToHost));

    double segundos = tempo() - inicio;
    printf("Pontos: %lld\nK: %d\nGPU: %s\nIteracoes: %d\n"
           "Parada: %s\nInercia: %.17g\nTempo k-means: %.6f s\n",
           n, k, propriedades.name, iteracoes,
           convergiu ? "convergencia" : "limite de iteracoes", inercia, segundos);
    printf("Copia da base para a GPU: %.6f s (%.1f MB)\n",
           segundos_copia, bytes_dados / 1048576.0);

    CUDA_OK(cudaFree(d_dados));
    CUDA_OK(cudaFree(d_centroides));
    CUDA_OK(cudaFree(d_somas));
    CUDA_OK(cudaFree(d_contagens));
    CUDA_OK(cudaFree(d_grupos));
    CUDA_OK(cudaFree(d_mudancas));
    CUDA_OK(cudaFree(d_inercia));
    free(dados);
    free(centroides);
    free(somas);
    free(contagens);
    /* Tempo real desde o inicio, incluindo leitura e normalizacao. */
    fflush(stdout);
    printf("Tempo total (real): %.6f s\n", tempo() - inicio_total);
    return EXIT_SUCCESS;
}
