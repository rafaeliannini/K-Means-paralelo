/*
 * K-means paralelo com OpenMP: 16 sensores da base Gas Sensor.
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
#include <omp.h>
#define DIM 16
#define TOLERANCIA 0.0001

static void erro(const char *mensagem)
{
    fprintf(stderr, "Erro: %s\n", mensagem);
    exit(EXIT_FAILURE);
}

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
    float *dados = alocar(capacidade, DIM * sizeof(float));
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
            float *novos = realloc(dados, capacidade * DIM * sizeof(float));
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

/* Gerador fixo para iniciar as duas versoes com os mesmos pontos. */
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

static int mais_proximo(const float *ponto, const double *centroides,
                        int k, double *menor_distancia)
{
    int grupo = 0;
    *menor_distancia = DBL_MAX;
    for (int c = 0; c < k; c++) {
        double distancia = 0;
        for (int d = 0; d < DIM; d++) {
            double diferenca = ponto[d] - centroides[(size_t)c * DIM + d];
            distancia += diferenca * diferenca;
        }
        /* Em empate, mantem o grupo de menor indice. */
        if (distancia < *menor_distancia) {
            *menor_distancia = distancia;
            grupo = c;
        }
    }
    return grupo;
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

    /* A medicao exclui a leitura e a normalizacao. */
    double inicio = tempo();
    omp_set_dynamic(0);
    int threads = omp_get_max_threads(), threads_usadas = 1;
    if ((size_t)k > SIZE_MAX / (size_t)threads / DIM / sizeof(double))
        erro("numero de grupos ou threads muito grande.");
    double *centroides = alocar((size_t)k, DIM * sizeof(double));
    int *grupos = alocar((size_t)n, sizeof(int));
    /* Memoria adicional apenas para os acumuladores por thread. */
    double *somas = alocar((size_t)threads * k, DIM * sizeof(double));
    size_t *contagens = alocar((size_t)threads * k, sizeof(size_t));
    for (long long i = 0; i < n; i++) grupos[i] = -1;
    iniciar_centroides(dados, n, k, centroides);
    int iteracoes = 0, convergiu = 0;

    while (iteracoes < max_iteracoes) {
        memset(somas, 0, (size_t)threads * k * DIM * sizeof(double));
        memset(contagens, 0, (size_t)threads * k * sizeof(size_t));
        long long mudancas = 0;
        /* Cada thread acumula suas somas/contagens sem atomic ou critical. */
#pragma omp parallel reduction(+:mudancas)
        {
            int id = omp_get_thread_num();
            double *somas_locais = somas + (size_t)id * k * DIM;
            size_t *contagens_locais = contagens + (size_t)id * k;
            long long i;
#pragma omp single
            threads_usadas = omp_get_num_threads();
            /* Distribui os pontos; cada rotulo tem um unico escritor.
             * A barreira ao final garante que as somas estejam prontas. */
#pragma omp for schedule(static)
            for (i = 0; i < n; i++) {
                const float *ponto = dados + (size_t)i * DIM;
                double distancia;
                int grupo = mais_proximo(ponto, centroides, k, &distancia);
                mudancas += grupos[i] != grupo;
                grupos[i] = grupo;
                contagens_locais[grupo]++;
                for (int d = 0; d < DIM; d++)
                    somas_locais[(size_t)grupo * DIM + d] += ponto[d];
            }
        }

        double maior_deslocamento = 0;
        for (int c = 0; c < k; c++) {
            /* Combina os resultados das threads em ordem fixa. */
            size_t quantidade = 0;
            for (int t = 0; t < threads_usadas; t++)
                quantidade += contagens[(size_t)t * k + c];
            double deslocamento = 0;
            for (int d = 0; d < DIM; d++) {
                size_t posicao = (size_t)c * DIM + d;
                double soma = 0;
                for (int t = 0; t < threads_usadas; t++)
                    soma += somas[(size_t)t * k * DIM + posicao];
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
    long long i;
    /* Reducao escalar para somar as distancias finais em paralelo. */
#pragma omp parallel for schedule(static) reduction(+:inercia)
    for (i = 0; i < n; i++) {
        double distancia;
        grupos[i] = mais_proximo(dados + (size_t)i * DIM, centroides, k, &distancia);
        inercia += distancia;
    }
    double segundos = tempo() - inicio;
    printf("Pontos: %lld\nK: %d\nThreads: %d\nIteracoes: %d\n"
           "Parada: %s\nInercia: %.17g\nTempo k-means: %.6f s\n",
           n, k, threads_usadas, iteracoes,
           convergiu ? "convergencia" : "limite de iteracoes", inercia, segundos);

    free(dados);
    free(grupos);
    free(centroides);
    free(somas);
    free(contagens);
    /* Tempo real desde o inicio, incluindo leitura e normalizacao. */
    fflush(stdout);
    printf("Tempo total (real): %.6f s\n", tempo() - inicio_total);
    return EXIT_SUCCESS;
}
