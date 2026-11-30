/*
 * K-means paralelo em C com OpenMP.
 * Estrutura inicial: algoritmo e paralelizacao ainda nao implementados.
 *
 * Tempos de execucao na mesma base, com os mesmos parametros:
 * Sequencial: PENDENTE
 * OpenMP,  1 thread:  PENDENTE
 * OpenMP,  2 threads: PENDENTE
 * OpenMP,  4 threads: PENDENTE
 * OpenMP,  8 threads: PENDENTE
 * OpenMP, 16 threads: PENDENTE
 * OpenMP, 32 threads: PENDENTE
 *
 * Plano de paralelizacao (comentar tambem cada mudanca quando implementada):
 * - Distribuir a atribuicao dos pontos entre as threads.
 * - Usar acumuladores locais e reducao para somas e contagens por grupo,
 *   evitando condicoes de corrida na atualizacao dos centroides.
 * - Sincronizar as etapas antes da proxima iteracao.
 * - Manter base, inicializacao e criterio de parada da versao sequencial.
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(void)
{
    fprintf(stderr, "K-means OpenMP: implementacao pendente.\n");
    return EXIT_FAILURE;
}
