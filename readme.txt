K-MEANS SEQUENCIAL, OPENMP E CUDA
 
Arquivos
Sequencial/kmeans_sequencial.c
OpenMP/kmeans_paralelo.c
CUDA/kmeans_cuda.cu
Cada arquivo e independente e pode ser compilado sozinho.
 
Base
Gas Sensor Array Under Dynamic Gas Mixtures, UCI, Jordi Fonollosa (2015).
https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures
Extrair o ZIP em Database/. Os dados nao sao incluidos no Git.
O programa espera o arquivo original com cabecalho e 19 colunas numericas.
Descarta tempo e concentracoes e usa as 16 leituras dos sensores.
Foi usado o ethylene_CO.txt completo: 4.208.261 pontos de 16 dimensoes.
 
ESCOLHA DOS PARAMETROS
K=32 e 30 iteracoes nao sao arbitrarios. K=32 da trabalho suficiente para o
sequencial passar de 30 s, bem acima do minimo de 10 s pedido, e para a GPU
ter o que fazer. O limite de 30 iteracoes e um orcamento fixo: ele e
atingido nas tres versoes, entao todas executam exatamente o mesmo numero de
passagens sobre a base e a comparacao de tempo e justa. Se a parada fosse
por convergencia, versoes diferentes poderiam parar em iteracoes diferentes
e os tempos deixariam de ser comparaveis.
 
PRECISAO: FLOAT NOS DADOS, DOUBLE NAS CONTAS
A base e guardada em float e os centroides, somas e distancias em double.
Em float a base ocupa 257 MB em vez de 514 MB, o que importa porque o gargalo
do laco e banda de memoria, e porque assim ela cabe com folga nos 8 GB da
GPU. Ja o acumulo e feito em double: somar 4,2 milhoes de valores em float
perderia precisao, e os centroides precisam ser estaveis para o criterio de
parada por deslocamento funcionar.
 
A APLICACAO
K-means agrupa pontos em K grupos. Comeca escolhendo K pontos como
centroides e repete dois passos ate convergir:
  1. Atribuicao: cada ponto vai para o centroide mais proximo.
  2. Atualizacao: cada centroide vira a media dos pontos do seu grupo.
Aqui os pontos sao leituras simultaneas de 16 sensores de gas, e os grupos
correspondem a regimes de operacao parecidos da mistura gasosa.
O custo esta quase todo no passo 1, que e O(n * K * DIM) por iteracao: para
esta base sao 4,2 milhoes de pontos contra 32 centroides de 16 dimensoes,
repetido 30 vezes. E justamente esse laco que as duas versoes paralelizam.
 
As tres versoes padronizam os sensores, escolhem os mesmos centroides
iniciais com semente 42 e aplicam os mesmos criterios de parada:
convergencia (nenhum ponto muda de grupo, ou deslocamento maximo <= 0.0001)
ou o limite de iteracoes informado.
Um grupo vazio conserva seu centroide anterior.
A saida mostra pontos, K, threads ou GPU, iteracoes, motivo da parada,
inercia e tempo.
A inercia e a soma das distancias ao quadrado aos centroides finais, e serve
para conferir que as tres versoes chegaram ao mesmo resultado.
Tempo k-means: inclui inicializacao, iteracoes e avaliacao final; exclui
leitura e padronizacao.
Tempo total (real): desde o inicio do programa ate liberar a memoria.
 
PARALELIZACAO EM OPENMP
O laco de atribuicao recebe "#pragma omp for schedule(static)": cada thread
fica com uma faixa dos pontos.
O problema e o acumulo das somas e contagens por grupo, em que varias
threads escreveriam na mesma posicao. Em vez de usar atomic ou critical, que
serializariam o laco, cada thread tem seus proprios vetores de somas e
contagens. Ao final da regiao paralela os vetores sao combinados em ordem
fixa, o que tambem torna o resultado reproduzivel.
A contagem de pontos que mudaram de grupo usa reduction(+:mudancas).
A avaliacao final da inercia usa reduction(+:inercia).
 
PARALELIZACAO EM CUDA
A base inteira vai uma unica vez para a memoria da GPU, antes do laco: sao
257 MB em 0,049 s. Como o laco faz 30 iteracoes sobre os mesmos dados, essa
transferencia representa apenas 1,4% do tempo de k-means.
A atribuicao virou um kernel com uma thread por ponto.
O acumulo usa acumuladores POR BLOCO em memoria compartilhada, pela mesma
razao dos acumuladores por thread do OpenMP. Cada bloco soma localmente com
atomicAdd e no fim leva o resultado para a memoria global, trocando milhoes
de operacoes atomicas globais por alguns milhares.
A contagem de mudancas segue a mesma ideia, o que importa porque na primeira
iteracao todos os 4,2 milhoes de pontos mudam de grupo.
O recalculo dos centroides continua no host: sao apenas K*DIM = 512 valores
por iteracao, e mante-lo ali garante a mesma regra de grupo vazio e o mesmo
criterio de parada das outras versoes.
A inercia final usa reducao em arvore na memoria compartilhada, com um unico
atomicAdd por bloco.
As distancias sao calculadas em double, como nas outras versoes. Em placas
GeForce o desempenho em double e 1/64 do desempenho em float, entao float
deixaria o kernel varias vezes mais rapido; optou-se por double para que as
tres versoes facam exatamente a mesma conta e os tempos sejam comparaveis.
 
COMPILAR (Linux/WSL, na raiz do repositorio)
mkdir -p build
gcc -O3 -std=c11 -Wall -Wextra Sequencial/kmeans_sequencial.c -o build/kmeans_sequencial -lm
gcc -O3 -std=c11 -Wall -Wextra -fopenmp OpenMP/kmeans_paralelo.c -o build/kmeans_paralelo -lm
nvcc -O3 -arch=sm_86 CUDA/kmeans_cuda.cu -o build/kmeans_cuda
 
A flag -arch deve corresponder a GPU usada: sm_75 (Turing), sm_86 (Ampere,
caso da RTX 3050), sm_89 (Ada). Sem ela, a primeira execucao paga a
recompilacao do PTX e o tempo do primeiro kernel fica distorcido.
 
EXECUTAR
Os tres argumentos sao: caminho da base, K, limite de iteracoes.
base='Database/gas+sensor+array+under+dynamic+gas+mixtures/ethylene_CO.txt'
./build/kmeans_sequencial "$base" 32 30
for t in 1 2 4 8 16 32; do
  OMP_NUM_THREADS=$t ./build/kmeans_paralelo "$base" 32 30
done
./build/kmeans_cuda "$base" 32 30
 
Observacao: ler a base a partir de /mnt/c no WSL e bem mais lento que a
partir do sistema de arquivos nativo do Linux. Isso nao afeta o tempo de
k-means, mas infla o tempo total real.
 
COMPILAR NO WINDOWS (Developer PowerShell for Visual Studio, na raiz)
Se estiver usando um PowerShell comum, ative o compilador neste terminal:
& 'C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
Executar a ativacao uma vez a cada novo terminal. Depois, compilar:
cl /nologo /O2 /std:c11 /W4 /D_CRT_SECURE_NO_WARNINGS Sequencial/kmeans_sequencial.c /Febuild/kmeans_sequencial.exe /Fobuild/kmeans_sequencial.obj
cl /nologo /O2 /std:c11 /W4 /D_CRT_SECURE_NO_WARNINGS /openmp OpenMP/kmeans_paralelo.c /Febuild/kmeans_paralelo.exe /Fobuild/kmeans_paralelo.obj
 
EXECUTAR NO WINDOWS (PowerShell)
$base = 'Database/gas+sensor+array+under+dynamic+gas+mixtures/ethylene_CO.txt'
./build/kmeans_sequencial.exe $base 32 30
$env:OMP_NUM_THREADS = '4'
./build/kmeans_paralelo.exe $base 32 30
 
 
================================================================
TEMPOS
================================================================
 
MAQUINA A - usada para as tres versoes
AMD Ryzen 3 2200G, 4 nucleos fisicos (sem SMT).
NVIDIA GeForce RTX 3050, 8 GB, compute capability 8.6.
Ubuntu 24.04 no WSL2; GCC 13.3.0 -O3 -std=c11; nvcc 12.0 -O3 -arch=sm_86.
Base lida de /mnt/c, como na maquina B.
4.208.261 pontos, K=32, semente 42, limite de 30 iteracoes (atingido).
Uma execucao por configuracao, 01/12/2026.
 
Versao       Threads   K-means (s)   Total real (s)   Speedup real   Speedup k-means
Sequencial      1      32.337188      81.296236       1.000x         1.000x
OpenMP          1      32.188288      79.970996       1.017x         1.005x
OpenMP          2      17.039296      65.805214       1.235x         1.898x
OpenMP          4      10.871846      59.523776       1.366x         2.974x
OpenMP          8      11.203828      60.910931       1.335x         2.886x
OpenMP         16      10.906431      59.934693       1.356x         2.965x
OpenMP         32      10.875040      59.588979       1.364x         2.974x
CUDA          GPU       3.400837      52.850934       1.538x         9.509x
 
PISO DE RUIDO DA MEDICAO
Para saber quais diferencas sao reais, a configuracao de 4 threads foi
executada tres vezes seguidas: 10.865430 / 11.002244 / 10.923187 s.
A dispersao e de 1,3%. Diferenca menor que isso nao deve ser interpretada
como efeito do codigo.
 
MAQUINA B - apenas sequencial e OpenMP (nao possui GPU NVIDIA)
AMD Ryzen 5 5500, 6 nucleos / 12 threads.
Ubuntu 26.04 no WSL2; GCC 15.2.0 -O3 -std=c11.
 
Versao       Threads   K-means (s)   Total real (s)   Speedup real   Speedup k-means
Sequencial      1      24.721413      57.366509       1.000x         1.000x
OpenMP          1      25.169311      57.700547       0.994x         0.982x
OpenMP          2      12.894710      45.442433       1.262x         1.917x
OpenMP          4       7.278949      39.760901       1.443x         3.396x
OpenMP          8       4.645916      37.051594       1.548x         5.321x
OpenMP         16       4.291753      36.873170       1.556x         5.760x
OpenMP         32       3.989375      36.449459       1.574x         6.197x
 
Speedup real = tempo total real sequencial / tempo total real da versao.
Speedup k-means = tempo k-means sequencial / tempo k-means da versao.
Cada maquina usa o proprio sequencial como referencia; comparar uma GPU com
o sequencial de outro processador nao teria sentido.
 
 
================================================================
ANALISE
================================================================
 
CORRETUDE
As tres versoes chegam a mesma inercia, 5511444.37668, com as mesmas 30
iteracoes e o mesmo motivo de parada. A versao CUDA difere do sequencial a
partir do 13o digito significativo (diferenca relativa de 6e-14), o que e
apenas o efeito da ordem das somas em ponto flutuante: na GPU a ordem em que
as threads de um bloco somam com atomicAdd nao e fixa. O agrupamento e o
mesmo.
 
ESCALABILIDADE DO OPENMP
Na maquina A o speedup do k-means cresce de 1,00x para 1,90x e 2,97x ao ir
de 1 para 2 e 4 threads, e para de crescer dali em diante: 4, 8, 16 e 32
threads ficam todos entre 10,87 s e 11,20 s.
O motivo e que a maquina tem exatamente 4 nucleos fisicos e nao tem SMT.
Pedir mais threads nao cria mais unidades de execucao; a partir dai elas
apenas se revezam nos mesmos quatro nucleos.
A configuracao de 8 threads e reproduzivelmente cerca de 3% mais lenta que
as de 4, 16 e 32 (11,204 s em duas varreduras independentes, com diferenca
de 0,004% entre elas). Como o piso de ruido medido e 1,3%, a diferenca e
real, mas pequena; a explicacao mais plausivel e a competicao por cache
entre exatamente duas threads por nucleo, o que nao foi confirmado com
medicao.
Na maquina B, com 6 nucleos e 12 threads logicas, o speedup continua subindo
ate 5,32x com 8 threads e chega a 6,20x com 32, porque ha mais paralelismo
real disponivel. As duas maquinas mostram o mesmo padrao: o speedup cresce
ate o numero de unidades de execucao e estaciona depois.
A eficiencia em 4 threads e de 74% na maquina A. O que falta para 100% vem
principalmente da banda de memoria: o laco percorre 257 MB de dados a cada
iteracao e faz poucas contas por byte lido, entao as threads competem pelo
acesso a memoria.
 
DESEMPENHO DA VERSAO CUDA
A GPU faz o k-means em 3,40 s contra 32,34 s do sequencial, um speedup de
9,51x, e e 3,20x mais rapida que a melhor configuracao de OpenMP (10,87 s).
O ponto importante e que a transferencia da base nao atrapalha: 0,049 s em
3,40 s, ou 1,4%. Isso acontece porque o algoritmo faz 30 passagens sobre os
mesmos dados, entao o custo de leva-los para a GPU e pago uma vez e diluido.
Em problemas de uma passagem so, como um somatorio ou uma soma de prefixos,
a transferencia domina e a GPU costuma perder para a CPU.
O speedup poderia ser bem maior: as distancias sao calculadas em double, e
em placas GeForce o double roda a 1/64 da velocidade do float. Usar float
tornaria o kernel varias vezes mais rapido, ao custo de os resultados
deixarem de ser numericamente identicos aos da CPU.
 
O LIMITE DO SPEEDUP TOTAL
O speedup do k-means chega a 9,51x, mas o speedup do tempo total para em
1,54x. A diferenca e a Lei de Amdahl: a leitura da base e a padronizacao
continuam sequenciais nas tres versoes e custam cerca de 49 s.
Na versao CUDA esses 49,4 s representam 93% do tempo total: o k-means ja foi
otimizado a ponto de deixar de ser o gargalo, e agora quem manda e a parte
que nao foi paralelizada.
E a demonstracao pratica do limite: por mais que se acelere a parte
paralela, o tempo total nunca cai abaixo da fracao sequencial. Para melhorar
o total seria preciso atacar a leitura, por exemplo carregando o arquivo
inteiro na memoria e fazendo a conversao dos numeros em paralelo. Sao cerca
de 80 milhoes de chamadas a strtod para converter o texto.
Vale registrar que a localizacao do arquivo pesa muito nesse numero: uma
medicao anterior com a base no sistema de arquivos nativo do WSL deu 48,7 s
de tempo total no sequencial, contra os 81,3 s lendo de /mnt/c. O tempo de
k-means nao muda, porque o cronometro so comeca depois da leitura.
 