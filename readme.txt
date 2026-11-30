K-MEANS SEQUENCIAL E OPENMP

Arquivos
Sequencial/kmeans_sequencial.c
OpenMP/kmeans_paralelo.c
Cada arquivo e independente e pode ser compilado sozinho.
CUDA ainda aguarda desenvolvimento.

Base
Gas Sensor Array Under Dynamic Gas Mixtures, UCI, Jordi Fonollosa (2015).
https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures
Extrair o ZIP em Database/. Os dados nao sao incluidos no Git.
O programa espera o arquivo original com cabecalho e 19 colunas numericas.
Descarta tempo e concentracoes e usa as 16 leituras dos sensores.

Algoritmo
As duas versoes padronizam os sensores, escolhem os mesmos centroides
iniciais com semente 42 e repetem: atribuir cada ponto ao centroide mais
proximo e recalcular os centroides pelas medias dos grupos.
Um grupo vazio conserva seu centroide anterior.
A execucao para por convergencia (sem mudanca de grupo ou deslocamento
maximo <= 0.0001) ou ao atingir o limite de iteracoes informado.
OpenMP divide os pontos entre threads e usa somas/contagens por thread
para evitar condicoes de corrida. As mudancas estao comentadas no codigo.
A saida mostra pontos, K, threads, iteracoes, motivo da parada, inercia e tempo.
A inercia e a soma das distancias ao quadrado aos centroides finais.
Tempo k-means: inclui inicializacao, iteracoes e avaliacao final; exclui
leitura e padronizacao.
Tempo total (real): desde o inicio do programa ate liberar a memoria,
incluindo leitura, padronizacao e k-means.
Usar os mesmos parametros e o mesmo tipo de tempo para comparar as versoes.

Linux (recomendado):

COMPILAR COM GCC (Linux/WSL, na raiz do repositorio)
gcc -O3 -std=c11 -Wall -Wextra Sequencial/kmeans_sequencial.c -o build/kmeans_sequencial -lm
gcc -O3 -std=c11 -Wall -Wextra -fopenmp OpenMP/kmeans_paralelo.c -o build/kmeans_paralelo -lm

EXECUTAR NO LINUX/WSL
Os tres argumentos sao: caminho da base, K, limite de iteracoes.
base='Database/gas+sensor+array+under+dynamic+gas+mixtures/ethylene_CO.txt'
./build/kmeans_sequencial "$base" 32 30
OMP_NUM_THREADS=1 ./build/kmeans_paralelo "$base" 32 30
OMP_NUM_THREADS=2 ./build/kmeans_paralelo "$base" 32 30
OMP_NUM_THREADS=4 ./build/kmeans_paralelo "$base" 32 30
OMP_NUM_THREADS=8 ./build/kmeans_paralelo "$base" 32 30
OMP_NUM_THREADS=16 ./build/kmeans_paralelo "$base" 32 30
OMP_NUM_THREADS=32 ./build/kmeans_paralelo "$base" 32 30

Windows:
COMPILAR NO WINDOWS (Developer PowerShell for Visual Studio, na raiz)
Se estiver usando um PowerShell comum, ative o compilador neste terminal:
& 'C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
O caminho acima corresponde ao Visual Studio instalado no meu computador, pode ser diferente em outros.
Executar a ativacao uma vez a cada novo terminal. Depois, compilar:
cl /nologo /O2 /std:c11 /W4 /D_CRT_SECURE_NO_WARNINGS Sequencial/kmeans_sequencial.c /Febuild/kmeans_sequencial.exe /Fobuild/kmeans_sequencial.obj
cl /nologo /O2 /std:c11 /W4 /D_CRT_SECURE_NO_WARNINGS /openmp OpenMP/kmeans_paralelo.c /Febuild/kmeans_paralelo.exe /Fobuild/kmeans_paralelo.obj

EXECUTAR NO WINDOWS (PowerShell)
$base = 'Database/gas+sensor+array+under+dynamic+gas+mixtures/ethylene_CO.txt'
./build/kmeans_sequencial.exe $base 32 30
$env:OMP_NUM_THREADS = '1'
./build/kmeans_paralelo.exe $base 32 30
$env:OMP_NUM_THREADS = '2'
./build/kmeans_paralelo.exe $base 32 30
$env:OMP_NUM_THREADS = '4'
./build/kmeans_paralelo.exe $base 32 30
$env:OMP_NUM_THREADS = '8'
./build/kmeans_paralelo.exe $base 32 30
$env:OMP_NUM_THREADS = '16'
./build/kmeans_paralelo.exe $base 32 30
$env:OMP_NUM_THREADS = '32'
./build/kmeans_paralelo.exe $base 32 30

TEMPOS
Uma execucao por configuracao em 30/11/2026, na mesma maquina:
AMD Ryzen 5 5500, 6 nucleos e 12 processadores logicos.
Ubuntu 26.04 LTS no WSL2 (kernel 6.18.33.1-microsoft-standard-WSL2).
GCC 15.2.0, -O3 -std=c11 -Wall -Wextra; -fopenmp apenas no paralelo.
Base em /mnt/c/Users/Rafael/Documents/GitHub/K-Means paralelo/Database/:
ethylene_CO.txt completo, 4.208.261 pontos, K=32, semente 42.
Sensores padronizados, limite de 30 iteracoes, tolerancia 0.0001.
Todas as execucoes atingiram o limite; nao houve convergencia.

Versao       Threads   K-means (s)   Total real (s)   Speedup real   Speedup k-means
Sequencial     1      24.721413        57.366509      1.000x         1.000x
OpenMP         1      25.169311        57.700547      0.994x         0.982x
OpenMP         2      12.894710        45.442433      1.262x         1.917x
OpenMP         4       7.278949        39.760901      1.443x         3.396x
OpenMP         8       4.645916        37.051594      1.548x         5.321x
OpenMP        16       4.291753        36.873170      1.556x         5.760x
OpenMP        32       3.989375        36.449459      1.574x         6.197x

Speedup real = tempo total real sequencial / tempo total real OpenMP.
Speedup k-means = tempo k-means sequencial / tempo k-means OpenMP.
A coluna K-means mostra apenas o tempo do algoritmo, para referencia.
O total real inclui tambem a leitura, a padronizacao e a liberacao da memoria.
As inercias das versoes foram equivalentes (diferenca relativa < 1e-12).

A leitura e a padronizacao permanecem sequenciais, limitando o speedup total.
O exemplo limita a 30 iteracoes; atingir esse limite nao significa convergir.