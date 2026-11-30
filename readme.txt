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
O tempo inclui inicializacao, iteracoes e avaliacao final; exclui leitura e
padronizacao. Usar os mesmos parametros para comparar as versoes.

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

COMPILAR NO WINDOWS (Developer PowerShell for Visual Studio, na raiz)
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
Uma execucao por configuracao, Ryzen 5 5500 (12 processadores
logicos), Windows 11 x64, MSVC 19.51.36260 /O2 /std:c11; /openmp no paralelo.
Base ethylene_CO.txt completa: 4.208.261 pontos, K=32, limite de 30 iteracoes.
Todas as execucoes atingiram o limite; nao houve convergencia.

Versao        Threads   Tempo (s)    Speedup
Sequencial      1     34.748724    1.000x
OpenMP          1     34.715781    1.001x
OpenMP          2     17.607633    1.974x
OpenMP          4      9.752576    3.563x
OpenMP          8      6.526858    5.324x
OpenMP         16      6.385071    5.442x
OpenMP         32      6.090517    5.705x

Speedup = tempo sequencial / tempo OpenMP.
O exemplo limita a 30 iteracoes; atingir esse limite nao significa convergir.
Mais threads do que processadores logicos podem piorar o desempenho.
