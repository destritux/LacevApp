# LacevApp - Plant Electrophysiology Processor (v4.1)

O **LacevApp** e uma plataforma academica e de pesquisa cientifica para processamento e analise de sinais bioeletricos de plantas, desenvolvida no Laboratorio de Cognicao e Eletrofisiologia Vegetal (LACEV / PPGFV / UFPel). O software automatiza a filtragem de sinais eletrofisiologicos lentos, extrai caracteristicas temporais, nao-lineares e espectrais (Protocolo LACEV v1.0, bandas P0-P5), e gera dados estatisticos (OLS, PCA, Random Forest, Arvore de Decisao e Cluster Permutation Test) para visualizacao interativa.

---

## Instalacao Rapida no Windows (Para Usuarios - Sem Python)

Nao e necessario instalar Python, Git ou usar linha de comando:

1. Acesse a pagina da versao mais recente:
   **[Baixar LacevApp (Releases)](https://github.com/destritux/LacevApp/releases/latest)**
2. Na secao **Assets**, clique em **`LacevApp-Windows-x64.zip`** para fazer o download.
3. Clique com o botao direito no arquivo `.zip` baixado e selecione **Extrair Tudo...** (escolha uma pasta de sua preferencia, como Documentos ou Area de Trabalho).
4. Abra a pasta extraida e de duplo clique em **`LacevApp.exe`**.
5. Caso o Windows SmartScreen exiba o aviso *"O Windows protegeu o computador"* (comum em aplicativos cientificos sem certificado digital comercial), clique em **Mais informacoes** e depois em **Executar assim mesmo**.

> **Nota sobre GPU NVIDIA (CUDA) no Windows:** O pacote `LacevApp-Windows-x64.zip` funciona em qualquer computador Windows 64-bit usando aceleracao multi-core em CPU (Numba JIT). Para compilar localmente com suporte a GPU NVIDIA (CUDA), execute `build_windows.bat` em uma maquina Windows com placa NVIDIA.

---

## Instalacao Rapida no Linux

1. Baixe **`LacevApp-Linux-x64.tar.gz`** em **[Releases](https://github.com/destritux/LacevApp/releases/latest)**.
2. Extraia e execute:
   ```bash
   tar -xzf LacevApp-Linux-x64.tar.gz
   ./LacevApp/LacevApp
   ```

---

## Funcionalidades Cientificas e Tecnicas

### 1. Pre-processamento e Filtragem
* **Filtro Notch Dinamico**: Atenuacao de frequencias de rede eletrica comercial (50 Hz ou 60 Hz).
* **Filtro Passa-Banda Butterworth**: Ajustado dinamicamente a frequencia de Nyquist do equipamento de aquisicao.
* **Limpeza Anti-Aliasing para Espectro Vegetal**: Decimacao IIR zero-phase em estagios sobre o sinal com filtro Notch (preservando frequencias ultra-lentas ate `6e-5 Hz`).

### 2. Protocolo Espectral do Eletroma Vegetal LACEV v1.0 (Bandas P0-P5)
Substitui bandas legadas herdadas de EEG humano pelas seis bandas fisiologicas do eletroma vegetal:
* **`Bandpower_P0`** (`6.0e-5 - 0.0012 Hz`; 14 min - 4,6 h): Banda macro ultra-lenta.
* **`Bandpower_P1`** (`0.0012 - 0.008 Hz`; 2,1 - 14 min): Deriva hidraulica lenta e potenciais de variacao.
* **`Bandpower_P2`** (`0.008 - 0.040 Hz`; 25 s - 2,1 min): Nucleo de potenciais de variacao sistemicos.
* **`Bandpower_P3`** (`0.040 - 0.150 Hz`; 6,7 - 25 s): Nucleo de potenciais de acao / pico energetico primario.
* **`Bandpower_P4`** (`0.150 - 0.800 Hz`; 1,25 - 6,7 s): Bioeletricidade rapida / transicao do joelho espectral.
* **`Bandpower_P5`** (`0.800 - 3.500 Hz`; 0,29 - 1,25 s): Margem biologica superior livre do aliasing de 4,9 Hz.

### 3. Dinamica Nao-Linear e Normalizacao Intra-Planta
* **Normalizacao Z-Score por Baseline**: Media e desvio padrao calculados estritamente sobre o periodo basal definido pelo usuario, com regularizacao (`epsilon = 1e-8`).
* **Reconstrucao de Atrator**: Atraso de imersao (`tau`) via autocorrelacao FFT e dimensao de imersao (`m`) via False Nearest Neighbors (FNN).
* **Complexidade e Caos**: Approximate Entropy (`ApEn`), Sample Entropy (`SampleEntropy`), Detrended Fluctuation Analysis (`DFA`) e Expoentes de Lyapunov de Rosenstein (`Lyap_r`) e Eckmann (`Lyap_e`).

### 4. Aceleracao por Hardware (CUDA e CPU Multi-Core)
* Deteccao automatica de GPU NVIDIA via CuPy (`cuda_backend.py`) com alternancia direta na interface grafica.
* Fallback automatico e transparente para CPU multi-core com compilacao nativa Numba JIT (`nogil=True`).

### 5. Estatisticas, Machine Learning e Relatorio
* **Modelagem Linear (OLS)** pareada via `statsmodels` sobre os Z-Scores.
* **Cluster Permutation Test (CPT)** temporal acelerado em lote (1.000 permutacoes).
* **Analises Multivariadas**: PCA, correlacao de Pearson, Random Forest (importancia e acuracia pareada), matriz de confusao e arvore de decisao.
* Exportacao para `results/report_data.json`, compativel com o visualizador web [LACEVApp-stat](https://destritux.github.io/LACEVApp-stat/).

---

## Estrutura de Pastas Esperada

A pasta base selecionada em **Open Folder** deve conter uma subpasta `raw/` organizada por classe experimental:

```text
[Pasta do Experimento]/
└── raw/
    ├── Classe_Controle/
    │   └── Gravacao_01.csv
    └── Classe_Tratamento/
        └── Gravacao_02.csv
```

O processamento gera automaticamente:
* `filtered/`: Sinais filtrados.
* `features/`: Tabelas CSV individuais e agregadas (`df_<Classe>.csv`) com caracteristicas brutas e normalizadas (`_Z`).
* `graphics/`: Graficos longitudinais nos temas Claro e Escuro (escalas linear e logaritmica).
* `results/`: Resumos CSV, comparacoes OLS e `report_data.json`.

---

## Execucao a Partir do Codigo-Fonte (Desenvolvimento)

### Pre-requisitos
* Python 3.10 ou superior.

### 1. Clonar e configurar o ambiente
```bash
git clone https://github.com/destritux/LacevApp.git
cd LacevApp
python3 -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Para habilitar aceleracao GPU CUDA (opcional, requer placa NVIDIA):
```bash
pip install cupy-cuda12x nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cufft-cu12 nvidia-cublas-cu12 nvidia-curand-cu12
```

### 2. Executar o aplicativo
```bash
python3 main.py
```

### 3. Compilar executavel local
```bash
python3 build_exe.py
```
No Windows, e possivel tambem executar diretamente `build_windows.bat`.

---

## Licenca
Projeto de uso academico e cientifico desenvolvido no Laboratorio de Cognicao e Eletrofisiologia Vegetal (LACEV / UFPel). Consulte [LICENSE](LICENSE).
