# ❄️ Automotive Air Conditioning Anomaly Detector (Edge AI, Arduino Nano 33 BLE Sense)

<details open>
<summary><b>🇺🇸 Read in English</b></summary>

Academic project developed for the **Special Topics I — Edge AI** course (Computer Engineering, UFSC). A TinyML predictive maintenance system deployed on the **Arduino Nano 33 BLE Sense** (ARM Cortex-M4F @ 64 MHz) to monitor automotive air conditioning in real time. Using **sensor fusion** (3-axis vibration + outlet air temperature) and **FFT spectral analysis**, the model classifies four mechanical operating states (`engine_off`, `engine_idle`, `fan_only`, `ac_on`) while a parallel **K-Means anomaly detection** block identifies thermal blockages and physical impacts completely on-device, with no cloud dependency.

🔗 **Public Edge Impulse Project:** [studio.edgeimpulse.com/public/1162010/latest](https://studio.edgeimpulse.com/public/1162010/latest)

### 📂 Project Structure

```
.
├── Air_Conditioning_Anomaly_Detector/
│   └── Air_Conditioning_Anomaly_Detector.ino   # Main Arduino inference firmware (sliding window, HTS221 throttling, anomaly alert & RGB LED)
├── images/
│   ├── hardware-setup.png                      # Arduino Nano 33 BLE Sense mounted on the vehicle's dashboard A/C vent
│   ├── impulse-design.png                      # Edge Impulse pipeline configuration (Time series → Spectral Analysis → NN + K-Means)
│   ├── feature-explorer.png                    # Spectral Feature Explorer cluster separation across the 4 training classes
│   ├── anomaly-explorer.png                    # K-Means Anomaly Explorer (32 clusters on vibration & temperature RMS axes)
│   └── model-testing.png                       # Quantized (int8) holdout test metrics & confusion matrix
├── .gitignore
└── README.md
```

> 💡 The firmware builds on Edge Impulse's sensor-fusion ingestion template (`eiSensors` wiring and sensor polling helpers), adding original embedded application logic: a **1-second sliding-window inference buffer**, **500 ms I2C polling throttling** for the `HTS221` temperature sensor, a **dual-stage classification + K-Means anomaly override (`score > 1.1`)**, and a **5-state onboard RGB LED indicator**. The full dataset, DSP pipeline, and trained models are hosted publicly on [Edge Impulse Studio](https://studio.edgeimpulse.com/public/1162010/latest).

### 🚀 How to Run

**1. Prerequisites**

- **Hardware:** Arduino Nano 33 BLE Sense (onboard `LSM9DS1` IMU, `HTS221` temperature/humidity sensor, and RGB LED).
- **IDE:** Arduino IDE with the **Arduino Mbed OS Nano Boards** core installed.
- **Sensor Libraries** (install via Arduino Library Manager):
  - `Arduino_LSM9DS1`
  - `Arduino_HTS221`
  - `Arduino_LPS22HB`
  - `Arduino_APDS9960`

**2. Download & Import the Edge Impulse Model Library**

The generated Edge Impulse SDK library (`Air_Conditioning_Anomaly_Detector_inferencing.h`) is kept out of Git to avoid committing thousands of generated SDK files. You can obtain the `.zip` archive in either of two ways:

- **Option A — Quick download (recommended, no Edge Impulse account required):** download the pre-built `Quantized (int8)` Arduino library `.zip` directly from the [GitHub Releases](https://github.com/Gabriel-Raulino/Automotive-Air-Conditioning-Anomaly-Detector-Edge-AI/releases/latest) page.
- **Option B — Rebuild or retrain from source:** open the public project on [Edge Impulse Studio](https://studio.edgeimpulse.com/public/1162010/latest), click **Clone this project**, go to **Deployment** → **Arduino library** (with **EON™ Compiler** and **Quantized (int8)** enabled), and click **Build**.

Once you have the `.zip` file, install it in the Arduino IDE via **Sketch → Include Library → Add .ZIP Library...**.

**3. Flash & Monitor**

1. Open `Air_Conditioning_Anomaly_Detector/Air_Conditioning_Anomaly_Detector.ino` in the Arduino IDE.
2. Select **Arduino Nano 33 BLE** as the target board and upload the sketch.
3. Open the **Serial Monitor** at **`115200` baud** to view live DSP/NN/Anomaly inference timings, raw accelerometer/temperature telemetry, class probabilities, and anomaly scores.
4. Observe the onboard **RGB LED** for real-time visual state feedback:

| Onboard RGB LED | Detected State | Condition |
|---|---|---|
| 🔵 **Blue** | `engine_off` | Engine turned off (baseline) |
| 🟡 **Yellow** | `engine_idle` | Engine running at idle, ventilation off |
| 🩵 **Cyan** | `fan_only` | Cabin blower fan on, A/C compressor off |
| 🟢 **Green** | `ac_on` | Air conditioning compressor engaged and cooling |
| 🔴 **Blinking Red (3×)** | `anomaly` | K-Means anomaly score `> 1.1` (thermal blockage or physical impact) |

### 🎮 How It Works

**Hardware Setup & Data Collection.** The Arduino Nano 33 BLE Sense is fixed directly onto the vehicle's center dashboard A/C vent so the `LSM9DS1` accelerometer captures mechanical vibrations (engine idle, blower motor, A/C compressor load, physical shocks) while the `HTS221` sensor tracks outlet airflow temperature.

<table>
<tr><td><img src="images/hardware-setup.png" alt="Arduino Nano 33 BLE Sense mounted on the car dashboard A/C vent"></td></tr>
<tr><td align="center"><i>Hardware deployment — Arduino Nano 33 BLE Sense mounted on the dashboard A/C vent, with the onboard green LED indicating normal <code>ac_on</code> operation.</i></td></tr>
</table>

A total of **20m 11s** of real-world data (**121 samples**, 10 s each) was collected at **100 Hz** with a **71% / 29%** train/test split:

| Class | Training Set | Test Set | Description |
|---|---|---|---|
| `ac_on` | 26 samples (`4m 20s`) | 10 samples (`1m 40s`) | Engine running with A/C compressor active |
| `engine_idle` | 31 samples (`5m 10s`) | 6 samples (`1m 00s`) | Engine idling, ventilation and A/C off |
| `engine_off` | 15 samples (`2m 30s`) | 6 samples (`1m 00s`) | Vehicle parked with engine off |
| `fan_only` | 14 samples (`2m 20s`) | 7 samples (`1m 10s`) | Blower fan running without A/C compressor |
| `anomaly` | — *(unsupervised)* | 6 samples (`1m 00s`) | Induced thermal obstructions and physical shocks |
| **Total** | **86 samples (`14m 21s`)** | **35 samples (`5m 50s`)** | **121 samples (`20m 11s`) @ 100 Hz** |

**TinyML Pipeline.** Although 12 onboard sensor axes were logged during acquisition, feature engineering focuses on the 4 axes physically tied to compressor vibration and cooling (`accX`, `accY`, `accZ`, `temperature`):

```
LSM9DS1 (accX, accY, accZ) + HTS221 (temperature) @ 100 Hz
    │
    ▼
[1] Windowing              → 2,000 ms window (200 ms stride in training / 1,000 ms sliding stride on-device)
    │
    ▼
[2] Spectral Analysis DSP  → FFT (length 16, log spectrum, overlapping frames, no filter/norm)
    │                        Generates 52 features (13 per axis: RMS, skewness, kurtosis,
    │                        spectral skewness/kurtosis, and 8 FFT power bands up to 53.12 Hz)
    ├────────────────────────────────────────────┐
    ▼                                            ▼
[3a] Neural Network Classifier               [3b] Anomaly Detection (K-Means)
     Input(52) → Dense(20) → Dense(10)            32 clusters trained on 4 RMS features
     → Output(4 classes)                          (accX RMS, accY RMS, accZ RMS, temperature RMS)
    │                                            │
    └─────────────► On-Device Decision ◄─────────┘  (if anomaly_score > 1.1 → Anomaly Alert)
                           │
                           ▼
               Onboard RGB LED + Serial Telemetry (115200 baud)
```

<table>
<tr><td><img src="images/impulse-design.png" alt="Edge Impulse pipeline design"></td></tr>
<tr><td align="center"><i>Impulse Design — 2,000 ms windowing at 100 Hz, 4-axis Spectral Analysis DSP, parallel Neural Network classifier, and K-Means anomaly detection block.</i></td></tr>
</table>

<table>
<tr><td><img src="images/feature-explorer.png" alt="Spectral Feature Explorer showing 4 separated clusters"></td></tr>
<tr><td align="center"><i>Spectral Feature Explorer — projection of the 3,526 training windows across the 4 operating states, showing clear cluster separation driven mainly by <code>accY/accX/accZ RMS</code> and spectral power bands.</i></td></tr>
</table>

<table>
<tr><td><img src="images/anomaly-explorer.png" alt="K-Means Anomaly Explorer with 32 clusters"></td></tr>
<tr><td align="center"><i>K-Means Anomaly Explorer — 32 clusters learned exclusively from normal operating states on the 4 RMS feature axes; samples falling far outside these regions produce high anomaly scores.</i></td></tr>
</table>

**Embedded Firmware Details (`Air_Conditioning_Anomaly_Detector.ino`):**

- **1-second sliding-window buffer:** on boot (`first_run`), the firmware fills the full 2,000 ms window. On every subsequent cycle, it shifts the buffer left and acquires only 1,000 ms of fresh samples (`frames_novos = 1000 / EI_CLASSIFIER_INTERVAL_MS`), delivering 1 Hz real-time updates instead of stalling for a full 2-second refill.
- **Non-blocking `HTS221` throttling (`poll_HTS`):** querying the I2C temperature/humidity sensor on every 10 ms tick would bottleneck the 100 Hz accelerometer sampling loop. `poll_HTS()` caches temperature reads every `500 ms`, matching the slow thermal dynamics of airflow while keeping IMU timing deterministic.
- **Parallel anomaly override:** after `run_classifier()`, the K-Means anomaly score is checked against an empirically tuned threshold (`result.anomaly > 1.1`). Any window exceeding this threshold immediately overrides the normal class indicator and blinks the red LED three times.

### 🧪 Model Performance & Testing

**On-Device Resource Footprint (Arduino Nano 33 BLE Sense — Cortex-M4F 64 MHz, EON™ Compiler):**

| Stage | Quantized (`int8`) Latency | `int8` Peak RAM | `int8` Flash | Unoptimized (`float32`) Latency | `float32` Peak RAM | `float32` Flash |
|---|---|---|---|---|---|---|
| Spectral Analysis (DSP) | `41 ms` | `~3.9 KB` | — | `41 ms` | `~3.9 KB` | — |
| Neural Network Classifier | `1 ms` | `1.4 KB` | `15.3 KB` | `2 ms` | `1.5 KB` | `15.7 KB` |
| **Total Impulse (DSP + NN)** | **`42 ms`** | **`3.9 KB`** *(1.5% of 256 KB)* | **`15.3 KB`** *(1.5% of 1 MB)* | **`43 ms`** | **`3.9 KB`** | **`15.7 KB`** |

**Validation vs. Holdout Test Performance (`Quantized int8`):**

Trained for 50 epochs (`lr = 0.0005`, batch size `128`, 20% validation split), the quantized `int8` classifier achieved **98.6% validation accuracy** (`loss = 0.04`, `AUC = 1.00`, weighted `F1 = 0.99`) — matching or slightly beating `float32` (`98.4%`) while using less latency and Flash. On the **35 unseen test samples** (including the 6 `anomaly` recordings), the combined pipeline reached **81.39% overall accuracy** (`AUC = 0.99`, weighted Precision `0.89`, Recall `0.88`, F1 `0.88`):

| Class | Validation Accuracy (`int8`) | Validation F1 | Holdout Test Accuracy (`int8`) | Holdout Test F1 |
|---|---|---|---|---|
| `ac_on` | `100.0%` | `1.00` | `97.3%` | `0.92` |
| `engine_idle` | `100.0%` | `1.00` | `99.6%` | `1.00` |
| `engine_off` | `99.2%` | `0.96` | `85.4%` | `0.92` |
| `fan_only` | `92.7%` | `0.96` | `42.5%` | `0.56` |
| `anomaly` *(K-Means)* | — *(not in train set)* | — | `78.0%` | `0.62` |
| **Overall** | **`98.6%`** | **`0.99`** | **`81.39%`** | **`0.88`** |

<table>
<tr><td><img src="images/model-testing.png" alt="Edge Impulse Model Testing results and confusion matrix for Quantized int8"></td></tr>
<tr><td align="center"><i>Holdout Model Testing (Quantized int8) — strong separation on <code>ac_on</code> (97.3%) and <code>engine_idle</code> (99.6%), while exposing K-Means sensitivity on <code>fan_only</code> test recordings.</i></td></tr>
</table>

**Error Analysis:**

- **Why `fan_only` dropped to `42.5%` on the test set:** `57.1%` of `fan_only` test windows were flagged as `anomaly` by K-Means. Because `fan_only` had the smallest training footprint (`2m 20s` vs. `5m 10s` for `engine_idle`) and the K-Means block uses raw `temperature RMS` (without normalization), ambient temperature drift between collection sessions pushed unseen `fan_only` samples outside the learned cluster radii. Tuning the on-device anomaly threshold to `1.1` in firmware helped mitigate these false alarms during live testing.
- **Why `anomaly` overlapped `21.5%` with `ac_on`:** the 6 `anomaly` test files are 10-second continuous recordings taken while the A/C was running, with a thermal obstruction or physical shock triggered mid-clip; naturally, 2-second sliding windows preceding or following the fault still exhibit normal `ac_on` signatures.

<!-- Live Demo Video: when editing this README on GitHub, drag & drop demonstração_edge_ai.mp4 here to embed a native video player -->

### ⚠️ Note

- The `.ino` sketch is preserved **verbatim** as flashed and demonstrated on the loaned Arduino Nano 33 BLE Sense hardware during the course.
- `while (!Serial);` inside `setup()` blocks boot until a USB Serial Monitor connects — convenient for tethered telemetry and live demonstration, but for standalone operation powered by a 12 V car USB charger, replace it with a short timeout (e.g., `millis() < 3000`) or remove it.
- Because all recordings came from a single vehicle under a narrow ambient temperature range, natural next steps include expanding `fan_only` data across wider ambient temperatures, normalizing thermal features (or using temperature delta `dT/dt` instead of absolute `temperature RMS`), and broadcasting alerts over BLE using the board's onboard nRF52840 radio.

---

**Developed by:** Gabriel Raulino Dal Pont

</details>

<details>
<summary><b>🇧🇷 Ler em Português (BR)</b></summary>

Trabalho final desenvolvido para a disciplina de **Tópicos Especiais I — IA na Borda** (Engenharia de Computação, UFSC). Um sistema de manutenção preditiva com TinyML embarcado no **Arduino Nano 33 BLE Sense** (ARM Cortex-M4F @ 64 MHz) para monitorar o ar-condicionado automotivo em tempo real. Combinando **fusão de sensores** (vibração em 3 eixos + temperatura do ar na saída do difusor) e **análise espectral por FFT**, o sistema classifica quatro estados mecânicos de operação (`engine_off`, `engine_idle`, `fan_only`, `ac_on`) enquanto um bloco paralelo de **detecção de anomalias (K-Means)** identifica obstruções térmicas e choques físicos diretamente na borda, sem depender de servidor ou nuvem.

🔗 **Projeto Público no Edge Impulse:** [studio.edgeimpulse.com/public/1162010/latest](https://studio.edgeimpulse.com/public/1162010/latest)

### 📂 Estrutura do Projeto

```
.
├── Air_Conditioning_Anomaly_Detector/
│   └── Air_Conditioning_Anomaly_Detector.ino   # Firmware principal de inferência (janela deslizante, cache no HTS221, alerta de anomalia e LED RGB)
├── images/
│   ├── hardware-setup.png                      # Foto real do Arduino Nano 33 BLE Sense montado no difusor de ar do carro
│   ├── impulse-design.png                      # Pipeline no Edge Impulse (Time series → Spectral Analysis → NN + K-Means)
│   ├── feature-explorer.png                    # Feature Explorer mostrando a separação das 4 classes de treino
│   ├── anomaly-explorer.png                    # Anomaly Explorer do K-Means (32 clusters nos eixos de RMS)
│   └── model-testing.png                       # Métricas e matriz de confusão do conjunto de teste (Quantized int8)
├── .gitignore
└── README.md
```

> 💡 O firmware parte do template de fusão de sensores do Edge Impulse (mapeamento `eiSensors` e rotinas de leitura) e implementa lógica própria para operação embarcada: **buffer de inferência com janela deslizante de 1 segundo**, **controle de frequência (cache de 500 ms) no sensor `HTS221`**, **decisão em dois estágios com limiar de anomalia (`score > 1.1`)** e **máquina de estados visual no LED RGB**. O dataset completo, o pipeline DSP e os modelos treinados estão disponíveis publicamente no [Edge Impulse Studio](https://studio.edgeimpulse.com/public/1162010/latest).

### 🚀 Como Executar

**1. Pré-requisitos**

- **Hardware:** Arduino Nano 33 BLE Sense (com IMU `LSM9DS1`, sensor de temperatura/umidade `HTS221` e LED RGB integrados).
- **IDE:** Arduino IDE com o pacote **Arduino Mbed OS Nano Boards** instalado.
- **Bibliotecas de sensores** (instaláveis pelo Gerenciador de Bibliotecas da Arduino IDE):
  - `Arduino_LSM9DS1`
  - `Arduino_HTS221`
  - `Arduino_LPS22HB`
  - `Arduino_APDS9960`

**2. Baixar e Importar a Biblioteca do Modelo (Edge Impulse)**

A biblioteca gerada pelo Edge Impulse (`Air_Conditioning_Anomaly_Detector_inferencing.h`) não é versionada diretamente no Git para evitar poluir o repositório com milhares de arquivos gerados do SDK. Você pode obter o arquivo `.zip` de duas formas:

- **Opção A — Download direto (recomendado, sem precisar de conta):** baixe o `.zip` pré-compilado (`Quantized int8`) diretamente na página de [Releases do GitHub](https://github.com/Gabriel-Raulino/Automotive-Air-Conditioning-Anomaly-Detector-Edge-AI/releases/latest).
- **Opção B — Gerar novamente ou retreinar:** acesse o projeto público no [Edge Impulse Studio](https://studio.edgeimpulse.com/public/1162010/latest), clique em **Clone this project**, vá em **Deployment** → **Arduino library** (com **EON™ Compiler** e **Quantized (int8)** ativados) e clique em **Build**.

Com o `.zip` baixado, instale na Arduino IDE em **Sketch → Incluir Biblioteca → Adicionar biblioteca .ZIP...**.

**3. Compilar, Gravar e Monitorar**

1. Abra `Air_Conditioning_Anomaly_Detector/Air_Conditioning_Anomaly_Detector.ino` na Arduino IDE.
2. Selecione a placa **Arduino Nano 33 BLE** e faça o upload.
3. Abra o **Monitor Serial** em **`115200` baud** para acompanhar em tempo real os tempos de DSP/Classificação/Anomalia, as leituras de aceleração/temperatura, as probabilidades por classe e o *anomaly score*.
4. Acompanhe o estado diretamente pelo **LED RGB** da placa:

| LED RGB da Placa | Estado Detectado | Condição |
|---|---|---|
| 🔵 **Azul** | `engine_off` | Motor desligado (linha de base) |
| 🟡 **Amarelo** | `engine_idle` | Motor em marcha lenta, ventilação desligada |
| 🩵 **Ciano** | `fan_only` | Apenas ventilação ligada, compressor do A/C desligado |
| 🟢 **Verde** | `ac_on` | Ar-condicionado ligado e refrigerando normalmente |
| 🔴 **Vermelho Piscante (3×)** | `anomaly` | *Anomaly score* do K-Means `> 1.1` (obstrução térmica ou choque físico) |

### 🎮 Como Funciona

**Montagem Física e Coleta de Dados.** O Arduino Nano 33 BLE Sense foi fixado diretamente sobre o difusor central de ar-condicionado do painel do veículo, permitindo que o acelerômetro `LSM9DS1` capture a assinatura mecânica de vibração (marcha lenta, ventoinha, acionamento do compressor, impactos) enquanto o sensor `HTS221` mede a temperatura do fluxo de ar.

<table>
<tr><td><img src="images/hardware-setup.png" alt="Arduino Nano 33 BLE Sense montado no difusor de ar-condicionado do carro"></td></tr>
<tr><td align="center"><i>Montagem no veículo — Arduino Nano 33 BLE Sense fixado no difusor do painel, com o LED verde aceso indicando operação normal em <code>ac_on</code>.</i></td></tr>
</table>

Ao todo foram coletados **20m 11s** de dados reais (**121 amostras** de 10 s cada) a **100 Hz**, com divisão **71% / 29%** entre treino e teste:

| Classe | Conjunto de Treino | Conjunto de Teste | Descrição |
|---|---|---|---|
| `ac_on` | 26 amostras (`4m 20s`) | 10 amostras (`1m 40s`) | Motor ligado com compressor do ar-condicionado ativo |
| `engine_idle` | 31 amostras (`5m 10s`) | 6 amostras (`1m 00s`) | Motor em marcha lenta, ventilação e A/C desligados |
| `engine_off` | 15 amostras (`2m 30s`) | 6 amostras (`1m 00s`) | Veículo parado com motor desligado |
| `fan_only` | 14 amostras (`2m 20s`) | 7 amostras (`1m 10s`) | Apenas ventilação ligada, sem compressor |
| `anomaly` | — *(não supervisionado)* | 6 amostras (`1m 00s`) | Obstruções térmicas e choques físicos provocados |
| **Total** | **86 amostras (`14m 21s`)** | **35 amostras (`5m 50s`)** | **121 amostras (`20m 11s`) @ 100 Hz** |

**Pipeline TinyML.** Embora todos os 12 eixos dos sensores tenham sido gravados na aquisição, o pipeline seleciona os 4 eixos diretamente ligados à vibração mecânica e ao resfriamento (`accX`, `accY`, `accZ`, `temperature`):

```
LSM9DS1 (accX, accY, accZ) + HTS221 (temperature) @ 100 Hz
    │
    ▼
[1] Janelamento            → Janela de 2.000 ms (stride de 200 ms no treino / 1.000 ms deslizante na placa)
    │
    ▼
[2] Spectral Analysis DSP  → FFT (tamanho 16, espectro logarítmico, sobreposição de quadros)
    │                        Extrai 52 features (13 por eixo: RMS, assimetria, curtose,
    │                        assimetria/curtose espectral e 8 bandas de potência até 53,12 Hz)
    ├────────────────────────────────────────────┐
    ▼                                            ▼
[3a] Classificador (Rede Neural)             [3b] Detecção de Anomalias (K-Means)
     Input(52) → Dense(20) → Dense(10)            32 clusters treinados sobre os 4 eixos RMS
     → Saída(4 classes)                           (accX RMS, accY RMS, accZ RMS, temperature RMS)
    │                                            │
    └─────────────► Lógica de Decisão ◄──────────┘  (se anomaly_score > 1.1 → Alerta de Anomalia)
                           │
                           ▼
               LED RGB Integrado + Telemetria Serial (115200 baud)
```

<table>
<tr><td><img src="images/impulse-design.png" alt="Configuração do Impulse no Edge Impulse"></td></tr>
<tr><td align="center"><i>Impulse Design — janelamento de 2.000 ms a 100 Hz, bloco DSP de Análise Espectral em 4 eixos, rede neural classificadora e bloco K-Means em paralelo.</i></td></tr>
</table>

<table>
<tr><td><img src="images/feature-explorer.png" alt="Feature Explorer mostrando separação das 4 classes"></td></tr>
<tr><td align="center"><i>Spectral Feature Explorer — projeção das 3.526 janelas de treino nas 4 classes, evidenciando boa separação guiada principalmente por <code>accY/accX/accZ RMS</code> e bandas espectrais.</i></td></tr>
</table>

<table>
<tr><td><img src="images/anomaly-explorer.png" alt="Anomaly Explorer do K-Means com 32 clusters"></td></tr>
<tr><td align="center"><i>K-Means Anomaly Explorer — 32 clusters ajustados exclusivamente sobre estados normais nos 4 eixos RMS; amostras distantes desses agrupamentos geram pontuações altas de anomalia.</i></td></tr>
</table>

**Detalhes de Engenharia no Firmware (`Air_Conditioning_Anomaly_Detector.ino`):**

- **Buffer com janela deslizante de 1 segundo:** na inicialização (`first_run`), o firmware preenche a janela completa de 2.000 ms. A partir da segunda leitura, desloca o buffer para a esquerda e coleta apenas 1.000 ms de amostras novas (`frames_novos = 1000 / EI_CLASSIFIER_INTERVAL_MS`), atualizando o diagnóstico a 1 Hz sem precisar recarregar 2 segundos do zero.
- **Cache de leitura do `HTS221` (`poll_HTS`):** consultar o sensor I2C de temperatura/umidade a cada tick de 10 ms derrubaria a taxa de amostragem de 100 Hz do acelerômetro. Por isso, `poll_HTS()` atualiza a temperatura a cada `500 ms` — compatível com a inércia térmica do fluxo de ar e preservando a cadência do IMU.
- **Sobreposição de anomalia em paralelo:** após `run_classifier()`, o *anomaly score* do K-Means é comparado ao limiar calibrado empiricamente (`result.anomaly > 1.1`). Quando ultrapassado, o alerta vermelho piscante (3×) sobrepõe o estado normal do classificador.

### 🧪 Resultados e Testes

**Consumo de Recursos na Placa (Arduino Nano 33 BLE Sense — Cortex-M4F 64 MHz, EON™ Compiler):**

| Etapa | Latência (`int8`) | Pico de RAM (`int8`) | Flash (`int8`) | Latência (`float32`) | Pico de RAM (`float32`) | Flash (`float32`) |
|---|---|---|---|---|---|---|
| Spectral Analysis (DSP) | `41 ms` | `~3,9 KB` | — | `41 ms` | `~3,9 KB` | — |
| Classificador (Rede Neural) | `1 ms` | `1,4 KB` | `15,3 KB` | `2 ms` | `1,5 KB` | `15,7 KB` |
| **Impulse Total (DSP + NN)** | **`42 ms`** | **`3,9 KB`** *(1,5% de 256 KB)* | **`15,3 KB`** *(1,5% de 1 MB)* | **`43 ms`** | **`3,9 KB`** | **`15,7 KB`** |

**Desempenho na Validação vs. Conjunto de Teste (`Quantized int8`):**

Treinado por 50 épocas (`lr = 0.0005`, batch size `128`, 20% validação), o classificador quantizado `int8` atingiu **98,6% de acurácia na validação** (`loss = 0.04`, `AUC = 1.00`, F1 ponderado `0.99`), superando ligeiramente o modelo `float32` (`98,4%`) com menor latência e Flash. Nas **35 gravações inéditas de teste** (incluindo as 6 amostras de `anomaly`), o pipeline combinado atingiu **81,39% de acurácia global** (`AUC = 0.99`, Precisão ponderada `0.89`, Recall `0.88`, F1 `0.88`):

| Classe | Acurácia Validação (`int8`) | F1 Validação | Acurácia Teste (`int8`) | F1 Teste |
|---|---|---|---|---|
| `ac_on` | `100,0%` | `1,00` | `97,3%` | `0,92` |
| `engine_idle` | `100,0%` | `1,00` | `99,6%` | `1,00` |
| `engine_off` | `99,2%` | `0,96` | `85,4%` | `0,92` |
| `fan_only` | `92,7%` | `0,96` | `42,5%` | `0,56` |
| `anomaly` *(K-Means)* | — *(fora do treino)* | — | `78,0%` | `0,62` |
| **Global** | **`98,6%`** | **`0,99`** | **`81,39%`** | **`0,88`** |

<table>
<tr><td><img src="images/model-testing.png" alt="Resultados do Model Testing e matriz de confusão em Quantized int8"></td></tr>
<tr><td align="center"><i>Model Testing (Quantized int8) — excelente desempenho em <code>ac_on</code> (97,3%) e <code>engine_idle</code> (99,6%), evidenciando a sensibilidade do K-Means nos testes de <code>fan_only</code>.</i></td></tr>
</table>

**Análise de Erros:**

- **Por que `fan_only` caiu para `42,5%` no teste:** `57,1%` das janelas de teste de `fan_only` foram sinalizadas como `anomaly` pelo K-Means. Como `fan_only` teve o menor volume de treino (`2m 20s`, contra `5m 10s` de `engine_idle`) e o K-Means utiliza `temperature RMS` bruto (sem normalização), variações na temperatura ambiente entre sessões de coleta deslocaram amostras de `fan_only` para fora do raio dos clusters normais — motivo pelo qual o limiar em firmware foi ajustado para `1.1` nos testes ao vivo.
- **Por que `anomaly` teve `21,5%` classificados como `ac_on`:** as 6 amostras de teste de anomalia são gravações contínuas de 10 s com o ar-condicionado ligado onde a obstrução térmica ou o impacto ocorre no meio do trecho; naturalmente, as janelas deslizantes de 2 s antes ou depois do evento ainda representam comportamento normal de `ac_on`.

<!-- Vídeo de Demonstração: ao editar este README no GitHub, arraste e solte demonstração_edge_ai.mp4 aqui para embutir o player nativo -->

### ⚠️ Observação

- O arquivo `.ino` foi mantido **exatamente como testado e demonstrado** no Arduino Nano 33 BLE Sense utilizado durante a disciplina.
- A linha `while (!Serial);` no `setup()` aguarda a conexão do Monitor Serial USB antes de iniciar — útil para telemetria e depuração no notebook, mas para operação autônoma alimentada direto na porta USB 12 V do carro, basta substituí-la por um timeout curto (ex.: `millis() < 3000`) ou removê-la.
- Como toda a coleta foi feita em um único veículo e em uma faixa estreita de temperatura ambiente, próximos passos naturais incluem ampliar as amostras de `fan_only` em diferentes condições climáticas, usar variação térmica (`dT/dt`) em vez de temperatura absoluta no K-Means e transmitir alertas via BLE aproveitando o rádio nRF52840 da placa.

---

**Desenvolvido por:** Gabriel Raulino Dal Pont

</details>
