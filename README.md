# LSTM Stock Predictor API — Tech Challenge Fase 4

Projeto desenvolvido como entregável para o **Tech Challenge da Fase 4 (Postech - FIAP)** curso de Machine Learning. 
A aplicação consiste em uma API RESTful que realiza a inferência em tempo real para a previsão do preço de fechamento de ativos financeiros (com foco em `AAPL`), utilizando redes neurais profundas do tipo LSTM (*Long Short-Term Memory*).

---


## Aplicação disponibilizada também no Render
URL:  https://modelo-preditivo-lstm.onrender.com/docs

Atenção: por ser o plano free a máquina desliga por inatividade e demora para responder a primeira requisição

### Your free instance will spin down with inactivity, which can delay requests by 50 seconds or more.



## Diferenciais de Arquitetura & MLOps Implementados

Utilização de algumas tecnicas:

*   **Arquitetura Desacoplada:** O modelo foi exportado e é carregado exclusivamente através de sua matriz de pesos matemáticos (`.weights.h5`), injetados em uma estrutura de rede reconstruída nativamente na API. 
Isso elimina conflitos de serialização de objetos do Keras e garante compatibilidade futura.
*   **Monitoramento de Infraestrutura:** Middleware assíncrono injetado no ciclo de vida das requisições para cálculo de latência de rede (retornado no header HTTP `X-Response-Time-Seconds`) e rota para telemetria de consumo de hardware (CPU e RAM via `psutil`). Também é feito a persistência física de logs estruturados (`production_metrics.log`) mapeando carimbo de data/hora, rota acessada, tempo de resposta e os valores reais vs. preditos da IA para fins de auditoria de *Data Drift*.
*   **Resiliência de Ambiente (Docker UTF-8):** Tratamento nativo de codificação na inicialização do contêiner, garantindo que caracteres especiais e acentuações de logs não gerem quebras de decodificação entre diferentes sistemas operacionais (Windows/Linux).

---

## Estrutura do Repositório

```text
├── .github/              # Workflows 
├── models/               # Artefatos do Modelo de IA
│   ├── lstm_model.keras  # Exemplo do keras gerado
│   ├── lstm_model.weights.h5  # Matriz de pesos da LSTM
│   └── scaler.pkl             # Objeto de normalização dos dados
├── notebooks/            # Notebooks gerados para estudos
│   ├── treinamento_lstm.ipynb 
├── resources/            # Arquivo exemplo com valores para teste na rota custom
│   ├── values-predict-custom.json 
├── src/                  # Código-fonte da Aplicação
│   └── app.py            # API FastAPI com monitoramento e logs
├── logs/                 # Pasta de persistência de logs
│   └── .gitkeep          
├── Dockerfile            # Configuração de build
├── requirements.txt      # Dependências otimizadas (TensorFlow-CPU)
└── README.md             # Documentação do projeto
```

## Stack Tecnológica & Arquitetura do Sistema

*   **Linguagem Core:** Python 3.10+ 
*   **Engine de IA/ML:** `TensorFlow-CPU` + `Keras` (Execução otimizada de redes neurais profundas em ambientes de nuvem sem dependência de placas GPU caras).
*   **Framework Web:** `FastAPI` 
*   **Servidor ASGI:** `Uvicorn` (Servidor web focado em concorrência assíncrona).
*   **Provedor de Dados Históricos:** `yfinance` (Integração com a API do Yahoo Finance para ingestão de dados de mercado em tempo real).
*   **Tratamento de Dados & Vetorização:** `NumPy` e `pandas` (Manipulação eficiente de matrizes multidimensionais e séries temporais antes da inferência).
*   **Persistência de Pipeline:** `joblib` (Deserialização rápida e segura do objeto `MinMaxScaler` utilizado no pré-processamento).

---

# Como Executar o Projeto Localmente 

### 0. Clonar o Repositório e Acessar a Pasta

Execute o comando de clone e acesse o diretório criado:
```bash
git clone https://github.com/veronicarocha/modelo_preditivo_lstm
cd modelo_preditivo_lstm
```


## COM DOCKER

Se você possui o Docker instalado em sua máquina, 
não é necessário configurar o Python ou instalar as dependências localmente. 
Basta abrir o terminal na raiz do projeto clonado e executar:

### 1. Construir a imagem local:
O Docker vai ler o arquivo "Dockerfile", baixar o Linux, instalar o Python 3.10 e todas as dependências de IA estruturadas no projeto.
```bash
docker build --no-cache -t tech-challenge-fase4 .
```

### 2. Inicializar o contêiner:
Este comando liga a API e mapeia a porta 8000 do contêiner para a porta 8000 do seu próprio computador.

```bash
docker run -p 8000:8000 tech-challenge-fase4
```

### 3. Acessar a aplicação:
Abra o seu navegador e acesse a documentação interativa:
http://localhost:8000/docs



## SEM DOCKER

Caso queira clonar o projeto e rodá-lo localmente sem o Docker para fins de debug e desenvolvimento ágil, utilize o passo a passo abaixo:


### Pré requisito :
Ter o Python instalado (versão 3.10 ou superior) e siga as etapas abaixo no terminal:
Ter realizado o clone do projeto - passo 0

## 2. Criar e ativar o ambiente virtual (.venv)
O ambiente virtual garante que as bibliotecas do projeto fiquem isoladas e não entrem em conflito com outros programas da sua máquina.

* No Git Bash / VS Code Terminal (Bash):
```bash
python -m venv .venv
source .venv\Scripts\activate
```

No PowerShell
```bash
.venv\Scripts\Activate.ps1
```

No Prompt de Comando (CMD) clássico:
```bash
.venv\Scripts\activate.bat
```

## 3. Atualizar o gerenciador de pacotes e instalar as dependências
Com o ambiente virtual ativo (você verá o símbolo (.venv) no início da linha do terminal), instale os requisitos:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Inicializar o servidor da API
Agora, basta subir o servidor Uvicorn apontando para o arquivo principal da aplicação. 
O parâmetro --reload ativa o modo de desenvolvimento, atualizando a API automaticamente caso você faça qualquer alteração no código:

```bash
uvicorn src.app:app --reload
```

## 5. Validar e testar a aplicação

Assim que o terminal indicar que o servidor está rodando (geralmente na porta 8000), 
você pode abrir o navegador e acessar a interface interativa do Swagger para testar todos os endpoints:
```bash
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
```

# Arquitetura Geral

![Arquitetura Geral](resources/1.arquiteturaGeral.png)



# Arquitetura da Rede LSTM

![Arquitetura da rede LSTM](resources/2.arquiteturaLstm.png)


# Fluxo de Inferência

![Fluxo de Inferência](resources/3.fluxoInferencia.png)