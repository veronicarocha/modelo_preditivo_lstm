from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import yfinance as yf
import numpy as np
import tensorflow as tf
import joblib
import os
import time
import psutil
import logging

# ==========================================
# 1. CONFIGURANDO LOGS
# ==========================================

os.makedirs("logs", exist_ok=True)
LOG_FILE = os.path.join("logs", "production_metrics.log")

if os.path.exists(LOG_FILE):
    os.remove(LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    encoding='utf-8'  # add por conta do Docker

)

logging.info("Inicializando o servidor da API Tech Challenge")

# ==========================================
# 2. INICIANDO A API
# ==========================================
app = FastAPI(
    title="LSTM Stock Predictor API - Tech Challenge F4",
    description="""
    ## API desenvolvida como entregável do Tech Challenge - Fase 4 (Postech - FIAP). 
    Este microsserviço realiza a inferência para previsão de fechamento de ativos financeiros
    Desenvolvido por: Veronica Rocha
    """,
    version="1.0.0"
)

MODEL_METADATA = {
    "modelo_algoritmo": "LSTM (Long Short-Term Memory)",
    "modelo_versao": "v1.0.0-fase4",
    "horizonte_previsao": "1 dia util a frente (D+1)",
    "janela_temporal_entrada": "60 dias historicos sequenciais"
}

def build_production_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.LSTM(units=50, return_sequences=True, input_shape=(60, 1)), #60 (Timesteps) seq 60 dias e 1 Feature (preço de fechamento)
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(units=50, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(units=1)
    ])
    return model

WEIGHTS_PATH = os.path.join("models", "lstm_model.weights.h5")
SCALER_PATH = os.path.join("models", "scaler.pkl")

try:
    model = build_production_model()
    model.load_weights(WEIGHTS_PATH)
    scaler = joblib.load(SCALER_PATH)
    logging.info("Pesos do modelo LSTM e Scaler carregados com sucesso.")
except Exception as e:
    logging.error(f"Falha ao carregar artefatos do modelo: {str(e)}")
    raise e

class PrecosCustomizadosInput(BaseModel):
    precos: List[float] = Field(..., example=[175.0] * 60)

# ==========================================
# 3. MIDDLEWARE (MONITORAMENTO)
# ==========================================
@app.middleware("http")
async def monitor_response_time(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    
    response.headers["X-Response-Time-Seconds"] = str(round(process_time, 4))
    logging.info(f"REQ | Rota: {request.url.path} | Metodo: {request.method} | Tempo Resposta: {process_time:.4f}s | Status: {response.status_code}")
    return response

# ==========================================
# 4. ROTAS DA API
# ==========================================

@app.get("/")
def home():
    return {"status": "Online", "mensagem": "API Ativa"}

@app.get("/predict/apple")
def predict_apple_automatic():
    try:
        df = yf.download("AAPL", period="3mo")
        recent_data = df[['Close']].astype(float).values[-60:]
        recent_data_scaled = scaler.transform(recent_data)
        X_input = np.reshape(recent_data_scaled, (1, 60, 1))
        
        prediction_scaled = model.predict(X_input, verbose=0)
        prediction_price = scaler.inverse_transform(prediction_scaled)
        
        real_last = float(recent_data[-1][0])
        pred_val = float(prediction_price[0][0])
        
        logging.info(f"ML_INFERENCE | Ativo: AAPL | Ultimo Real: {real_last:.2f} | Previsao: {pred_val:.2f}")
        
        return {
            "ativo": "AAPL (Apple Inc.)",
            "ultimo_fechamento_real": round(real_last, 2),
            "previsao_proximo_fechamento": round(pred_val, 2),
            "metadata": MODEL_METADATA
        }
    except Exception as e:
        logging.error(f"Erro na rota /predict/apple: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predict/ticker/{symbol}")
def predict_any_ticker(symbol: str):
    try:
        symbol_upper = symbol.upper()
        df = yf.download(symbol_upper, period="3mo")
        if df.empty or len(df) < 60:
            logging.warning(f"ML_INFERENCE_WARNING | Ticker {symbol_upper} com dados insuficientes.")
            raise HTTPException(status_code=400, detail="Dados insuficientes.")
            
        recent_data = df[['Close']].astype(float).values[-60:]
        recent_data_scaled = scaler.transform(recent_data)
        X_input = np.reshape(recent_data_scaled, (1, 60, 1))
        
        prediction_scaled = model.predict(X_input, verbose=0)
        prediction_price = scaler.inverse_transform(prediction_scaled)
        
        real_last = float(recent_data[-1][0])
        pred_val = float(prediction_price[0][0])
        
        logging.info(f"ML_INFERENCE | Ativo: {symbol_upper} | Ultimo Real: {real_last:.2f} | Previsao: {pred_val:.2f}")
        
        return {
            "ativo_consultado": symbol_upper,
            "ultimo_fechamento_real": round(real_last, 2),
            "previsao_proximo_fechamento": round(pred_val, 2),
            "nota_tecnica": "Aviso: Modelo treinado especificamente com padroes e escala da AAPL",
            "metadata": MODEL_METADATA
        }
    except Exception as e:
        logging.error(f"Erro na rota /predict/ticker/{symbol}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/custom")
def predict_custom_prices(input_data: PrecosCustomizadosInput):
    if len(input_data.precos) != 60:
        logging.warning("ML_INFERENCE_REJECTED | Lista com tamanho incorreto.")
        raise HTTPException(status_code=400, detail="Forneça exatamente 60 preços.")
    try:
        raw_prices = np.array(input_data.precos).reshape(-1, 1)
        scaled_prices = scaler.transform(raw_prices)
        X_input = np.reshape(scaled_prices, (1, 60, 1))
        
        prediction_scaled = model.predict(X_input, verbose=0)
        prediction_price = scaler.inverse_transform(prediction_scaled)
        
        pred_val = float(prediction_price[0][0])
        
        logging.info(f"ML_INFERENCE_CUSTOM | Primeiro Valor: {input_data.precos[0]:.2f} | Ultimo Valor: {input_data.precos[-1]:.2f} | Previsao: {pred_val:.2f}")
        
        return {
            "status": "Sucesso",
            "origem_dos_dados": "Enviados pelo usuario via POST",
            "ultimo_preco_enviado": round(float(input_data.precos[-1]), 2),
            "previsao_proximo_preco": round(pred_val, 2),
            "metadata": MODEL_METADATA
        }
    except Exception as e:
        logging.error(f"Erro na rota /predict/custom: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs")
def view_production_logs(lines: int = 20):
    """
    Retorna as ultimas linhas do arquivo de log fisico 
    """
    if not os.path.exists(LOG_FILE):
        return {"mensagem": "Nenhum registro de log encontrado ainda"}
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
            last_lines = all_lines[-lines:]
            cleaned_lines = [line.strip() for line in last_lines]
        return {
            "arquivo": "production_metrics.log",
            "total_linhas_exibidas": len(cleaned_lines),
            "registros": cleaned_lines
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao ler arquivo de log: {str(e)}")

@app.get("/metrics")
def get_system_metrics():
    cpu = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory().percent
    
    logging.info(f"INFRA_METRICS | CPU: {cpu}% | RAM: {ram}% | Disponivel: {round(psutil.virtual_memory().available / (1024 ** 3), 2)}GB")
    
    return {
        "utilizacao_cpu_percentual": cpu,
        "utilizacao_memoria_ram_percentual": ram,
        "modelo_status": "Pesos injetados com sucesso"
    }