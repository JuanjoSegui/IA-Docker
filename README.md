# RAG Agent Local AI Setup

A complete Docker-based RAG (Retrieval-Augmented Generation) agent powered by Qwen3-Coder and CUDA acceleration, with OpenWebUI frontend and semantic caching.

**Languages:** [English](#english) | [Español](#español)

---

<a name="english"></a>
## English

### 📋 Prerequisites

- **GPU Server**: NVIDIA GPU with at least 16GB VRAM (tested on Tesla P100)
- **Docker & Docker Compose**: Latest versions installed
- **NVIDIA Docker Runtime**: Configured for GPU access
- **Storage**: ~50GB free space (for models and data)

### 🚀 Quick Start

1. **Get the Qwen3-Coder model** (if not already downloaded):
   ```bash
   cd models/
   # Download the 80B model (Q4_K_M quantized, ~46GB)
   # You can use huggingface-cli or download manually
   huggingface-cli download Qwen/Qwen3-Coder-Next-80B-GGUF \
     Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00003-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00004-of-00004.gguf
   cd ..
   ```
   or https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF
   

2. **Configure environment**:
   ```bash
   cp .env.example .env
   ```

3. **Edit `.env` for your hardware** (important!):
   ```bash
   nano .env
   ```
   
   Key settings to adjust:
   - `GPU_LAYERS`: Set based on your GPU VRAM
     - 16GB GPU: use 20-25 layers
     - 24GB+ GPU: use 35-40 layers
     - Use `-1` for automatic fitting (may cause OOM)
   - `CTX_SIZE`: Reduce from 65536 to 4096 if memory is tight
   - `RAM_LIMIT`: Adjust based on server RAM

4. **Start the services**:
   ```bash
   docker-compose up -d --build
   ```

5. **Verify services are running**:
   ```bash
   docker-compose ps
   ```

6. **Access the web interface**:
   - **OpenWebUI**: `http://your-server-ip:3000`
   - **Llama Server API**: `http://your-server-ip:8001`

### 🏗️ Architecture

```
OpenWebUI (Port 3000)
    ↓
RAG API (Port 8003)
    ├─ Llama Server (Port 8001) - Model inference
    ├─ Embeddings (Port 8081) - Text embeddings
    ├─ Qdrant (Port 6333) - Vector DB
    ├─ Reranker (Port 8082) - Search ranking
    └─ Redis (Port 6379) - Semantic cache
```

### 📁 Project Structure

```
.
├── docker-compose.yml      # Service orchestration
├── .env.example           # Configuration template
├── .env                   # Actual configuration (not in git)
├── models/                # LLM model files (not in git)
├── rag-api/              # RAG proxy service
│   ├── main.py           # FastAPI RAG endpoint
│   └── Dockerfile        # Container definition
├── scripts/              # Utility scripts
│   ├── index_folder.py   # Index documents to Qdrant
│   ├── watcher.py        # Watch for new files
│   └── Dockerfile        # Script container
├── rag-data/             # Drop documents here for indexing
├── storage/              # Persisted vector database
└── openwebui/            # OpenWebUI data (not in git)
```

### 🔧 Managing Models

**List available models in the RAG API**:
```bash
curl http://your-server-ip:8003/v1/models
```

**Change the model** in `.env`:
```bash
MODEL_PATH=/models/another-model-00001-of-00004.gguf
docker-compose restart llama
```

### 📚 Adding Documents to RAG

1. **Place documents** in the `rag-data/` folder (PDF, DOCX, TXT, Markdown, code files)
2. **Auto-indexing** (the watcher will detect new files)
   OR manually index:
   ```bash
   docker-compose exec rag-watcher python index_folder.py /rag-data
   ```

### 🛠️ Troubleshooting

**Model fails to load (OOM)**:
- Reduce `GPU_LAYERS` in `.env` (try 15-20)
- Reduce `CTX_SIZE` to 2048 or 4096
- Check GPU memory: `nvidia-smi`

**Services not communicating**:
```bash
docker-compose logs llama      # Check Llama server logs
docker-compose logs rag-api    # Check RAG API logs
docker network inspect agent_default  # Check network
```

**Rebuild and restart**:
```bash
docker-compose down
docker-compose up -d --build
```

### 📖 API Endpoints

- **Models**: `GET /v1/models`
- **Chat**: `POST /v1/chat/completions` (OpenAI-compatible)
- **Responses**: `POST /v1/responses` (OpenAI-compatible)
- **Health**: `GET /health`

---

<a name="español"></a>
## Español

### 📋 Requisitos Previos

- **Servidor GPU**: GPU NVIDIA con al menos 16GB VRAM (probado en Tesla P100)
- **Docker y Docker Compose**: Versiones más recientes instaladas
- **NVIDIA Docker Runtime**: Configurado para acceso a GPU
- **Almacenamiento**: ~50GB de espacio libre (para modelos y datos)

### 🚀 Inicio Rápido

1. **Obtener el modelo Qwen3-Coder** (si aún no está descargado):
   ```bash
   cd models/
   # Descargar el modelo 80B (Q4_K_M cuantizado, ~46GB)
   huggingface-cli download Qwen/Qwen3-Coder-Next-80B-GGUF \
     Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00003-of-00004.gguf \
     Qwen3-Coder-Next-Q4_K_M-00004-of-00004.gguf
   cd ..
   ```
   o https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF
   

2. **Configurar el entorno**:
   ```bash
   cp .env.example .env
   ```

3. **Editar `.env` según tu hardware** (¡importante!):
   ```bash
   nano .env
   ```
   
   Configuraciones clave a ajustar:
   - `GPU_LAYERS`: Establecer según VRAM de tu GPU
     - GPU 16GB: usar 20-25 capas
     - GPU 24GB+: usar 35-40 capas
     - Usar `-1` para ajuste automático (puede causar OOM)
   - `CTX_SIZE`: Reducir de 65536 a 4096 si la memoria es limitada
   - `RAM_LIMIT`: Ajustar según RAM del servidor

4. **Iniciar los servicios**:
   ```bash
   docker-compose up -d --build
   ```

5. **Verificar que los servicios están corriendo**:
   ```bash
   docker-compose ps
   ```

6. **Acceder a la interfaz web**:
   - **OpenWebUI**: `http://ip-servidor:3000`
   - **API Llama Server**: `http://ip-servidor:8001`

### 🏗️ Arquitectura

```
OpenWebUI (Puerto 3000)
    ↓
RAG API (Puerto 8003)
    ├─ Llama Server (Puerto 8001) - Inferencia de modelo
    ├─ Embeddings (Puerto 8081) - Embeddings de texto
    ├─ Qdrant (Puerto 6333) - Base de datos vectorial
    ├─ Reranker (Puerto 8082) - Ranking de búsqueda
    └─ Redis (Puerto 6379) - Cache semántico
```

### 📁 Estructura del Proyecto

```
.
├── docker-compose.yml      # Orquestación de servicios
├── .env.example           # Plantilla de configuración
├── .env                   # Configuración actual (no en git)
├── models/                # Archivos de modelos LLM (no en git)
├── rag-api/              # Servicio proxy RAG
│   ├── main.py           # Endpoint RAG FastAPI
│   └── Dockerfile        # Definición del contenedor
├── scripts/              # Scripts de utilidad
│   ├── index_folder.py   # Indexar documentos a Qdrant
│   ├── watcher.py        # Vigilar nuevos archivos
│   └── Dockerfile        # Contenedor de scripts
├── rag-data/             # Coloca documentos aquí para indexación
├── storage/              # Base de datos vectorial persistida
└── openwebui/            # Datos de OpenWebUI (no en git)
```

### 🔧 Gestionar Modelos

**Listar modelos disponibles en RAG API**:
```bash
curl http://ip-servidor:8003/v1/models
```

**Cambiar el modelo** en `.env`:
```bash
MODEL_PATH=/models/otro-modelo-00001-of-00004.gguf
docker-compose restart llama
```

### 📚 Agregar Documentos al RAG

1. **Colocar documentos** en la carpeta `rag-data/` (PDF, DOCX, TXT, Markdown, archivos de código)
2. **Indexación automática** (el watcher detectará archivos nuevos)
   O indexar manualmente:
   ```bash
   docker-compose exec rag-watcher python index_folder.py /rag-data
   ```

### 🛠️ Solución de Problemas

**El modelo falla al cargar (OOM)**:
- Reducir `GPU_LAYERS` en `.env` (probar 15-20)
- Reducir `CTX_SIZE` a 2048 o 4096
- Verificar memoria GPU: `nvidia-smi`

**Los servicios no se comunican**:
```bash
docker-compose logs llama      # Ver logs del servidor Llama
docker-compose logs rag-api    # Ver logs de la RAG API
docker network inspect agent_default  # Ver la red
```

**Reconstruir y reiniciar**:
```bash
docker-compose down
docker-compose up -d --build
```

### 📖 Endpoints de API

- **Modelos**: `GET /v1/models`
- **Chat**: `POST /v1/chat/completions` (compatible con OpenAI)
- **Responses**: `POST /v1/responses` (compatible con OpenAI)
- **Health**: `GET /health`

---

## Qwen4-35B-A3B en una V100 (rama `qwen4-v100`)

Qwen4-35B-A3B es un MoE: 35B de parámetros en total y ~3B activos por token. Por eso corre bien en GPUs de servidor antiguas.

1. Descarga el modelo:
   ```bash
   huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q4_K_M*" --local-dir agent/models/
   ```
2. En `.env` (parte de `.env.example`):
   - `GPU_LAYERS=99` y `CPU_MOE`: 0 en una V100 de 32 GB. En 16 GB (V100 o P100), empieza en 20 y bájalo mientras no dé error de memoria. Los expertos que no caben se ejecutan en la CPU.
   - `EMBED_MODEL=BAAI/bge-m3` y `RERANK_MODEL=BAAI/bge-reranker-v2-m3`: multilingües, para documentos y preguntas en español.
   - `RAG_COLLECTION=knowledge_m3`: con un modelo de embeddings nuevo **hay que reindexar** (vuelve a dejar los documentos en `rag-data/`).
3. `docker compose up -d --build`

Novedades respecto a la versión de la P100:
- **El reranker se usa de verdad**: se piden `RAG_TOP_K` (20) fragmentos a Qdrant y el reranker se queda con los `RERANK_TOP_N` (5) mejores.
- Cada fragmento lleva su **fuente**, y el modelo la cita.
- El indexador y la API leen **la misma colección** (`RAG_COLLECTION`).
- llama-server arranca con `--jinja` (la plantilla de chat de Qwen4) y `--n-cpu-moe`.

---

## 📝 License

This project uses models and services from Hugging Face and Qwen. Respect their licenses.

## 🤝 Contributing

Contributions welcome! Please test thoroughly on your hardware before submitting changes.
