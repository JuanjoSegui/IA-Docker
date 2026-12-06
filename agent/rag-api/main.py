from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
import os
import glob
import time
import uuid
from typing import Any, Dict, List

app = FastAPI(title="RAG API Proxy")

# CORS para OpenWebUI y otros clientes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuracion de endpoints internos
LLAMA_URL = f"http://llama:8000"
EMBED_URL = f"http://{os.environ.get('EMBED_HOST', 'embeddings')}:80"
RERANK_URL = f"http://{os.environ.get('RERANK_HOST', 'reranker')}:80"
QDRANT_URL = f"http://{os.environ.get('QDRANT_HOST', 'qdrant')}:6333"
REDIS_HOST = os.environ.get('REDIS_HOST', 'semantic-cache')
REDIS_PORT = int(os.environ.get('REDIS_PORT', 6379))
RAG_COLLECTION = os.environ.get("RAG_COLLECTION", "knowledge")
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "20"))        # candidatos que se piden a Qdrant
RERANK_TOP_N = int(os.environ.get("RERANK_TOP_N", "5"))   # los que se quedan tras el reranker
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "60"))

def openai_error(message: str, status: int = 400, code: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": code,
                "code": None,
            }
        },
    )


def normalize_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                continue

            block_type = block.get("type")
            if block_type in {"text", "input_text", "output_text"}:
                txt = block.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join([p for p in parts if p]).strip()

    return ""


def extract_last_user_message(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""

    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        return normalize_content_to_text(msg.get("content", ""))
    return ""


async def rerank(client: httpx.AsyncClient, query: str, candidatos: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Reordena los candidatos de Qdrant con el reranker (TEI /rerank) y se queda con los RERANK_TOP_N mejores.
    Si el reranker falla, devuelve los primeros de Qdrant tal cual."""
    if len(candidatos) <= 1:
        return candidatos
    try:
        r = await client.post(
            f"{RERANK_URL}/rerank",
            json={"query": query, "texts": [c["text"] for c in candidatos], "truncate": True},
        )
        r.raise_for_status()
        orden = sorted(r.json(), key=lambda x: x.get("score", 0), reverse=True)
        return [candidatos[x["index"]] for x in orden[:RERANK_TOP_N] if 0 <= x.get("index", -1) < len(candidatos)]
    except Exception:
        return candidatos[:RERANK_TOP_N]


async def build_rag_context(user_message: str) -> str:
    if not user_message.strip():
        return ""

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            embed_response = await client.post(
                f"{EMBED_URL}/embed",
                json={"inputs": user_message},
            )
            embed_response.raise_for_status()
            embed_data = embed_response.json()
            if not isinstance(embed_data, list) or not embed_data:
                return ""

            query_vector = embed_data[0]
            search_payload = {
                "vector": query_vector,
                "limit": RAG_TOP_K,
            }
            search_response = await client.post(
                f"{QDRANT_URL}/collections/{RAG_COLLECTION}/points/search",
                json=search_payload,
            )
            search_response.raise_for_status()
            search_data = search_response.json()
            search_result = search_data.get("result", [])
            if not isinstance(search_result, list):
                return ""

            candidatos: List[Dict[str, str]] = []
            for hit in search_result:
                if not isinstance(hit, dict):
                    continue
                payload = hit.get("payload", {})
                if not isinstance(payload, dict):
                    continue
                text = payload.get("text", "")
                if isinstance(text, str) and text.strip():
                    candidatos.append({"text": text, "source": str(payload.get("source", ""))})

            elegidos = await rerank(client, user_message, candidatos)
            return "\n\n".join(
                f"[Fuente: {os.path.basename(c['source']) or 'desconocida'}]\n{c['text']}" for c in elegidos
            )
    except Exception:
        # Si falla RAG, continuamos sin contexto para no romper clientes.
        return ""


def prepend_context_system_message(messages: Any, context: str) -> List[Dict[str, Any]]:
    final_messages: List[Dict[str, Any]] = []
    if isinstance(messages, list):
        final_messages = [m for m in messages if isinstance(m, dict)]

    if context.strip():
        system_prompt = (
            "Usa la siguiente informacion como contexto para responder de forma precisa.\n"
            "Cita entre corchetes la fuente de lo que uses. Si no alcanza, dilo claramente.\n\n"
            f"{context}\n"
        )
        final_messages.insert(0, {"role": "system", "content": system_prompt})

    return final_messages


async def proxy_chat(payload: Dict[str, Any], stream: bool):
    if stream:
        async def event_stream():
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST",
                    f"{LLAMA_URL}/v1/chat/completions",
                    json=payload,
                ) as upstream:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        upstream = await client.post(
            f"{LLAMA_URL}/v1/chat/completions",
            json=payload,
        )
        content_type = upstream.headers.get("content-type", "")
        if "application/json" in content_type:
            return JSONResponse(status_code=upstream.status_code, content=upstream.json())
        return Response(
            status_code=upstream.status_code,
            content=upstream.content,
            media_type=content_type or "application/octet-stream",
        )

# Endpoint requerido por OpenWebUI
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": os.environ.get("MODEL_NAME", "llama-server"),
                "object": "model",
                "owned_by": "local"
            }
        ]
    }

@app.post("/v1/chat/completions")
async def chat_completion(req: Request):
    try:
        payload = await req.json()
    except Exception:
        return openai_error("Request body must be valid JSON", status=400)

    if not isinstance(payload, dict):
        return openai_error("Request body must be a JSON object", status=400)

    messages = payload.get("messages")
    if not isinstance(messages, list):
        return openai_error("Field 'messages' is required and must be an array", status=400)

    stream = bool(payload.get("stream", False))
    user_message = extract_last_user_message(messages)
    context = await build_rag_context(user_message)
    payload["messages"] = prepend_context_system_message(messages, context)

    return await proxy_chat(payload, stream=stream)


def responses_input_to_messages(raw_input: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]

    messages: List[Dict[str, Any]] = []
    if isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, dict) and "role" in item and "content" in item:
                messages.append(item)
            elif isinstance(item, dict) and item.get("type") == "message":
                role = item.get("role", "user")
                content = item.get("content", "")
                messages.append({"role": role, "content": content})
            elif isinstance(item, str):
                messages.append({"role": "user", "content": item})
    return messages


def chat_to_responses_object(chat_json: Dict[str, Any], model: str) -> Dict[str, Any]:
    output_text = ""
    choices = chat_json.get("choices", [])
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message", {}) if isinstance(first, dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        output_text = normalize_content_to_text(content)

    created = int(time.time())
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created": created,
        "model": model,
        "status": "completed",
        "output": [
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": output_text}],
            }
        ],
        "output_text": output_text,
        "usage": chat_json.get("usage", {}),
    }


@app.post("/v1/responses")
async def responses(req: Request):
    try:
        payload = await req.json()
    except Exception:
        return openai_error("Request body must be valid JSON", status=400)

    if not isinstance(payload, dict):
        return openai_error("Request body must be a JSON object", status=400)

    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        return openai_error("Field 'model' is required", status=400)

    messages = responses_input_to_messages(payload.get("input", []))
    if not messages:
        instructions = payload.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            messages = [{"role": "user", "content": instructions}]

    if not messages:
        return openai_error("Field 'input' or 'instructions' must include content", status=400)

    chat_payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(payload.get("stream", False)),
    }

    passthrough_fields = [
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "tools",
        "tool_choice",
        "response_format",
    ]
    for field in passthrough_fields:
        if field in payload:
            chat_payload[field] = payload[field]

    if "max_output_tokens" in payload:
        chat_payload["max_tokens"] = payload["max_output_tokens"]
    elif "max_tokens" in payload:
        chat_payload["max_tokens"] = payload["max_tokens"]

    stream = bool(chat_payload["stream"])
    user_message = extract_last_user_message(chat_payload["messages"])
    context = await build_rag_context(user_message)
    chat_payload["messages"] = prepend_context_system_message(chat_payload["messages"], context)

    if stream:
        # Para streaming mantenemos formato chat-completions SSE, aceptado por muchos clientes OpenAI-like.
        return await proxy_chat(chat_payload, stream=True)

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        upstream = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=chat_payload)

    if upstream.status_code >= 400:
        content_type = upstream.headers.get("content-type", "")
        if "application/json" in content_type:
            return JSONResponse(status_code=upstream.status_code, content=upstream.json())
        return openai_error("Upstream model returned an error", status=502)

    try:
        chat_json = upstream.json()
    except Exception:
        return openai_error("Upstream model returned non-JSON response", status=502)

    return JSONResponse(chat_to_responses_object(chat_json, model=model))

# Healthcheck simple
@app.get("/health")
async def health():
    return {"status": "ok"}