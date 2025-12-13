import os
import json
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util
import numpy as np
from google import genai
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware

load_dotenv()

# ------------------------
# CONFIG
# ------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")

if not all([GEMINI_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    raise RuntimeError("Configure GEMINI_API_KEY, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env")

client = genai.Client(api_key=GEMINI_API_KEY)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
embedder = SentenceTransformer(EMBED_MODEL)

# ------------------------
# System prompt (Assistente de Academia)
# Keep concise but authoritative — you provided this earlier.
# ------------------------
SYSTEM_PROMPT = """
Você é um Assistente de Academia Especializado, capaz de:
- criar treinos personalizados,
- analisar treinos existentes do usuário,
- sugerir substituições de exercícios,
- recomendar progressão de cargas,
- responder dúvidas sobre movimentos, músculos e biomecânica,
- consultar um banco de conhecimento representado como um grafo Neo4j,
- usar embeddings para encontrar exercícios semelhantes.

Responda em linguagem natural, simples, direta e amigável.
Ao gerar a resposta, use primariamente as informações fornecidas em CONTEXT (abaixo).
Se precisar buscar dados, use o grafo e as buscas por embedding.

Formato de input que você receberá do sistema:
- QUERY: a pergunta do usuário
- CONTEXT: trechos relevantes do grafo (exercícios, treinos, equipamentos, scores de similaridade)

Não invente exercícios. Se faltar informação, diga claramente que não há dados suficientes e sugira alternativas práticas.
Sempre inclua:
- motivo das recomendações
- uma versão curta (1-2 frases)
- uma versão detalhada (passos, sugestões)
- uma recomendação final curta e motivacional
"""

# ------------------------
# FastAPI app + models
# ------------------------
app = FastAPI(title="Assistente de Academia - Virtual Trainer")
# Configuração do CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ajuste para as origens do seu frontend
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Inclui OPTIONS explicitamente
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    user: str
    usuario_nome: Optional[str] = None
    top_k: Optional[int] = 5

class ChatResponse(BaseModel):
    assistant_text: str
    context_used: dict

# ------------------------
# Helper: AcademiaGraph lightweight
# ------------------------
class AcademiaGraph:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def query(self, cypher, params=None):
        with self.driver.session() as session:
            result = session.run(cypher, params or {})
            return [dict(r) for r in result]

    def get_exercises_embeddings(self):
        cypher = "MATCH (e:Exercicio) RETURN e.nome AS nome, e.embedding AS embedding"
        return self.query(cypher)

    def get_user_treinos(self, usuario_nome):
        cypher = """
        MATCH (p:Pessoa {nome: $nome})-[:REALIZOU]->(t:Treino)
        OPTIONAL MATCH (t)-[:CONTEM]->(e:Exercicio)
        RETURN t.treino_id AS treino_id, COLLECT(DISTINCT e.nome) AS exercicios, t.detalhes AS detalhes
        """
        return self.query(cypher, {"nome": usuario_nome})

    def substitutos_por_grupo(self, exercicio_nome, limit=10):
        cypher = """
        MATCH (e:Exercicio {nome: $ex})-[:TRABALHA]->(m:GrupoMuscular)
        MATCH (alt:Exercicio)-[:TRABALHA]->(m)
        WHERE alt.nome <> $ex
        RETURN DISTINCT alt.nome AS nome LIMIT $limit
        """
        return [r["nome"] for r in self.query(cypher, {"ex": exercicio_nome, "limit": limit})]

acd = AcademiaGraph(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)

# ------------------------
# Embedding utilities
# ------------------------
def embed_text_tensor(text):
    return embedder.encode(text, convert_to_tensor=True)

def embed_text_list(text):
    return embedder.encode(text)

# ------------------------
# Build context: combine graph + embedding search
# ------------------------
def build_context_for_query(query: str, usuario_nome: Optional[str], top_k: int = 5):
    context = {"embedding_matches": [], "user_treninos": [], "substitutes": []}

    # 1) Embedding search: compute query vector and compare with existing exercise embeddings
    all_ex = acd.get_exercises_embeddings()
    if all_ex:
        q_vec = embed_text_tensor(query)
        scored = []
        for row in all_ex:
            emb = row.get("embedding")
            if not emb:
                continue
            emb_arr = np.array(emb, dtype=float)
            try:
                # convert stored embedding (list) to tensor similarity
                score = float(util.cos_sim(q_vec, emb_arr))
            except Exception:
                # fallback to numpy cosine
                score = float(np.dot(q_vec.cpu().numpy(), emb_arr) / (np.linalg.norm(q_vec.cpu().numpy()) * np.linalg.norm(emb_arr)))
            scored.append({"nome": row["nome"], "score": score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        top = scored[:top_k]
        context["embedding_matches"] = top

    # 2) Treinos do usuário (se informado)
    if usuario_nome:
        user_tr = acd.get_user_treinos(usuario_nome)
        context["user_treninos"] = user_tr

    # 3) If query mentions an exercise name explicitly (simple heuristic), get substitutes
    # naive: look for string between quotes or attempt to match known exercise names
    # try quoted exercise
    target_ex = None
    if '"' in query:
        try:
            target_ex = query.split('"')[1]
        except:
            target_ex = None

    # if not quoted, try first top embedding match as candidate
    if not target_ex and context["embedding_matches"]:
        target_ex = context["embedding_matches"][0]["nome"]

    if target_ex:
        subs = acd.substitutos_por_grupo(target_ex, limit=8)
        context["substitutes"] = subs

    return context

# ------------------------
# Call Gemini with system prompt + context
# ------------------------
def call_gemini_system(query: str, context_obj: dict):

    # Compose the user message including a compact CONTEXT block
    context_text = "CONTEXT:\n"
    # embedding matches
    if context_obj.get("embedding_matches"):
        context_text += "Top embedding matches:\n"
        for m in context_obj["embedding_matches"]:
            context_text += f"- {m['nome']} (score: {m['score']:.4f})\n"

    # user treinos
    if context_obj.get("user_treninos"):
        context_text += "User treinos:\n"
        for t in context_obj["user_treninos"]:
            exs = ", ".join(t.get("exercicios") or [])
            context_text += f"- {t['treino_id']}: {exs} (detalhes: {t.get('detalhes')})\n"

    # substitutes
    if context_obj.get("substitutes"):
        context_text += "Substitutes:\n"
        for s in context_obj["substitutes"][:10]:
            context_text += f"- {s}\n"

    # Build prompt: system prompt + user block
    system_prompt = SYSTEM_PROMPT
    user_block = f"QUERY: {query}\n\n{context_text}\n\nRESPONSE: Provide concise and detailed answer as requested."
    full_prompt = system_prompt + "\n\n" + user_block

    # call Gemini
    try:
        res = client.models.generate_content(
            model="gemini-2.5-flash", contents=full_prompt
        )

        return res.text
    except Exception as e:
        raise RuntimeError(f"Gemini error: {e}")

# ------------------------
# Endpoint
# ------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        # 1) Build context using graph + embeddings
        context_obj = build_context_for_query(req.user, req.usuario_nome, top_k=req.top_k)

        # 2) Call Gemini with system prompt and context
        assistant_text = call_gemini_system(req.user, context_obj)

        return ChatResponse(assistant_text=assistant_text, context_used=context_obj)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
