import os
import json
from google import genai
from neo4j import GraphDatabase
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Carrega as variáveis do .env
load_dotenv()

# -------------------------------
# 1. CONFIG - Gemini + Neo4j + Sentence Transformers
# -------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

client = genai.Client(api_key=GEMINI_API_KEY)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))


# Modelo de embeddings
embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")


# -------------------------------
# 2. Extrair entidades usando Gemini
# -------------------------------
SYSTEM_PROMPT = """
Você é um extrator de entidades especializado em treinos de academia.
Retorne SOMENTE JSON válido nesta estrutura:

{
  "pessoa": {
    "nome": "",
    "objetivo": "",
    "data_inicio": ""
  },
  "treinos": [
    {
      "treino_id": "",
      "detalhes": "",
      "exercicios": [
        {
          "nome": "",
          "grupos_musculares": [],
          "equipamentos": []
        }
      ]
    }
  ]
}
Sem comentários adicionais.
"""



def extract_entities(texto: str):

    global raw
    prompt = SYSTEM_PROMPT + "\n\nTexto do treino:\n" + texto

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        raw = response.text.strip()
    except Exception as e:
        print(f"Error generating content: {e}")

    # Limpar para pegar só o JSON
    json_start = raw.find("{")
    json_end = raw.rfind("}") + 1
    clean = raw[json_start:json_end]

    return json.loads(clean)


# -------------------------------
# 3. Gerar embedding com Sentence Transformers
# -------------------------------
def embed_text(texto: str):
    vector = embedding_model.encode(texto)
    return vector.tolist()  # Neo4j só aceita listas


# -------------------------------
# 4. Inserir no Neo4j
# -------------------------------
def insert_data_into_neo4j(data):
    with driver.session() as session:

        pessoa = data["pessoa"]
        treinos = data["treinos"]

        # Criar Pessoa
        session.run("""
            MERGE (p:Pessoa {nome: $nome})
            SET p.objetivo = $objetivo, p.data_inicio = $data_inicio
        """, pessoa)

        # Criar treinos e exercícios
        for treino in treinos:

            session.run("""
                MATCH (p:Pessoa {nome: $pessoa})
                MERGE (t:Treino {treino_id: $treino_id})
                SET t.detalhes = $detalhes
                MERGE (p)-[:REALIZOU]->(t)
            """, {
                "pessoa": pessoa["nome"],
                "treino_id": treino["treino_id"],
                "detalhes": treino["detalhes"]
            })

            for ex in treino["exercicios"]:

                emb = embed_text(ex["nome"])

                session.run("""
                    MATCH (t:Treino {treino_id: $treino_id})
                    MERGE (e:Exercicio {nome: $nome})
                    SET e.embedding = $embedding
                    MERGE (t)-[:CONTEM]->(e)
                """, {
                    "treino_id": treino["treino_id"],
                    "nome": ex["nome"],
                    "embedding": emb
                })

                # Grupos Musculares
                for gm in ex["grupos_musculares"]:
                    session.run("""
                        MERGE (m:GrupoMuscular {nome: $gm})
                        WITH m
                        MATCH (e:Exercicio {nome: $ex})
                        MERGE (e)-[:TRABALHA]->(m)
                    """, {"gm": gm, "ex": ex["nome"]})

                # Equipamentos
                for eq in ex["equipamentos"]:
                    session.run("""
                        MERGE (eqp:Equipamento {nome: $eq})
                        WITH eqp
                        MATCH (e:Exercicio {nome: $ex})
                        MERGE (e)-[:USA_EQUIPAMENTO]->(eqp)
                    """, {"eq": eq, "ex": ex["nome"]})

# -------------------------------
# 5. Processar todos os arquivos
# -------------------------------
def processar_todos_arquivos():
    pasta = "../prompts_txt"

    for arquivo in os.listdir(pasta):
        if arquivo.endswith(".txt"):
            caminho = os.path.join(pasta, arquivo)
            print(f"\n📄 Processando: {arquivo}")

            with open(caminho, "r", encoding="utf8") as f:
                conteudo = f.read()

            entidades = extract_entities(conteudo)
            insert_data_into_neo4j(entidades)

            print(f"✔ Inserido no Neo4j: {arquivo}")


if __name__ == "__main__":
    processar_todos_arquivos()




