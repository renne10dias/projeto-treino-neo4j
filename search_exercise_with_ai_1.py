from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from google import genai
import os

# Carrega as variáveis do .env
load_dotenv()

class Neo4jConnectionSearchExerciseWithAi:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def search_similar(self, query_vector, k=5):
        with self.driver.session() as session:
            result = session.run(
                """
                CALL db.index.vector.queryNodes('embedding_index', $k, $query_vector)
                YIELD node, score
                RETURN node.name AS name, node.vector AS vector, score
                ORDER BY score DESC
                """,
                k=k, query_vector=query_vector
            )
            return [(record["name"], record["vector"], record["score"]) for record in result]

def get_llm_response(prompt: str, model_name: str = "gemini-2.5-flash") -> str:
    api_key = os.getenv("GEMINI_API_KEY") or 'x'  # Fallback to placeholder
    if not api_key or api_key == 'x':
        print("Error: GEMINI_API_KEY environment variable not set or invalid.")
        return ""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name, contents=prompt
        )
        return response.text
    except Exception as e:
        print(f"Error generating content: {e}")
        return ""

# Helper function to convert results to text
def results_to_text(results):
    text_lines = []
    for i, (name, vector, score) in enumerate(results, 1):
        # Truncate vector for brevity in text output (e.g., show first 5 dimensions)
        vector_str = f"[{', '.join(f'{x:.4f}' for x in vector[:5])}, ...]" if vector else "[]"
        text = f"Resultado {i}: Exercício/Treino: {name}, Score de similaridade: {score:.4f}, Vetor: {vector_str}"
        text_lines.append(text)
    return "\n".join(text_lines)

# Helper function to create prompt
def create_prompt(query, results_text):
    return f"""
Você é um assistente de fitness especializado. Organize os seguintes resultados de uma busca vetorial em uma lista numerada concisa, voltada para exercícios ou treinos.
Para cada item, inclua:
- Nome do exercício/treino
- Score de similaridade
- Uma breve explicação de por que é relevante para a consulta '{query}', considerando tipo de treino (ex.: força, cardio, HIIT), intensidade ou benefícios.
- Use linguagem natural e direta, como se estivesse respondendo para um praticante na academia.
- Não invente dados — use apenas as informações retornadas pelo grafo.
- Ignore os dados do vetor nos resultados, pois eles são técnicos e não relevantes para a explicação.

Consulta do usuário: "{query}"
Resultados da busca:
{results_text}

Organize os resultados de forma clara e recomende treinos com base nas informações fornecidas.
"""

# Main execution
def main():
    # Conectar ao banco (replace with actual credentials)
    url = os.getenv("NEO4J_URL")
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    conn = Neo4jConnectionSearchExerciseWithAi(url, user, password)

    # Gerar vetor de consulta
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    query_text = "Exercício: Agachamento Livre"
    query_vector = model.encode(query_text).tolist()

    # Buscar vetores semelhantes
    results = conn.search_similar(query_vector, k=5)
    print("\nResultados da busca vetorial (brutos):")
    for name, vector, score in results:
        vector_str = f"[{', '.join(f'{x:.4f}' for x in vector[:5])}, ...]" if vector else "[]"
        print(f"Exercício/Treino: {name}, Score: {score}, Vetor: {vector_str}")

    # Convert results to text
    results_text = results_to_text(results)
    print("\nResultados convertidos para texto:")
    print(results_text)

    # Create prompt and get organized results from Gemini
    prompt = create_prompt(query_text, results_text)
    organized_results = get_llm_response(prompt, model_name="gemini-2.5-flash")

    print("\nResultados organizados pela IA generativa (Gemini):")
    print(organized_results)

    conn.close()

if __name__ == "__main__":
    main()