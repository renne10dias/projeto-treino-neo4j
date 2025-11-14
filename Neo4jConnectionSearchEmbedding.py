from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer


class Neo4jConnectionSearchEmbedding:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def search_similar(self, query_vector, k=5):
        with self.driver.session() as session:  #Tipo de consulta
            result = session.run(
                """
                CALL db.index.vector.queryNodes('embedding_index', $k, $query_vector)  
                YIELD node, score
                RETURN node.name AS name, score, node.vector AS vector
                ORDER BY score DESC
                """,
                k=k, query_vector=query_vector
            )
            return [(record["name"], record["score"], record["vector"]) for record in result]


# Conectar ao banco
conn = Neo4jConnectionSearchEmbedding("neo4j+s://b353b8bc.databases.neo4j.io", "neo4j", "yDNurJE_XNPiJkVfceyOAKAyiz3LA2hacTGFWw8mT3s")

# Gerar vetor de consulta com o modelo especificado
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')  #Posso buscar qualquer coisa
query_text = '''Quais são os exercicios que Alana faz?'''
query_vector = model.encode(query_text).tolist()

# Buscar vetores semelhantes
results = conn.search_similar(query_vector, k=5)
print("\nResultados da busca vetorial:")
print (results)
for name, score, vector in results:
    print(f"Nome: {name}, Vector: {vector}")
# Fechar conexão
conn.close()