from neo4j import GraphDatabase
import os
import ast

class Neo4jConnectionCreateEmbedding:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_embedding_node(self, name, vector):
        with self.driver.session() as session:
            session.run(
                "CREATE (e:Embedding {name: $name, vector: $vector})",
                name=name, vector=vector
            )

    def find_all_embeddings(self):
        with self.driver.session() as session:
            result = session.run(
                "MATCH (e:Embedding) "
                "RETURN e.name AS name"
            )
            return [record["name"] for record in result]

    def create_vector_index(self, index_name, label, property_name, dimensions, similarity_function='cosine'):
        with self.driver.session() as session:
            session.run(
                f"""
                CREATE VECTOR INDEX {index_name} FOR (n:{label}) ON (n.{property_name})
                OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, `vector.similarity_function`: '{similarity_function}'}}}}
                """
            )


# Conectar ao banco
conn = Neo4jConnectionCreateEmbedding("neo4j+s://95c0c08f.databases.neo4j.io", "neo4j", "RdOesk35Wb3Ty8YxNrgoDJSkklh91U3scYiEcPkGmuQ")

# Criar índice vetorial (execute apenas uma vez)
conn.create_vector_index('embedding_index', 'Embedding', 'vector', 768)  # Corrigido para 768 dimensões (compatível com o modelo)

# Diretório contendo os arquivos de embedding
directory = 'embedding'

# Criar nós com embeddings
for filename in os.listdir(directory):
    if filename.endswith('_embedding.txt'):
        filepath = os.path.join(directory, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        vector = ast.literal_eval(content)
        name = os.path.splitext(filename)[0].replace('_embedding', '')
        conn.create_embedding_node(name, vector)

# Consultar todos os embeddings criados
embeddings = conn.find_all_embeddings()
print(f"Embeddings criados: {embeddings}")

# Fechar conexão
conn.close()