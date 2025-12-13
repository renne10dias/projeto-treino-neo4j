import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

load_dotenv()

def validar_conexao_neo4j():
    print("\n🔍 Validando conexão com Neo4j...\n")

    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    # ----------------------------
    # 1. Validar se variáveis existem
    # ----------------------------
    if not uri or not user or not password:
        print("❌ Erro: Variáveis do .env não estão carregadas corretamente.")
        print("Verifique se o arquivo .env contém:")
        print("   NEO4J_URI=")
        print("   NEO4J_USER=")
        print("   NEO4J_PASSWORD=\n")
        return False

    print(f"📌 URI: {uri}")
    print(f"📌 USER: {user}")

    # ----------------------------
    # 2. Testar conexão
    # ----------------------------
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        print("⏳ Tentando conectar...")

        # Teste de leitura
        with driver.session() as session:
            result = session.run("RETURN 1 AS ok").single()
            print("✅ Teste de leitura OK:", result["ok"])

        # Teste de escrita
        with driver.session() as session:
            result = session.run("""
                MERGE (t:TesteValidacao {id: 1})
                RETURN t.id AS id
            """).single()
            print("📝 Teste de escrita OK, nó criado/confirmado:", result["id"])

        print("\n🎉 SUCESSO! Conexão com Neo4j funcionando corretamente.\n")
        return True

    except AuthError:
        print("❌ Erro de autenticação:")
        print("   → Usuário ou senha incorretos.")
        print("   → Verifique a senha no Neo4j Browser: http://localhost:7474")
        print("   → Ou redefina a senha no Neo4j Desktop.")
        return False

    except ServiceUnavailable:
        print("❌ Erro: Não foi possível conectar ao servidor Neo4j.")
        print("Possíveis causas:")
        print("   → O Neo4j não está rodando.")
        print("   → Porta 7687 não está aberta.")
        print("   → URI incorreta. Exemplos válidos:")
        print("       bolt://localhost:7687")
        print("       neo4j://localhost:7687")
        print("       neo4j+s://xxxx.databases.neo4j.io (AuraDB)")
        return False

    except Exception as e:
        print("❌ Erro inesperado:", str(e))
        return False


if __name__ == "__main__":
    validar_conexao_neo4j()
