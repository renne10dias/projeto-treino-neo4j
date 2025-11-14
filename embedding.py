from sentence_transformers import SentenceTransformer
import numpy as np
import os

# Carregar o modelo de linguagem pré-treinado
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

# Diretório contendo os arquivos de texto
directory = 'prompts_txt'

# Criar diretório de saída se não existir
os.makedirs('embedding', exist_ok=True)

# Iterar sobre os arquivos no diretório
for filename in os.listdir(directory):
    if filename.endswith('.txt'):
        # Caminho completo do arquivo
        filepath = os.path.join(directory, filename)

        # Ler o conteúdo do arquivo
        with open(filepath, 'r', encoding='utf-8') as f:
            texto = f.read().strip()

        # Criação do embedding do texto
        embedding_texto = model.encode(texto)

        # Nome do arquivo de saída
        output_filename = f"embedding/{os.path.splitext(filename)[0]}_embedding.txt"

        # Gravar o embedding em um novo arquivo
        with open(output_filename, 'w', encoding='utf-8') as f_out:
            f_out.write(str(embedding_texto.tolist()) + '\n')