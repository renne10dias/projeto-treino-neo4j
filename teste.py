from transformers import AutoModel, AutoTokenizer

# Baixar o modelo e o tokenizador
model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
model = AutoModel.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Salvar localmente
model.save_pretrained("./paraphrase-multilingual-mpnet-base-v2")
tokenizer.save_pretrained("./paraphrase-multilingual-mpnet-base-v2")