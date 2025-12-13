const chat = document.getElementById("chat");
const mensagemInput = document.getElementById("mensagem");
const usuarioInput = document.getElementById("usuario");

const API_URL = "http://localhost:8000/chat"; // ajuste se necessário

function adicionarMensagem(texto, tipo) {
    const div = document.createElement("div");
    div.className = `msg ${tipo}`;
    div.innerText = texto;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
}

async function enviar() {
    const mensagem = mensagemInput.value.trim();
    if (!mensagem) return;

    const usuario = usuarioInput.value.trim();

    adicionarMensagem(mensagem, "user");
    mensagemInput.value = "";

    adicionarMensagem("⏳ Pensando no melhor treino...", "bot");

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                user: mensagem,
                usuario_nome: usuario || null,
                top_k: 5
            })
        });

        const data = await response.json();

        // Remove loading
        chat.lastChild.remove();

        adicionarMensagem(data.assistant_text, "bot");
    } catch (error) {
        chat.lastChild.remove();
        adicionarMensagem("❌ Erro ao conectar com o assistente.", "bot");
        console.error(error);
    }
}
