# -*- coding: utf-8 -*-
"""
App de leitura de comprovante PIX com IA — entrega do trabalho da Fatec.

Pipeline: imagem do comprovante  ->  OCR (Surya / Tesseract)  ->  texto cru
                                 ->  DeepSeek estrutura em JSON  ->  campos

Rodar:
    cd leitor_pix_app
    python -m streamlit run app.py
"""

import os
import json
import hashlib
import tempfile

import streamlit as st

from ocr_backend import ocr_texto
from extrair import estrutura_com_deepseek, CAMPOS

PASTA = os.path.dirname(os.path.abspath(__file__))
EXEMPLO = os.path.join(PASTA, "comprovante_exemplo.png")

st.set_page_config(page_title="Leitor de PIX com IA", page_icon="🧾", layout="wide")

st.title("🧾 Leitor de comprovante PIX com IA")
st.caption("OCR (Surya/Tesseract) + DeepSeek — Fatec Rio Claro")


def mostra_imagem(conteudo, legenda):
    """Exibe a imagem ocupando a largura da coluna (compativel com versoes do Streamlit)."""
    try:
        st.image(conteudo, caption=legenda, width="stretch")
    except Exception:
        st.image(conteudo, caption=legenda, use_container_width=True)


with st.sidebar:
    st.header("Configuração")
    motor = st.radio(
        "Motor de OCR",
        options=["auto", "surya", "tesseract"],
        index=0,
        help="auto = tenta Surya e cai no Tesseract se o backend não estiver no ar.",
    )
    chave_ok = bool(os.environ.get("DEEPSEEK_API_KEY"))
    st.write("Chave DeepSeek:", "✅ configurada" if chave_ok else "❌ ausente")
    if not chave_ok:
        st.info("Defina DEEPSEEK_API_KEY antes de iniciar o app para a etapa de estruturação.")

st.markdown(
    "Faça o upload de um comprovante PIX (imagem **PNG/JPG**). O app lê o texto "
    "com OCR e usa o DeepSeek para organizar os campos."
)

arquivo = st.file_uploader("Comprovante PIX", type=["png", "jpg", "jpeg"])
usar_exemplo = st.checkbox("Usar o comprovante de exemplo", value=False)

# ---- de onde vem a imagem ----
conteudo, nome = None, None
if arquivo is not None:
    conteudo, nome = arquivo.getvalue(), arquivo.name
elif usar_exemplo and os.path.isfile(EXEMPLO):
    with open(EXEMPLO, "rb") as f:
        conteudo, nome = f.read(), "comprovante_exemplo.png"

if conteudo is not None:
    # resultado fica guardado por arquivo: trocar o comprovante limpa a leitura anterior
    assinatura = hashlib.md5(conteudo).hexdigest()
    if st.session_state.get("assinatura") != assinatura:
        st.session_state["assinatura"] = assinatura
        st.session_state.pop("resultado", None)

    col_img, col_dados = st.columns([3, 2], gap="large")

    # ---- comprovante sempre visivel, antes e depois da leitura ----
    with col_img:
        st.subheader("Comprovante")
        mostra_imagem(conteudo, nome)

    with col_dados:
        st.subheader("Campos extraídos")
        ler = st.button("🔍 Ler comprovante", type="primary")

        if ler:
            sufixo = os.path.splitext(nome)[1] or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=sufixo) as tmp:
                tmp.write(conteudo)
                caminho_tmp = tmp.name
            try:
                with st.spinner("Passo 1/2 — lendo o texto (OCR)..."):
                    texto, motor_usado = ocr_texto(caminho_tmp, preferir=motor)
                with st.spinner("Passo 2/2 — estruturando com DeepSeek..."):
                    dados = estrutura_com_deepseek(texto)
                st.session_state["resultado"] = {
                    "texto": texto, "motor": motor_usado, "dados": dados,
                }
            except Exception as e:
                st.session_state.pop("resultado", None)
                st.error(f"Falha na leitura: {e}")
            finally:
                try:
                    os.unlink(caminho_tmp)
                except OSError:
                    pass

        resultado = st.session_state.get("resultado")
        if resultado:
            st.success(f"Leitura concluída (OCR: {resultado['motor']})")
            for campo in CAMPOS:
                valor = resultado["dados"].get(campo)
                rotulo = campo.replace("_", " ").capitalize()
                st.write(f"**{rotulo}:** {valor if valor else '—'}")

            st.download_button(
                "⬇️ Baixar JSON",
                data=json.dumps(resultado["dados"], indent=2, ensure_ascii=False),
                file_name="comprovante_pix.json",
                mime="application/json",
            )
            with st.expander("Ver texto cru do OCR"):
                st.text(resultado["texto"] or "(vazio)")
        elif not ler:
            st.info("Clique em **Ler comprovante** para extrair os campos.")

st.divider()
st.caption(
    "Trabalho acadêmico — Fatec Rio Claro. Biblioteca em foco: Surya "
    "(github.com/datalab-to/surya). Tesseract entra como fallback para a demo não travar."
)
