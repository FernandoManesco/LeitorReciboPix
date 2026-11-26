# -*- coding: utf-8 -*-
"""
Camada de estruturacao (texto cru -> JSON com os campos do comprovante).

Usa a API do DeepSeek (modelo de texto, OpenAI-compatible). Em producao, basta
trocar a base_url pelo IA Gateway interno, que ja encapsula o DeepSeek.
"""

import os
import json

from openai import OpenAI

DEEPSEEK_MODEL = "deepseek-chat"   # troque se a doc indicar outro nome (ex.: deepseek-v4-flash)

CAMPOS = [
    "valor", "data_hora", "pagador_nome", "pagador_documento",
    "recebedor_nome", "recebedor_documento", "chave_pix",
    "id_transacao", "instituicao",
]


def estrutura_com_deepseek(texto):
    """Recebe o texto cru do OCR e devolve um dict com os campos do PIX."""
    chave = os.environ.get("DEEPSEEK_API_KEY", "")
    if not chave:
        raise RuntimeError(
            "DEEPSEEK_API_KEY nao definida. Defina a variavel de ambiente antes "
            "de iniciar o app."
        )

    client = OpenAI(api_key=chave, base_url="https://api.deepseek.com")

    prompt = f"""Extraia os dados do comprovante PIX do texto abaixo.
Responda APENAS com um JSON com estas chaves: {", ".join(CAMPOS)}.
Use exatamente os valores do texto. Se um campo nao aparecer, use null.
NAO invente nem corrija valores.

TEXTO:
\"\"\"{texto}\"\"\"
"""

    resposta = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "Voce extrai dados de documentos e responde so com JSON valido."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(resposta.choices[0].message.content)
