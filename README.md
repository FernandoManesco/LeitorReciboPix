# Leitor de Recibo PIX com IA

Aplicativo que lê um comprovante de PIX a partir da imagem e devolve os dados organizados (valor, data, pagador, recebedor, chave, identificador), sem digitação.

Trabalho acadêmico — Fatec Rio Claro. Autor: Fernando José Manesco.

O objetivo principal do trabalho é **estudar e aplicar bibliotecas Python de IA pouco convencionais em um caso de uso prático**. A biblioteca em foco é o **Surya**, um toolkit de OCR e análise de documentos baseado em um modelo de visão e linguagem. As demais bibliotecas formam o aplicativo em volta dele.

![Tela do aplicativo](docs/tela_app.png)

## Como o aplicativo funciona

O processamento tem duas etapas, cada uma com a ferramenta mais adequada:

```
imagem do comprovante
        │
        ▼
  OCR (Surya ou Tesseract)      →  texto cru, sem estrutura
        │
        ▼
  LLM de texto (DeepSeek)       →  JSON com os campos do comprovante
        │
        ▼
  Interface (Streamlit)         →  comprovante e campos lado a lado
```

A separação é proposital. Um motor de OCR especializado erra menos dígitos do que um modelo de linguagem genérico olhando a imagem, e num comprovante financeiro um dígito trocado no valor ou no CPF invalida a leitura. Já o modelo de linguagem é bom na tarefa em que o OCR é fraco: entender um texto desorganizado e dizer qual trecho é o valor, qual é o pagador e qual é a chave.

## Bibliotecas utilizadas

| Biblioteca | Papel no projeto | Onde aparece |
|---|---|---|
| **Surya** (`surya-ocr`) | Motor de OCR principal, objeto de estudo do trabalho | `ocr_backend.py` |
| **Tesseract** + `pytesseract` | Motor de OCR de reserva (fallback) | `ocr_backend.py` |
| **Pillow** | Abertura e manipulação das imagens | `ocr_backend.py` |
| **OpenAI SDK** (`openai`) | Cliente da API do DeepSeek, que estrutura o texto | `extrair.py` |
| **Streamlit** | Interface web do aplicativo | `app.py` |

### 1. Surya — a biblioteca em foco

- Repositório: https://github.com/datalab-to/surya
- Instalação: `pip install surya-ocr`
- Licença: código em Apache 2.0; os pesos do modelo usam uma licença Open RAIL-M modificada, gratuita para pesquisa, uso pessoal e empresas com menos de US$ 5 milhões de faturamento ou investimento.

**O que é.** Surya é um toolkit de *document AI* mantido pela Datalab. A versão atual (2.5) é um único modelo de visão e linguagem (VLM) de cerca de 690 milhões de parâmetros, com arquitetura no estilo Qwen3.5, treinado em imagens de documentos. O mesmo modelo faz três tarefas:

- **OCR**: reconhecimento do texto em mais de 90 idiomas;
- **Análise de layout com ordem de leitura**: classifica cada bloco da página (texto, título, tabela, figura, formulário, cabeçalho, rodapé) e diz em que ordem devem ser lidos;
- **Reconhecimento de tabelas**: devolve a tabela em HTML, com células mescladas.

Há ainda um modelo menor e separado para detecção de linhas de texto, baseado em um Segformer com EfficientViT modificado.

**Por que é diferente de um OCR tradicional.** Um OCR clássico localiza caracteres e devolve uma sequência de linhas. O Surya devolve a página como uma lista de blocos, cada um com rótulo, conteúdo em HTML, coordenadas e confiança. Isso permite saber, por exemplo, que um trecho é uma tabela e não um parágrafo, o que é decisivo em documentos como holerites, certidões e notas fiscais.

**Resultados publicados pelos autores** (README do projeto, novembro de 2026):

| Medida | Resultado |
|---|---|
| OmniParseBench (texto, tabelas e layout) | 85,9 |
| olmOCR-bench | 83,7% |
| Benchmark interno multilíngue, português | 91,1% |
| Velocidade em GPU (1 × H100, 192 DPI) | 4,5 páginas por segundo |
| Velocidade em Apple Silicon (M4 Max, llama.cpp) | cerca de 0,19 página por segundo |

**Como é usado em Python:**

```python
from PIL import Image
from surya.inference import SuryaInferenceManager
from surya.recognition import RecognitionPredictor

manager = SuryaInferenceManager()            # sobe ou conecta no servidor de inferência
reconhecedor = RecognitionPredictor(manager)
paginas = reconhecedor([Image.open("comprovante.png")])

for bloco in paginas[0].blocks:              # blocos em ordem de leitura
    print(bloco.label, bloco.confidence, bloco.html)
```

**Requisito de infraestrutura.** O Surya 2.5 não roda apenas com `pip install`. O modelo é servido por um *backend* de inferência, que a biblioteca inicia sozinha no primeiro uso:

- `vllm`, para máquinas com GPU NVIDIA (via Docker);
- `llama.cpp` (`llama-server`), para CPU e Apple Silicon.

Em CPU o processamento leva dezenas de segundos por página, e por isso o aplicativo foi desenhado com um motor de reserva.

**Como o projeto usa o Surya.** A função `_ocr_surya` em `ocr_backend.py` chama o `RecognitionPredictor`, percorre os blocos na ordem de leitura e converte o HTML de cada bloco em texto puro, que segue para a etapa de estruturação.

### 2. Tesseract e pytesseract — o motor de reserva

- Tesseract: https://github.com/tesseract-ocr/tesseract (licença Apache 2.0)
- pytesseract: https://github.com/madmaze/pytesseract

**O que é.** O Tesseract é o motor de OCR de código aberto mais difundido. Nasceu na HP nos anos 1980, foi aberto em 2005 e teve o desenvolvimento patrocinado pelo Google por vários anos. Desde a versão 4, o reconhecimento é feito por uma rede neural LSTM que lê a linha de texto inteira, em vez de comparar caractere por caractere. Tem dados de idioma para mais de 100 línguas, incluindo português (`por`).

O `pytesseract` não é um OCR: é uma camada fina em Python que chama o executável do Tesseract instalado no sistema e devolve o resultado. A chamada usada no projeto é uma só:

```python
import pytesseract
from PIL import Image

texto = pytesseract.image_to_string(Image.open("comprovante.png"), lang="por")
```

**Por que está no projeto.** É leve, roda em qualquer notebook sem GPU e responde em menos de um segundo num comprovante. Serve de rede de segurança: se o backend do Surya não estiver disponível, o aplicativo continua funcionando.

### 3. Surya e Tesseract lado a lado

| | Surya 2.5 | Tesseract 5 |
|---|---|---|
| Tecnologia | Modelo de visão e linguagem (~690 M de parâmetros) | Rede LSTM por linha de texto |
| Saída | Blocos com rótulo, HTML, coordenadas e confiança | Texto corrido (ou caixas por palavra) |
| Layout e ordem de leitura | Sim, nativo | Limitado |
| Tabelas | Sim, em HTML | Não |
| Infraestrutura | Backend de inferência (vllm ou llama.cpp) | Um executável |
| Velocidade em CPU | Dezenas de segundos por página | Menos de um segundo por página |
| Melhor uso | Documentos complexos: tabelas, formulários, várias colunas | Documentos simples e bem impressos |

A linha "Velocidade em CPU" do Surya vem dos números publicados pelos autores; a do Tesseract foi observada nos testes deste projeto.

### 4. OpenAI SDK com a API do DeepSeek

- SDK: https://github.com/openai/openai-python
- API: https://api-docs.deepseek.com

A API do DeepSeek segue o mesmo formato da API da OpenAI, então o SDK oficial da OpenAI funciona apenas trocando o endereço base. O projeto usa o modelo de texto, não o de visão:

```python
from openai import OpenAI

client = OpenAI(api_key=chave, base_url="https://api.deepseek.com")
resposta = client.chat.completions.create(
    model="deepseek-chat",
    messages=[...],
    response_format={"type": "json_object"},   # garante JSON válido
    temperature=0,                             # sem criatividade: fidelidade ao texto
)
```

Dois parâmetros importam para a confiabilidade: `response_format` obriga a resposta a ser um JSON válido, e `temperature=0` reduz a variação entre execuções. O prompt instrui o modelo a copiar os valores exatamente como estão no texto e a devolver `null` quando o campo não existir, em vez de inventar.

### 5. Streamlit

- Site: https://streamlit.io (licença Apache 2.0)

Streamlit transforma um script Python em aplicativo web, sem HTML nem JavaScript. O script é reexecutado de cima a baixo a cada interação do usuário, e o que precisa sobreviver entre execuções fica em `st.session_state`. O projeto usa `file_uploader` para receber a imagem, `columns` para mostrar comprovante e campos lado a lado, `spinner` para indicar cada etapa e `download_button` para exportar o JSON.

### 6. Pillow

- Site: https://python-pillow.org

Biblioteca padrão de imagens em Python. Abre o arquivo enviado e o entrega no formato que os dois motores de OCR esperam.

## Estrutura do projeto

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Interface Streamlit |
| `ocr_backend.py` | Camada de OCR: Surya com fallback para Tesseract |
| `extrair.py` | Estruturação do texto com o DeepSeek |
| `Abrir_Leitor_PIX.bat` | Atalho para abrir o aplicativo no Windows |
| `comprovante_exemplo.png` | Comprovante fictício para demonstração |
| `requirements.txt` | Dependências Python |

A camada de OCR expõe uma única função, `ocr_texto(caminho, preferir)`, que devolve o texto e o nome do motor usado. O parâmetro `preferir` aceita `surya`, `tesseract` ou `auto`. No modo `auto`, o aplicativo tenta o Surya e, se ele falhar, usa o Tesseract e informa na tela qual motor foi usado.

## Como executar (Windows)

1. Instale o Tesseract pelo instalador em https://github.com/UB-Mannheim/tesseract/wiki, no caminho padrão, marcando o idioma Português.
2. Instale as dependências:
   ```
   python -m pip install -r requirements.txt
   ```
3. Crie uma chave em https://platform.deepseek.com.
4. Dê dois cliques em `Abrir_Leitor_PIX.bat`. Na primeira vez ele pede a chave do DeepSeek e a grava na variável de ambiente `DEEPSEEK_API_KEY` do usuário do Windows. A chave não fica em nenhum arquivo do projeto.

Sem o `.bat`, defina `DEEPSEEK_API_KEY` e rode `python -m streamlit run app.py`.

Para usar o motor Surya, instale também `surya-ocr` e o backend de inferência descrito no README do Surya, e escolha `surya` ou `auto` na barra lateral.

## Limitações e resultados observados

- **Motor testado.** Os testes deste projeto rodaram com o Tesseract, pelo fallback. O caminho do Surya está implementado conforme a documentação oficial, mas não foi executado no ambiente de teste, que não tinha o backend de inferência.
- **Erros de OCR.** No comprovante de exemplo, o Tesseract leu corretamente valor, data, nomes, CPF e CNPJ, mas perdeu o `@` da chave PIX e trocou um caractere do identificador da transação. Em uso financeiro, valor e documentos devem ser conferidos por uma regra independente (por exemplo, expressão regular sobre o texto cru) antes de confiar no resultado.
- **Formato de entrada.** O aplicativo aceita imagens PNG e JPG. Comprovantes em PDF precisam ser convertidos em imagem antes.
- **Privacidade.** O texto extraído do comprovante é enviado à API do DeepSeek. Comprovantes reais contêm dados pessoais, o que deve ser considerado antes de um uso em produção.

## Referências

- Surya: https://github.com/datalab-to/surya
- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- pytesseract: https://github.com/madmaze/pytesseract
- Streamlit: https://docs.streamlit.io
- DeepSeek API: https://api-docs.deepseek.com
- Pillow: https://pillow.readthedocs.io
