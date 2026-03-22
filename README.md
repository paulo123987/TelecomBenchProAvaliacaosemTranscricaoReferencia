# 🎙️ TelecomBench Pro

**Framework de Avaliação Estratégica de ASR sem Transcrição de Referência**

> Avalie, compare e sintetize transcrições de dois fornecedores de ASR usando Inteligência Artificial, Aprendizado por Reforço e métricas reference-free — sem precisar de transcrição humana de referência.

---

## 🌟 Principais Funcionalidades

- **Métricas Reference-Free Avançadas:** Cálculo de *OrthoScore* (ortografia mapeada), *LexiconScore* (vocabulário telecom), *AgreementScore* (concordância entre fornecedores) e *LM Anomaly*.
- **Perplexidade Real (LM Neural):** Integração com o modelo GPT-2 (`pierreguillou/gpt2-small-portuguese`) via PyTorch/Transformers para mensurar a predizibilidade e fluência do texto (otimizado com truncamento em 256 tokens para inferência viável em CPU).
- **Motor REINFORCE (Policy Gradient):** Algoritmo clássico (Williams, 1992) implementado em NumPy puro para sintetizar a "Transcrição Ideal". Maximiza as recompensas iterativamente combinando as transcrições sem depender de LMs lentos no loop.
- **Sinalizador de Churn e Léxico Telecom:** Mapeamento de +70 padrões de erro comum e +80 termos específicos do setor, além de identificação de intenções críticas do cliente.
- **Perfis de Avaliação ESS:** Distribuição de pesos dinâmicos em métricas comparativas com base em benchmarks da indústria (Equilibrado, Conservador e Otimista).
- **Múltiplos Provedores LLM:** Suporte nativo a OpenAI (GPT-4o-mini), Groq (Llama-3.3-70B) e NVIDIA NIM (Llama-3.1-70B) com sistema inteligente de cache na sessão.
- **Dashboards Analytics:** Interface robusta no Streamlit contando com kpi-cards personalizados (HTML/CSS) e visualizações com Plotly e Scikit-Learn.

---

## 🚀 Setup do Ambiente

### Pré-requisitos
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) ou Anaconda instalado
- Python 3.11+

### 1. Criar e ativar ambiente

```bash
conda create --name transcricao python=3.11
conda activate transcricao
```

### 2. Instalar dependências base

A aplicação não utiliza LangChain, operando com integrações diretas e pacotes nativos de Data Science e Machine Learning. Instale as dependências executando:

```bash
pip install streamlit pandas numpy plotly scikit-learn
pip install openai groq transformers torch
```

### 3. Configurar API Keys

Copie o exemplo de secrets e preencha com suas chaves:

```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edite `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY  = "sk-..."        # [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)
GROQ_API_KEY    = "gsk_..."       # [https://console.groq.com/keys](https://console.groq.com/keys) (gratuito)
NVIDIA_API_KEY  = "nvapi-..."     # [https://integrate.api.nvidia.com](https://integrate.api.nvidia.com)
```

> ⚠️ **Nunca versione o arquivo `secrets.toml` no git.** Certifique-se de adicioná-lo ao `.gitignore`.

### 4. Iniciar o app

```bash
streamlit run app.py
```

Acesse em: **http://localhost:8501**

---

## 📐 Arquitetura do Motor RL

A síntese da transcrição ideal opera localmente em camadas de otimização:

```text
Fornecedor A (ruidoso) + Fornecedor B (mais ruidoso)
        ↓
[Camada 1] Concordância token-a-token → bypass direto onde A == B (reduz custo computacional)
        ↓
[Camada 2] Mapeamento no ERROR_MAP e LEXICON_TELECOM para definição do Vetor de Estado
        ↓
[Camada 3] Reward Function Escalar: OrthoScore (35%) + Agreement (50%) + Churn Signal (15%)
        ↓
[Épocas 1 → N] Atualização REINFORCE (Policy Gradient): θ += lr × advantage × Σ ∇log π
        ↓
★ TRANSCRICAO_IDEAL — Referência sintética gerada
```

---

## 🔐 Segurança

- Nunca versione `secrets.toml`.
- Os dados processados pelas APIs dos LLMs (OpenAI, Groq, NVIDIA) devem ser previamente anonimizados para cumprimento da LGPD, especialmente devido à extração do sinal de *Churn* que pode conter informações de cadastro (CPFs, Valores).
- Todo o processamento algorítmico do Motor RL e do LM Neural (GPT-2) ocorre de modo local na sua máquina, garantindo privacidade durante os laços de iteração.

---

## 📚 Referências de Implementação

- Fiscus (1997) NIST ROVER: Concordância entre sistemas como proxy de WER.
- Bengio et al. (2003): Perplexidade como estimador via cross-entropy loss.
- Williams (1992): Algoritmo REINFORCE clássico.
- ETSI/ITU-T P.563 / Gladia neWER (2024): Ponderação na identificação referencial de anomalias sem transcrição alvo.
```





