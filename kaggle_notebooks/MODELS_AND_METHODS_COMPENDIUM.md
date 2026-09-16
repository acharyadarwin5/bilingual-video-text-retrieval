# Models, Encoders, Post-Encoder Layers & Methods Compendium

## 1. Architectural Taxonomy & Project Overview

This research benchmark evaluates bilingual Text-to-Video (T2V) and Video-to-Text (V2T) retrieval across English (EN) and Devanagari Nepali (NE). The investigation spans three primary foundation model families, along with exploratory prototypes:

1. **Model Family 1: Google SigLIP2 (`google/siglip2-so400m-patch14-384`)**
   - *Explored in Notebooks:* `03`, `04`, `05`, `10`
   - *Core Philosophy:* Massive vision-language pre-training with sigmoid pairwise loss. Tested across static poolings, a 96-configuration aggregation bake-off, Stage A trainable aggregation heads, and LoRA parameter-efficient fine-tuning.
2. **Model Family 2: CLIP4Clip + M-CLIP (`openai/clip-vit-base-patch32` + `M-CLIP/XLM-Roberta-Large-Vit-B-32`)**
   - *Explored in Notebooks:* `06` (prototype), `08` (projection layers), `09` (temporal mapper), `12` (end-to-end fine-tuning)
   - *Core Philosophy:* Temporal aggregation over frame embeddings coupled with cross-lingual projection. Uses M-CLIP to project 1024-dimensional multilingual XLM-RoBERTa Large representations directly into the 512-dimensional CLIP ViT-B/32 visual space.
3. **Model Family 3: X-CLIP with Cross-Frame Communication Transformer (`CFCT`)**
   - *Explored in Notebook:* `11`
   - *Core Philosophy:* Native spatio-temporal video modeling. Incorporates a Cross-Frame Communication Transformer that passes messages across time, trained with a dual-level objective combining video-level and frame-level contrastive alignment.

---

## 2. Encoders Specification (Vision & Text Backbones)

The following table provides a complete comparative breakdown of the visual and textual encoders deployed across all models in the repository:

| Specification | Model Family 1: SigLIP2 | Model Family 2: CLIP4Clip + M-CLIP | Model Family 3: X-CLIP (CFCT) | Prototype Family: DistilBERT / XLM-R Base |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Checkpoint** | `google/siglip2-so400m-patch14-384` | `openai/clip-vit-base-patch32` + `M-CLIP/XLM-Roberta-Large-Vit-B-32` | `openai/clip-vit-base-patch32` + `M-CLIP` | `distilbert-base-multilingual-cased` / `xlm-roberta-base` |
| **Vision Backbone** | Vision Transformer SO400M (`ViT-SO400M/14`) | Vision Transformer Base (`ViT-B/32`) | Vision Transformer Base (`ViT-B/32`) | Vision Transformer Base (`ViT-B/32`) |
| **Patch Size & Resolution** | $14 \times 14$ patches, $384 \times 384$ px input | $32 \times 32$ patches, $224 \times 224$ px input | $32 \times 32$ patches, $224 \times 224$ px input | $32 \times 32$ patches, $224 \times 224$ px input |
| **Vision Hidden Dim ($D_v$)**| **1152 dimensions** | **512 dimensions** | **512 dimensions** | **512 dimensions** |
| **Frame Sampling ($T$)** | 4 to 16 frames (typically 8 frames uniform) | 8 frames uniformly sampled | 8 frames uniformly sampled | 4 to 8 frames uniformly sampled |
| **Text Backbone (EN)** | Gemma Tokenizer + SigLIP2 Transformer | OpenAI CLIP Text Transformer | OpenAI CLIP Text Transformer / M-CLIP | DistilBERT / XLM-RoBERTa Base |
| **Text Backbone (NE)** | Gemma Tokenizer + SigLIP2 Transformer | M-CLIP (`xlm-roberta-large` + linear proj) | M-CLIP (`xlm-roberta-large` + linear proj) | DistilBERT / XLM-RoBERTa Base |
| **Text Hidden Dim ($D_t$)** | **1152 dimensions** | 1024 dim (M-CLIP) $\to$ **512 dim (projected)** | 1024 dim (M-CLIP) $\to$ **512 dim (projected)** | 768 dim $\to$ 512 dim (projected) |
| **Vocab Size & Tokenizer** | 256,000 tokens (Gemma SentencePiece) | 250,002 tokens (XLM-R SentencePiece) | 250,002 tokens (XLM-R SentencePiece) | 119,547 (DistilBERT WordPiece) |
| **Nepali Token Tax** | **High (2.02× inflation)** — Devanagari subword fragmentation | **Low (1.18× inflation)** — Native multilingual subword coverage | **Low (1.18× inflation)** — Native multilingual subword coverage | Moderate (1.45× inflation) |
| **Cross-Lingual Transfer** | Weak zero-shot (WebLI pre-training dominated by English/multimodal) | **Exceptional** (M-CLIP explicitly aligned to CLIP space via multilingual teacher) | **Exceptional** (M-CLIP text space aligned to multi-frame visual space) | Moderate (Untrained linear projection head) |

---

## 3. Post-Encoder & Temporal Aggregation Layers

Raw visual encoders produce a tensor of frame-level representations $\mathbf{X} \in \mathbb{R}^{B \times T \times D}$. To perform retrieval against sentence queries $\mathbf{Y} \in \mathbb{R}^{B \times D}$, specialized post-encoder layers aggregate temporal information.

```mermaid
flowchart TD
    subgraph Input Frames
        F["T Video Frames (B x T x 3 x H x W)"] --> V_ENC["Vision Encoder (ViT Backbone)"]
        V_ENC --> FEATS["Frame Feature Matrix (B x T x D)"]
    end

    subgraph Non-Parametric Aggregation
        FEATS --> M_MEAN["Mean Pooling: mean_t(f_t)"]
        FEATS --> M_MAX["Max Pooling: max_t(f_t)"]
        FEATS --> M_CEN["Center Frame: f_{T/2}"]
    end

    subgraph Trainable Temporal Heads
        FEATS --> H_ATTN["Learned Attention: Softmax(MLP(f_t)) * f_t"]
        FEATS --> H_CONV["Temporal Conv1D: Conv1d(k=3, s=1) + Pooling"]
        FEATS --> H_MHA["Cross-Frame MHA: MultiHeadAttention + [CLS]"]
        FEATS --> H_TRANS["Temporal Transformer: 2-4 Layers + PosEmbed"]
        FEATS --> H_CFCT["CFCT (X-CLIP): Message Passing Across Frames"]
    end

    subgraph Cross-Modal Decoders
        FEATS --> DEC_TIGHT["Tight Decoder: Cross-Attention(Q=Text, K=Frames, V=Frames)"]
    end

    M_MEAN --> OUT_V["Normalized Video Vector (B x D)"]
    M_MAX --> OUT_V
    M_CEN --> OUT_V
    H_ATTN --> OUT_V
    H_CONV --> OUT_V
    H_MHA --> OUT_V
    H_TRANS --> OUT_V
    H_CFCT --> OUT_V
    DEC_TIGHT --> OUT_V
```

### Comprehensive Specification Table of Post-Encoder Layers

| Aggregator / Head Name | Model Family | Type | Input $\to$ Output Shape | Parameter Count | Mathematical Formulation | Technical Description & Rationale | Notebook Implemented |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`mean` / `meanP`** | All Families | Non-Parametric | $(B, T, D) \to (B, D)$ | 0 | $\mathbf{v} = \text{L2-Norm}\left(\frac{1}{T}\sum_{t=1}^T \mathbf{f}_t\right)$ | Uniform average across all frame embeddings. Robust, smooth baseline without risk of overfitting. | `03`, `04`, `05`, `06`, `10`, `12` |
| **`center`** | SigLIP2 | Non-Parametric | $(B, T, D) \to (B, D)$ | 0 | $\mathbf{v} = \mathbf{f}_{\lfloor T/2 \rfloor}$ | Extracts the exact temporal midpoint frame. Highly efficient for static clips with minimal motion. | `04`, `05`, `10` |
| **`max`** | SigLIP2 | Non-Parametric | $(B, T, D) \to (B, D)$ | 0 | $\mathbf{v} = \text{L2-Norm}\left(\max_{t=1}^T \mathbf{f}_t\right)$ | Element-wise maximum across frames. Captures peak salient features/objects regardless of appearance time. | `04`, `05`, `10` |
| **`stride2`** | SigLIP2 | Non-Parametric | $(B, T, D) \to (B, D)$ | 0 | $\mathbf{v} = \text{mean}(\mathbf{f}_{0, 2, 4, \dots})$ | Subsamples alternating frames before averaging, reducing temporal redundancy. | `04` |
| **`keyframe_max`** | SigLIP2 | Non-Parametric | $(B, T, D) \to (B, D)$ | 0 | $\mathbf{v} = \arg\max_t \|\mathbf{f}_t - \bar{\mathbf{f}}\|_2$ | Identifies the keyframe with the largest feature deviation from the sequence mean. | `10` |
| **`attn` (Attention Pool)** | SigLIP2 | Parametric | $(B, T, D) \to (B, D)$ | ~295K ($D=1152$) | $a_t = \frac{\exp(\mathbf{w}^\top \tanh(\mathbf{W}\mathbf{f}_t + \mathbf{b}))}{\sum_j \exp(\dots)}; \mathbf{v} = \sum a_t \mathbf{f}_t$ | Two-layer MLP with tanh non-linearity predicting a scalar importance weight for each frame. | `05`, `10` |
| **`conv` (Temporal 1D Conv)** | SigLIP2 | Parametric | $(B, T, D) \to (B, D)$ | ~1.33M ($D=1152$) | $\mathbf{Y} = \text{GELU}(\text{Conv1D}_{k=3}(\mathbf{X}^\top)^\top); \mathbf{v} = \text{mean}_t(\mathbf{Y})$ | 1D temporal convolution capturing localized inter-frame transitions and motion gradients. | `05`, `10` |
| **`mha` (Multi-Head Attn)** | SigLIP2 | Parametric | $(B, T, D) \to (B, D)$ | ~10.6M ($D=1152$) | $\mathbf{Y} = \text{MHA}(\mathbf{X}, \mathbf{X}, \mathbf{X}) + \mathbf{X}; \mathbf{v} = \mathbf{Y}_{[\text{CLS}]}$ | Full multi-head self-attention (8 heads) across frames with prepended learnable `[CLS]` token. | `05`, `10` |
| **`trans` / `seqTransf`** | SigLIP2 / CLIP4Clip | Parametric | $(B, T, D) \to (B, D)$ | ~4.2M ($D=512$) | $\mathbf{Z}_0 = \mathbf{X} + \mathbf{E}_{\text{pos}}; \mathbf{Z}_L = \text{TransEnc}(\mathbf{Z}_0); \mathbf{v} = \text{mean}(\mathbf{Z}_L)$ | 2-layer Transformer Encoder with learned positional embeddings ($1 \times 32 \times D$) and GELU activations. | `05`, `07`, `12` |
| **`tight` (Cross-Attention)** | CLIP4Clip | Parametric | $(B, T, D), (B, D) \to (B, D)$ | ~4.2M ($D=512$) | $\mathbf{Q} = \mathbf{t}; \mathbf{K}, \mathbf{V} = \mathbf{X}; \mathbf{v} = \text{TransDec}(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ | Transformer Decoder cross-attention where the text query directly conditions frame pooling. | `12` |
| **`CFCT` (Message-Passing)** | X-CLIP | Parametric | $(B, T, D) \to (B, D)$ | ~3.1M ($D=512$) | $\mathbf{f}_t^{(l+1)} = \text{CFCT}(\mathbf{f}_t^{(l)}, \{\mathbf{f}_\tau^{(l)}\}_{\tau \neq t})$ | Cross-Frame Communication Transformer passing messages across frame tokens while preserving frame identity. | `11` |
| **`TemporalTransformer` (Mapper)** | M-CLIP | Parametric | $(B, T, 512) \to (B, 1024)$ | ~14.7M | $\mathbf{Z} = \text{TransEnc}_{L=4}(\mathbf{X}) \to \text{Linear}(512, 1024)$ | Maps OpenAI CLIP ViT-B/32 512-dim frame sequences directly into M-CLIP 1024-dim text space. | `09` |
| **`CLIP4CLIPSimple` (Proj)** | CLIP4Clip | Parametric | $(B, 512) \to (B, 512)$ | ~525K | $\mathbf{v} = \text{Linear}(\text{GELU}(\text{Linear}(\text{meanP}(\mathbf{X}))))$ | 2-layer MLP projection layers fine-tuning precomputed embeddings. | `08` |
| **`LoRA` (PEFT Adapters)** | SigLIP2 | Parametric | Adapter into $W_q, W_v$ | ~3.98M ($r=16$) | $W' = W + \frac{\alpha}{r}(B \cdot A), A \in \mathbb{R}^{r \times d}, B \in \mathbb{R}^{d \times r}$ | Low-rank adapter matrices injected into SigLIP2 visual & text attention projections. | `05`, `10` |

---

## 4. Cross-Lingual Fusion & Score Aggregation Strategies

To enable seamless retrieval across English and Nepali, the notebooks evaluated multiple fusion strategies:

| Strategy Tag | Operation Level | Mathematical Definition | Technical Purpose | Performance Characteristics |
| :--- | :--- | :--- | :--- | :--- |
| **`EN`** | Monolingual Query | $\mathbf{s} = \mathbf{v}^\top \mathbf{t}_{\text{en}}$ | Evaluates purely English retrieval fidelity. | Highest baseline accuracy in Western pre-trained backbones. |
| **`NE`** | Monolingual Query | $\mathbf{s} = \mathbf{v}^\top \mathbf{t}_{\text{ne}}$ | Evaluates low-resource Devanagari retrieval fidelity. | Subject to tokenizer tax in SigLIP2; on par with EN in M-CLIP. |
| **`BI-mean`** | Embedding-Level Fusion | $\mathbf{t}_{\text{bi}} = \text{L2-Norm}(\mathbf{t}_{\text{en}} + \mathbf{t}_{\text{ne}}); \mathbf{s} = \mathbf{v}^\top \mathbf{t}_{\text{bi}}$ | Merges both language semantics into a single query vector. | **Top-ranked T2V strategy in SigLIP2 Bake-Off (Rank 1, R@1 = 6.25%).** |
| **`BI-max`** | Score-Level Fusion | $\mathbf{s} = \max(\mathbf{v}^\top \mathbf{t}_{\text{en}}, \mathbf{v}^\top \mathbf{t}_{\text{ne}})$ | Independent similarity scores, taking the maximum confidence. | Excels when one translation is substantially more descriptive. |
| **`Bilingual InfoNCE`** | Multi-Task Loss Fusion | $\mathcal{L}_{\text{bi}} = \frac{1}{2}(\mathcal{L}_{\text{InfoNCE}}^{\text{EN}} + \mathcal{L}_{\text{InfoNCE}}^{\text{NE}})$ | Optimizes joint bilingual alignment during fine-tuning. | Prevents catastrophic forgetting of English while adapting to Nepali. |

---

## 5. Loss Functions & Optimization Objectives

```mermaid
flowchart LR
    subgraph Loss Formulations
        L1["Symmetric InfoNCE Loss<br/>0.5 * (CE(logits, y) + CE(logits^T, y))"]
        L2["Sigmoid Contrastive Loss<br/>BCEWithLogits(logits, 2*I - 1)"]
        L3["Dual Video+Frame Loss<br/>L_vid + 0.2 * L_frame"]
    end
    L1 --> OPT["AdamW + Warmup Cosine Decay + AMP FP16"]
    L2 --> OPT
    L3 --> OPT
```

1. **Symmetric InfoNCE Loss (Used in `05`, `08`, `11`, `12`):**
   $$\mathcal{L}_{\text{InfoNCE}} = \frac{1}{2}\left( -\frac{1}{B}\sum_{i=1}^B \log \frac{e^{\mathbf{t}_i^\top \mathbf{v}_i / \tau}}{\sum_j e^{\mathbf{t}_i^\top \mathbf{v}_j / \tau}} - \frac{1}{B}\sum_{i=1}^B \log \frac{e^{\mathbf{v}_i^\top \mathbf{t}_i / \tau}}{\sum_j e^{\mathbf{v}_i^\top \mathbf{t}_j / \tau}} \right)$$
   - Maximizes the mutual information between matching pairs within a batch while treating all other items as hard negatives.

2. **Pairwise Sigmoid Loss (Used in `03`, `04`, `05`, `10`):**
   $$\mathcal{L}_{\text{Sigmoid}} = -\frac{1}{B^2}\sum_{i=1}^B \sum_{j=1}^B \log \frac{1}{1 + e^{-y_{ij}(\mathbf{t}_i^\top \mathbf{v}_j \cdot e^{\sigma} + b)}}$$
   - Decoupled pairwise classification loss introduced by SigLIP, removing the softmax normalization across the entire batch.

3. **Dual-Level Spatio-Temporal Loss (Used in `11` X-CLIP):**
   $$\mathcal{L}_{\text{Total}} = \mathcal{L}_{\text{vid}}(\mathbf{v}, \mathbf{t}) + \lambda_{\text{frame}} \mathcal{L}_{\text{frame}}(\{\mathbf{f}_t\}, \mathbf{t}), \quad \lambda_{\text{frame}} = 0.2$$
   - Forces global video features to match sentences while simultaneously constraining individual frame tokens to remain grounded to the query.
