# Semantic Video Retrieval in Nepali Language

Search video clips with a natural-language query in Nepali or English. Video clips and text queries are mapped into a shared embedding space using contrastive cross-modal models.

Official repository for the paper **“Semantic Video Retrieval in Nepali Language”**, accepted at RegICON 2026.

**Darwin Acharya, Shivram Saud, Sundeep Dawadi, Sunil Regmi**
Department of Artificial Intelligence, Kathmandu University, Nepal

[Demo](https://huggingface.co/spaces/darwinacharya/himaal-vrs) · [Videos and annotations](https://huggingface.co/datasets/darwinacharya/himaal-vrs-videos) · [Code](https://github.com/shivramsaud/bilingual-video-text-retrieval)

## Highlights

- A Nepali-domain video corpus of **17,118 clips**, of which **750** are annotated with English captions and their Nepali translations.
- A comparison of **CLIP4Clip**, **X-CLIP** and **SigLIP2** with multilingual text encoders, zero-shot and under three adaptation methods.
- A deployed retrieval system (**Himal VRS**) with bilingual search, relevance feedback and YouTube timestamp search.

## Dataset

### Search corpus

| Domain | Clips | Clip length |
|---|---:|---|
| Traditional Nepali culture (Deuda, Damaha, Teej, Gaura, Lakhe, Sherpa, Bhajan) | 8,445 | 5 s |
| Contemporary media (e.g. OSR Digital, Herne Katha) | 3,441 | 10 s |
| Sports (cricket, volleyball and others), after deduplication | 4,513 | 10 s |
| UN and NGO documentaries | 719 | 10 s |
| **Total** | **17,118** | |

### Annotated benchmark

- 750 randomly sampled clips: 369 sports, 293 contemporary media, 76 traditional, 12 documentary.
- English captions (20–30 words) written by Kathmandu University AI students, with a Cohen’s κ of 0.76 reported for annotator consistency.
- Nepali captions machine-translated with GPT-4. About 85% of a randomly checked 5% sample was rated good to excellent.
- 4,246 bilingual caption rows, split by video so no video appears in more than one split.

| Split | Videos | Caption rows |
|---|---:|---:|
| Train | 563 | 3,003 |
| Validation | 112 | 813 |
| Test | 75 | 430 |

## Models

| Family | Vision encoder | Text encoder |
|---|---|---|
| SigLIP2 (`google/siglip2-so400m-patch14-384`) | ViT-SO400M/14, 384 px | SigLIP2 text tower |
| CLIP4Clip | CLIP ViT-B/32 | XLM-RoBERTa Large (M-CLIP) |
| X-CLIP | CLIP ViT-B/32 | XLM-RoBERTa Large (M-CLIP) or mBERT |

All models sample eight frames per video.

| Method | What is trained |
|---|---|
| 1 | A linear projection layer only; backbones frozen |
| 2 | Projection layers and similarity module; backbones frozen |
| 3 | All parameters, end to end |

## Results

### Zero-shot, validation set (112 videos), text-to-video

| Model | Language | R@1 | R@5 | R@10 | MRR |
|---|---|---:|---:|---:|---:|
| M-CLIP | EN | 14.28 | 17.85 | 22.32 | 0.162 |
| SigLIP2 | EN | **27.68** | **42.86** | **54.46** | **0.364** |
| SigLIP2 | NE | 8.04 | 22.32 | 33.93 | 0.166 |
| CLIP4Clip-MeanP | EN | 16.83 | 31.59 | 40.95 | 0.237 |
| CLIP4Clip-MeanP | NE | 16.35 | 32.22 | 39.52 | 0.234 |
| X-CLIP | EN | 13.65 | 27.78 | 37.14 | 0.200 |
| X-CLIP | NE | 10.95 | 26.83 | 36.98 | 0.178 |

### Fine-tuned, test set (75 videos), text-to-video

| ID | Model | Method | EN R@1 | EN R@5 | NE R@1 | NE R@5 | NE R@10 | NE MRR |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| M1 | X-CLIP + mBERT | 1 | 4.00 | 9.33 | 2.67 | 8.00 | 12.00 | 0.054 |
| M2 | X-CLIP + XLM-R | 1 | 5.33 | 10.67 | 4.00 | 9.33 | 14.67 | 0.068 |
| M3 | CLIP4Clip + XLM-R | 1 | 1.33 | 6.67 | 1.33 | 5.33 | 14.67 | 0.067 |
| M4 | X-CLIP + mBERT | 2 | 20.00 | 40.00 | 14.67 | 33.33 | 46.67 | 0.232 |
| **M5** | **X-CLIP + XLM-R** | **2** | **22.67** | **45.33** | **17.33** | **38.67** | **52.00** | **0.279** |
| M6 | CLIP4Clip + XLM-R | 2 | 10.67 | 21.33 | 6.67 | 14.67 | 22.67 | 0.114 |
| M7 | X-CLIP + mBERT | 3 | 10.67 | 22.67 | 8.00 | 18.67 | 25.33 | 0.121 |
| M8 | X-CLIP + XLM-R | 3 | 12.00 | 25.33 | 9.33 | 20.00 | 28.00 | 0.142 |
| M9 | CLIP4Clip + XLM-R | 3 | 1.33 | 4.00 | 0.00 | 2.67 | 4.00 | 0.024 |

M9 was trained on Nepali captions only; M1–M8 were trained on both languages.

**Key findings**

- M5 (X-CLIP + XLM-R, Method 2) is the best fine-tuned configuration.
- XLM-RoBERTa outperformed mBERT in all three X-CLIP comparisons.
- With this little training data, end-to-end fine-tuning (Method 3) did worse than Method 2.
- SigLIP2 is the strongest zero-shot English retriever but drops sharply on Nepali.

> **Reading these numbers:** this is a pilot benchmark. Results come from a single run on a small test set, so small R@1 differences are not conclusive. Zero-shot and fine-tuned results use different splits and should not be compared directly.

## Demo application

Himal VRS uses M5 with a React and Tailwind CSS frontend and a FastAPI backend, with Gradio as a backup interface. It offers:

- Nepali and English text-to-video search (top 24 results) and video-to-text retrieval
- FAISS candidate search with attention-over-similarity (AOSM) re-ranking
- Rocchio relevance feedback through like and unlike buttons
- YouTube timestamp search

## Repository structure

```
analysis/            Data analysis and experiment notebooks and helper scripts
kaggle_notebooks/    Numbered experiments with their outputs
scripts/             Standalone CLIP4Clip and X-CLIP training scripts
dataset/             Caption files and dataset analysis outputs (no raw videos)
```

The repository also holds exploratory experiments whose splits and settings differ from the paper. The tables above are the paper’s reported results.

## Setup

```bash
git clone https://github.com/shivramsaud/bilingual-video-text-retrieval.git
cd bilingual-video-text-retrieval
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchvision transformers accelerate opencv-python pandas numpy scikit-learn tqdm
```

Download the videos from the [Hugging Face dataset](https://huggingface.co/datasets/darwinacharya/himaal-vrs-videos). Notebooks and scripts contain Kaggle or machine-specific paths, so update them before running. The paper’s experiments were run on Colab/Kaggle T4 GPUs.

## Limitations

- Only 750 clips are annotated, and the test set has 75 videos.
- Nepali captions are translations from English, not natively written queries.
- Eight sampled frames cannot capture complex temporal relations, counting or negation reliably.
- Evaluation galleries are far smaller than the 17,118-clip deployed corpus.

## Citation

```bibtex
@inproceedings{acharya2026nepalivideo,
  title     = {Semantic Video Retrieval in Nepali Language},
  author    = {Acharya, Darwin and Saud, Shivram and Dawadi, Sundeep and Regmi, Sunil},
  booktitle = {Proceedings of RegICON 2026},
  year      = {2026}
}
```

## License and data use

Code is released under the [MIT License](LICENSE). The video clips come from public online sources, are shared for **non-commercial research only**, and will be removed at the rights holder’s request. The MIT License does not cover them.

## Acknowledgments

We thank the Information and Language Processing Research Lab (ILPRL), Kathmandu University, for computing support, and the Department of Artificial Intelligence students who annotated the dataset.