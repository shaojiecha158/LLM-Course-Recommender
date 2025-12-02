# LLM-Powered Course Recommender System (Qwen2.5 + FAISS)

A hybrid recommendation system that leverages **Large Language Models (LLM)** for semantic understanding and **FAISS** for high-performance vector retrieval. It transforms course textual data into dense vectors to capture deep semantic relationships, enabling content-based recommendation that goes beyond simple keyword matching.

> **Status:** ✅ Active | **Core:** Qwen2.5-7B | **Search:** FAISS | **Task:** Semantic Recommendation

## 🚀 Key Features

* **LLM-Driven Embeddings**: Utilizes `Qwen2.5-7B-Instruct` to extract high-dimensional semantic vectors from course descriptions, prerequisites, and concepts.
* **Vector Database**: Implements **FAISS (Facebook AI Similarity Search)** with `IndexFlatIP` for efficient similarity search in high-dimensional space.
* **Hybrid Evaluation Pipeline**:
    * Includes standard metrics: **Precision**, **Recall**, **F1-Score**, and **NDCG**.
    * Uses Item-to-Item collaborative filtering logic to construct Ground Truth for evaluation.
* **Zero-Dependency Demo (Mock Mode)**: 
    * Automatically detects if the LLM is missing locally.
    * Falls back to a **Mock Mode** using random vectors, allowing the entire pipeline to be tested and verified without downloading the 15GB model.

## 📂 Project Structure

```text
LLM-Course-Recommender/
├── data/
│   └── sample/              # Sample dataset (JSONL format)
├── model/                   # Place your Qwen2.5 model files here
├── src/
│   ├── data_clean.py        # ETL: Text cleaning & normalization
│   ├── build_dataset.py     # ETL: Merge interactions & unique features
│   └── main_llm.py          # Core: Embedding generation, FAISS search, Evaluation
├── create_sample_data.py    # Script to generate dummy data for demo
├── requirements.txt         # Dependencies
└── README.md                # Documentation
🛠️ Quick Start1. Environment SetupBashpip install -r requirements.txt
2. Generate Sample DataCreate dummy course and interaction logs to verify the pipeline:Bashpython create_sample_data.py
3. Run PipelineExecute the full workflow (Cleaning -> Building -> Recommendation):Bash# Step 1: Clean raw textual data
python src/data_clean.py

# Step 2: Build structured dataset
python src/build_dataset.py

# Step 3: Run LLM Recommender & Evaluation
python src/main_llm.py
Note: If you haven't downloaded the Qwen model, Step 3 will show:>>> [System Hint] Switching to 'Mock Mode'. Using random vectors...

⚙️ How to Use Real LLMTo enable real semantic recommendations:Download Qwen2.5-7B-Instruct (or any compatible HuggingFace model).Place the model files in the model/Qwen2.5-7B-Instruct directory.Run python src/main_llm.py again. It will automatically detect the model and start generating real embeddings.
📊 Evaluation MetricsThe system evaluates recommendations using Top-K metrics.Example Output (Mock Mode):Metric (Top-10)DescriptionPrecisionFraction of relevant items among recommended itemsRecallFraction of relevant items that have been recommendedNDCGNormalized Discounted Cumulative Gain (Ranking quality)
📝 Tech StackModel: Qwen2.5 (Alibaba Cloud)Inference: Hugging Face Transformers (PyTorch)Retrieval: FAISS (Facebook AI Research)Data Processing: Pandas, NumPy