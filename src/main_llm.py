import pandas as pd
import os
import numpy as np
import faiss
import random
import torch
from sklearn.metrics import ndcg_score
from tqdm import tqdm

# ================= 配置区域 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'sample')

# 模型路径：请把你的Qwen模型放在项目根目录的 model/ 文件夹下
# 或者修改这里指向你本地的绝对路径
MODEL_PATH = os.path.join(PROJECT_ROOT, 'model', 'Qwen2.5-7B-Instruct')

# 输出文件
EMBEDDING_FILE = os.path.join(DATA_DIR, 'course_embeddings_qwen.npy')
FAISS_INDEX_FILE = os.path.join(DATA_DIR, 'index_courses_qwen.index')


# ===========================================

def load_model():
    """尝试加载模型，如果不存在则返回 None (进入演示模式)"""
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ 未找到本地模型: {MODEL_PATH}")
        print(">>> 切换至 [演示模式]: 使用随机向量代替 LLM Embedding")
        return None, None

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("正在加载 Qwen2.5 模型 (可能需要几分钟)...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        model.eval()
        return model, tokenizer
    except Exception as e:
        print(f"模型加载出错: {e}")
        return None, None


def get_embedding(text, model, tokenizer, mock=False):
    """生成 Embedding (或模拟)"""
    if mock or model is None:
        # 模拟 4096 维度的向量 (Qwen-7B hidden size)
        return np.random.rand(4096).astype('float32')

    try:
        inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # 取最后一层 hidden state 的平均值
        return outputs.hidden_states[-1].mean(dim=1).cpu().numpy()[0]
    except:
        return np.zeros(4096)


def create_text_representation(row):
    """构造 Prompt 文本"""
    return f"Course: {row['name']}. Description: {row['about']}. Prerequisites: {row['prerequisites']}."


def main():
    # 1. 加载数据
    courses_path = os.path.join(DATA_DIR, 'courses_unique.csv')
    interactions_path = os.path.join(DATA_DIR, 'course_dataset.csv')

    if not os.path.exists(courses_path):
        print("数据文件缺失，请先运行 src/build_dataset.py")
        return

    df_courses = pd.read_csv(courses_path)
    df_interactions = pd.read_csv(interactions_path)
    print(f"加载课程: {len(df_courses)} | 交互: {len(df_interactions)}")

    # 2. 加载模型 (或 Mock)
    model, tokenizer = load_model()
    is_mock = (model is None)

    # 3. 生成 Embeddings
    embeddings = []
    if os.path.exists(EMBEDDING_FILE) and not is_mock:
        print("加载已保存的 Embeddings...")
        embeddings = np.load(EMBEDDING_FILE, allow_pickle=True)
    else:
        print("开始生成 Embeddings...")
        texts = df_courses.apply(create_text_representation, axis=1).tolist()

        for text in tqdm(texts):
            emb = get_embedding(text, model, tokenizer, mock=is_mock)
            embeddings.append(emb)

        # 只有在非Mock模式下才保存，避免覆盖真实数据
        if not is_mock:
            np.save(EMBEDDING_FILE, np.array(embeddings))

    # 4. 建立 FAISS 索引
    embeddings_matrix = np.array(embeddings).astype('float32')
    d = embeddings_matrix.shape[1]
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings_matrix)
    index.add(embeddings_matrix)
    print(f"FAISS 索引构建完成，维度: {d}")

    # 5. 评估 (Recall/NDCG)
    print("\n=== 开始随机评估 ===")
    random_idx = random.randint(0, len(df_courses) - 1)
    query_vec = embeddings_matrix[random_idx].reshape(1, -1)

    # 搜索 Top-5
    D, I = index.search(query_vec, 6)  # 取6个，排除自己

    print(f"查询课程: {df_courses.iloc[random_idx]['name']}")
    print("推荐结果:")
    for i, idx in enumerate(I[0]):
        if idx == random_idx: continue  # 跳过自己
        rec_course = df_courses.iloc[idx]
        print(f"  {i}. {rec_course['name']} (Score: {D[0][i]:.4f})")

    # 注意：由于是假数据/假Embedding，这里的指标没有实际意义，仅为了跑通流程
    if is_mock:
        print("\n[提示] 当前运行在演示模式(Mock Mode)，推荐结果是随机的。")
        print("若需真实效果，请在 main_llm.py 中配置真实的 Qwen 模型路径。")


if __name__ == "__main__":
    main()