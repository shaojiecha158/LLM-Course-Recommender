import pandas as pd
import os
import numpy as np
import faiss
import random
import torch
from sklearn.metrics import ndcg_score
from tqdm import tqdm

# ================= 1. 路径与配置 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'sample')

# 模型路径：请确保你的模型放在这里，否则会自动进入 [演示模式]
MODEL_PATH = os.path.join(PROJECT_ROOT, 'model', 'Qwen2.5-7B-Instruct')

# 输出文件缓存
EMBEDDING_FILE = os.path.join(DATA_DIR, 'course_embeddings_qwen.npy')
FAISS_INDEX_FILE = os.path.join(DATA_DIR, 'index_courses_qwen.index')


# ===============================================

def load_model():
    """尝试加载模型，如果不存在则返回 None (进入演示模式)"""
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  未检测到本地模型路径: {MODEL_PATH}")
        print(">>> [系统提示] 切换至 '演示模式' (Mock Mode)。")
        print(">>> 将使用随机向量代替 LLM 生成，仅用于演示代码流程。")
        return None, None

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"正在加载 Qwen 模型: {MODEL_PATH} ...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        model.eval()
        print("✅ 模型加载成功！")
        return model, tokenizer
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None


def get_embedding(text, model, tokenizer, mock=False):
    """生成 Embedding (Mock模式下返回随机向量)"""
    # 模拟维度，Qwen-7B 通常是 4096，这里用 768 演示也行，需保持一致
    MOCK_DIM = 4096

    if mock or model is None:
        return np.random.rand(MOCK_DIM).astype('float32')

    try:
        inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # 取最后一层 hidden state 的平均值作为句向量
        return outputs.hidden_states[-1].mean(dim=1).cpu().numpy()[0]
    except:
        return np.zeros(MOCK_DIM)


def create_text_representation(row):
    """构造 Prompt 文本"""
    # 处理可能的空值
    name = row['name'] if pd.notna(row['name']) else "Unknown"
    about = row['about'] if pd.notna(row['about']) else ""
    pre = row['prerequisites'] if pd.notna(row['prerequisites']) else ""
    return f"Course: {name}. Description: {about}. Prerequisites: {pre}."


def calculate_metrics(recommended_ids, true_ids, k):
    """计算 Top-K 的 Precision, Recall, F1"""
    # 转换为集合便于计算
    rec_set = set(recommended_ids[:k])
    true_set = set(true_ids)

    hits = len(rec_set & true_set)

    precision = hits / k if k > 0 else 0
    recall = hits / len(true_set) if len(true_set) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return precision, recall, f1


def main():
    # 1. 加载数据
    courses_path = os.path.join(DATA_DIR, 'courses_unique.csv')
    interactions_path = os.path.join(DATA_DIR, 'course_dataset.csv')

    if not os.path.exists(courses_path):
        print("❌ 数据文件缺失！请先运行 src/build_dataset.py")
        return

    df_courses = pd.read_csv(courses_path)
    df_interactions = pd.read_csv(interactions_path)

    # 确保ID是字符串类型
    df_courses['id'] = df_courses['id'].astype(str)
    df_interactions['courseId'] = df_interactions['courseId'].astype(str)
    df_interactions['userId'] = df_interactions['userId'].astype(str)

    print(f"数据加载完毕: {len(df_courses)} 门课程, {len(df_interactions)} 条交互记录")

    # 2. 加载模型 (或 Mock)
    model, tokenizer = load_model()
    is_mock = (model is None)

    # 3. 生成 Embeddings
    embeddings = []
    # 只有在非Mock模式下才尝试加载本地缓存，避免Mock数据污染真实缓存
    if os.path.exists(EMBEDDING_FILE) and not is_mock:
        print("加载已保存的 Embeddings...")
        embeddings = np.load(EMBEDDING_FILE, allow_pickle=True)
    else:
        print("开始生成 Embeddings (这可能需要一些时间)...")
        texts = df_courses.apply(create_text_representation, axis=1).tolist()

        for text in tqdm(texts, desc="Embedding"):
            emb = get_embedding(text, model, tokenizer, mock=is_mock)
            embeddings.append(emb)

        if not is_mock:
            np.save(EMBEDDING_FILE, np.array(embeddings))
            print(f"Embeddings 已保存至 {EMBEDDING_FILE}")

    # 4. 建立 FAISS 索引
    embeddings_matrix = np.array(embeddings).astype('float32')
    d = embeddings_matrix.shape[1]

    # 使用内积(IP)索引，如果是余弦相似度需要先归一化
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings_matrix)
    index.add(embeddings_matrix)
    print(f"FAISS 索引构建完成，维度: {d}")

    # 5. 核心评估流程 (还原了你原代码的高级逻辑)
    print("\n=== 开始评估推荐效果 (随机抽样) ===")

    # 随机选一个在交互数据里出现过的课程作为 Target
    valid_courses = df_interactions['courseId'].unique()
    target_course_id = random.choice(valid_courses)

    # 找到该课程在 df_courses 里的索引
    target_idx = df_courses[df_courses['id'] == target_course_id].index[0]
    target_course_name = df_courses.iloc[target_idx]['name']

    print(f"正在为课程生成推荐: [{target_course_name}] (ID: {target_course_id})")

    # 5.1 检索相似课程 (Top-20)
    query_vec = embeddings_matrix[target_idx].reshape(1, -1)
    D, I = index.search(query_vec, 21)  # 取21个，因为第1个通常是自己

    # 获取推荐列表 (排除自己)
    recommended_ids = []
    for idx in I[0]:
        course_id = str(df_courses.iloc[idx]['id'])
        if course_id != target_course_id:
            recommended_ids.append(course_id)

    # 5.2 构建 Ground Truth (真实相关性)
    # 逻辑：看过这个课的用户，还看过什么其他课？(Item-to-Item 协同过滤逻辑)
    users_who_viewed = df_interactions[df_interactions['courseId'] == target_course_id]['userId'].unique()
    related_records = df_interactions[
        (df_interactions['userId'].isin(users_who_viewed)) &
        (df_interactions['courseId'] != target_course_id)
        ]
    ground_truth_ids = related_records['courseId'].unique().tolist()

    print(f"Ground Truth (基于用户共现): 找到了 {len(ground_truth_ids)} 个相关课程")

    # 5.3 计算指标 (Precision, Recall, F1, NDCG)
    k_list = [5, 10, 20]
    for k in k_list:
        p, r, f1 = calculate_metrics(recommended_ids, ground_truth_ids, k)

        # 计算 NDCG
        # 简单版：如果推荐的在 ground_truth 里就是 1，否则 0
        relevance = [1 if cid in ground_truth_ids else 0 for cid in recommended_ids[:k]]
        ideal = sorted(relevance, reverse=True)
        # 避免全0报错
        if sum(ideal) > 0:
            ndcg = ndcg_score([ideal], [relevance])
        else:
            ndcg = 0.0

        print(f"Top-{k} Metrics -> Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f} | NDCG: {ndcg:.4f}")

    if is_mock:
        print("\n[⚠️ 注意] 当前为 Mock 模式，Embeddings 是随机生成的，因此上述指标极低是正常的。")
        print("请在 'model/' 目录下放入真实的 Qwen 模型以获取真实效果。")


if __name__ == "__main__":
    main()