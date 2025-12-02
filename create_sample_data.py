import json
import os
import random

# ================== 路径配置 ==================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'data', 'sample')

# 输出文件路径
COURSE_FILE = os.path.join(DATA_DIR, 'course.json')
INTERACTION_FILE = os.path.join(DATA_DIR, 'user-course.json')


# ============================================

def create_sample_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    print("1. 正在生成样例课程数据 (course.json)...")
    courses = []
    # 生成 20 门课程，包含丰富的文本信息，用于测试 Embedding
    topics = ["Python", "Deep Learning", "History", "Music", "Math", "Physics"]

    for i in range(1, 21):
        topic = random.choice(topics)
        course = {
            "id": f"C_{i:03d}",
            "name": f"{topic} Advanced Course {i}",
            "prerequisites": f"Basic {topic}",
            "about": f"This is a comprehensive course about {topic}. It covers advanced concepts and real-world applications. Students will learn how to master {topic} in 4 weeks.",
            "core_id": f"Core_{i}",
            "concepts": [topic, "Advanced", "Theory"],
            "display_name": [f"Chapter 1: Intro to {topic}", f"Chapter 2: Advanced {topic}"]
        }
        courses.append(course)

    # 写入课程文件 (JSONL格式，每行一个JSON)
    with open(COURSE_FILE, 'w', encoding='utf-8') as f:
        for c in courses:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    print("2. 正在生成样例交互数据 (user-course.json)...")
    # 生成用户交互 (Tab 分隔: UserID \t CourseID)
    interactions = []
    users = [f"U_{k:03d}" for k in range(1, 6)]  # 5个用户

    with open(INTERACTION_FILE, 'w', encoding='utf-8') as f:
        for user in users:
            # 每个用户随机选3-5门课
            selected_courses = random.sample(courses, random.randint(3, 5))
            for c in selected_courses:
                line = f"{user}\t{c['id']}\n"
                f.write(line)

    print(f"✅ 样例数据生成完毕！\n位置: {DATA_DIR}")


if __name__ == '__main__':
    create_sample_data()