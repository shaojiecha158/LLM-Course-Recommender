import json
import re
import os
import sys
from typing import Dict, List, Any
import numpy as np
from tqdm import tqdm

# 获取项目根目录，方便引用
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)


class CourseDataCleaner:
    def clean_html_tags(self, text: str) -> str:
        if not text or str(text).lower() == 'nan': return ""
        clean_text = re.sub(r'<[^>]+>', '', str(text))
        return re.sub(r'\s+', ' ', clean_text).strip()

    def clean_single_course(self, course_data: Dict) -> Dict:
        cleaned = course_data.copy()
        # 简单清洗逻辑
        cleaned['about'] = self.clean_html_tags(course_data.get('about', ''))
        cleaned['name'] = str(course_data.get('name', 'Unknown')).strip()
        cleaned['prerequisites'] = self.clean_html_tags(course_data.get('prerequisites', ''))
        return cleaned

    def clean_course_dataset(self, input_path: str, output_path: str):
        print(f"Loading raw data from: {input_path}")
        courses = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    courses.append(json.loads(line.strip()))
                except:
                    continue

        cleaned_courses = [self.clean_single_course(c) for c in courses]

        with open(output_path, 'w', encoding='utf-8') as f:
            for c in cleaned_courses:
                f.write(json.dumps(c, ensure_ascii=False) + '\n')

        print(f"Cleaned data saved to: {output_path}")


if __name__ == "__main__":
    # 默认路径配置
    raw_file = os.path.join(PROJECT_ROOT, 'data', 'sample', 'course.json')
    clean_file = os.path.join(PROJECT_ROOT, 'data', 'sample', 'cleaned_course.json')

    cleaner = CourseDataCleaner()
    if os.path.exists(raw_file):
        cleaner.clean_course_dataset(raw_file, clean_file)
    else:
        print(f"Error: {raw_file} not found. Run create_sample_data.py first.")