# 导入正则表达式模块
import re
# 导入序列匹配模块
from difflib import SequenceMatcher
# 导入日志模块
from loguru import logger
# 导入配置文件
from config import cfg


# 召回PDF表格函数
def recall_pdf_tables(keywords, years, tables, valid_tables=None, invalid_tables=None, 
        min_match_number=3, top_k=None):
    # 记录召回的关键词
    logger.info('recall words {}'.format(keywords))
    
    # 有效的关键词
    valid_keywords = keywords

    # 初始化匹配的行列表
    matched_lines = []
    # 遍历表格中的每一行
    for table_row in tables:
        # 解包表格行数据
        table_name, row_year, row_name, row_value = table_row
        # 去除行名中的引号
        row_name = row_name.replace('"', '')
        # 如果年份不匹配，跳过
        if row_year not in years:
            continue
        
        # 如果指定了有效表格且当前表格不在其中，跳过
        if valid_tables is not None and table_name not in valid_tables:
            continue

        # 如果指定了无效表格且当前表格在其中，跳过
        if invalid_tables is not None and table_name in invalid_tables:
            continue
        
        # 查找完全匹配的行，只返回这一行
        if row_name == valid_keywords:
            matched_lines = [(table_row, len(row_name))]
            break

        # 计算部分匹配的长度
        tot_match_size = 0
        matches = SequenceMatcher(None, valid_keywords, row_name, autojunk=False)
        for match in matches.get_matching_blocks():
            inter_text = valid_keywords[match.a:match.a+match.size]
            tot_match_size += match.size
        # 如果匹配长度大于等于最小匹配长度或行名在关键词中，添加到匹配列表
        if tot_match_size >= min_match_number or row_name in valid_keywords:
            matched_lines.append([table_row, tot_match_size])

    # 按匹配长度排序
    matched_lines = sorted(matched_lines, key=lambda x: x[1], reverse=True)
    # 提取匹配的行
    matched_lines = [t[0] for t in matched_lines]
    # 如果指定了top_k且匹配行数超过top_k，只返回前top_k个
    if top_k is not None and len(matched_lines) > top_k:
        matched_lines = matched_lines[:top_k]
    return matched_lines


if __name__ == '__main__':
    # 导入必要的模块
    from file import load_pdf_info
    from file import load_embedding
    from file import load_test_questions

    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 加载测试问题
    test_questions = load_test_questions()

    # 测试召回函数
    for question in test_questions[:3000]:
        recall_extact_match(question['question'], pdf_info)
