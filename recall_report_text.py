# 导入操作系统模块
import os
# 导入JSON处理模块
import json
# 导入正则表达式模块
import re
# 导入迭代工具模块
import itertools
# 导入日志模块
from loguru import logger
# 导入序列匹配模块
from difflib import SequenceMatcher
# 导入快速BM25算法模块
from fastbm25 import fastbm25

# 导入LangChain文档类
from langchain.schema import Document
# 导入FAISS向量存储
from langchain.vectorstores import FAISS
# 导入HuggingFace嵌入模型
from langchain.embeddings import HuggingFaceEmbeddings
# 导入多查询检索器
from langchain.retrievers import MultiQueryRetriever

# 导入正则工具模块
import re_util
# 导入配置文件
from config import cfg
# 导入PDF页面加载函数
from file import load_pdf_pages


# 合并索引函数
def merge_idx(indexes, total_len, prefix=0, suffix=1):
    # 初始化合并索引列表
    merged_idx = []
    # 遍历每个索引
    for index in indexes:
        # 计算起始和结束索引
        start = max(0, index-prefix)
        end = min(total_len, index+suffix+1)
        # 添加范围内的所有索引
        merged_idx.extend([i for i in range(start, end)])
    # 去重并排序
    merged_idx = sorted(list(set(merged_idx)))

    # 初始化块索引列表
    block_idxes = []

    # 如果没有索引，返回空列表
    if len(merged_idx) == 0:
        return block_idxes

    # 初始化当前块索引
    current_block_idxes = [merged_idx[0]]
    # 遍历索引列表
    for i in range(1, len(merged_idx)):
        # 如果索引不连续，将当前块添加到列表并开始新块
        if merged_idx[i] - merged_idx[i-1] > 1:
            block_idxes.append(current_block_idxes)
            current_block_idxes = [merged_idx[i]]
        else:
            # 索引连续，添加到当前块
            current_block_idxes.append(merged_idx[i])
    # 添加最后一个块
    if len(current_block_idxes) > 0:
        block_idxes.append(current_block_idxes)

    return block_idxes


# 召回年报文本函数（简单版本）
def recall_annual_report_texts(question, key, embeddings: HuggingFaceEmbeddings):
    # 初始化文本块列表
    text_blocks = []
    
    # 加载PDF页面
    text_pages = load_pdf_pages(key)
    # 遍历每个页面
    for idx, page in text_pages:
        # 计算问题和页面的重叠词
        overlap_words = list(set(question) & set(page))
        # 添加到文本块列表
        text_blocks.append((page, overlap_words))

    # 按重叠词数量排序
    text_blocks = sorted(text_blocks, key=lambda x: len(x[1]), reverse=True)
    # 取前3个文本块
    text_blocks = [text_block[0] for text_block in text_blocks[:3]]
    return text_blocks


# 过滤页眉页脚函数
def filter_header_footer(text_block):
    # 分割文本块为行
    lines = text_block.split('\n')
    # 过滤掉页眉页脚
    lines = [line for line in lines if not re_util.is_header_footer(line)]
    # 重新组合为文本块
    return '\n'.join(lines)


# 召回年报文本函数（高级版本）
def recall_annual_report_texts(glm_model, anoy_question: str, keywords: str, key, embeddings: HuggingFaceEmbeddings):
    # 预处理匿名问题，去除无关词
    anoy_question = re.sub(r'(公司|年报|根据|数据|介绍)', '', anoy_question)
    logger.info('anoy_question: {}'.format(anoy_question.replace('<', '')))

    # 加载PDF页面
    text_pages = load_pdf_pages(key)
    # 将所有页面的文本合并为行列表
    text_lines = list(itertools.chain(*[page.split('\n') for page in text_pages]))
    # 过滤空行
    text_lines = [line for line in text_lines if len(line) > 0]
    # 如果没有文本行，返回空列表
    if len(text_lines) == 0:
        return []
    # 创建fastbm25模型
    model = fastbm25(text_lines)
    # 关键词匹配
    result_keywords = model.top_k_sentence(keywords, k=3)
    # 问题匹配
    result_question = model.top_k_sentence(anoy_question, k=3)
    # 提取匹配索引
    top_match_indexes = [t[1] for t in result_question + result_keywords]
    # 合并索引为块
    block_line_indexes = merge_idx(top_match_indexes, len(text_lines), 0, 30)
    
    # 构建文本块
    text_blocks = ['\n'.join([text_lines[idx] for idx in line_indexes]) for line_indexes in block_line_indexes]
    # 替换多个空格为制表符
    text_blocks = [re.sub(' {3,}', '\t', text_block) for text_block in text_blocks]
    
    # 计算每个文本块与匿名问题的匹配度
    text_blocks = [(t, SequenceMatcher(None, anoy_question, t, autojunk=False).find_longest_match().size) for t in text_blocks]
    # 打印最长匹配部分
    for text_block, match_size in text_blocks:
        match = SequenceMatcher(None, anoy_question, text_block, autojunk=False).find_longest_match()
        print(anoy_question[match.a: match.a + match.size])
    # 找到最大匹配度
    max_match_size = max([t[1] for t in text_blocks])
    # 只保留最大匹配度的文本块
    text_blocks = [t[0] for t in text_blocks if t[1] == max_match_size]
    
    # 限制文本块总长度
    if sum([len(t) for t in text_blocks]) > 2000:
        max_avg_len = int(2000 / len(text_blocks))
        text_blocks = [t[:max_avg_len] for t in text_blocks]

    # 重写文本块，去除一些标记
    text_blocks = [rewrite_text_block(t) for t in text_blocks]
    # 添加代码块标记
    text_blocks = ['```\n{}\n```'.format(t) for t in text_blocks]
    return text_blocks


# 重写文本块函数
def rewrite_text_block(text):
    # 去除一些标记
    for word in ['是', '否', '适用', '不适用']:
        text = text.replace('□{}'.format(word), '')
    return text


# 召回年报名称函数（未实现）
def recall_annual_names(question):
    pass




if __name__ == '__main__':
    # 导入必要的模块
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from chinese_text_splitter import ChineseTextSplitter
    from langchain.document_loaders import TextLoader
    from langchain.vectorstores import FAISS
    from config import cfg
    from file import load_embedding, load_pdf_info

    # 加载PDF信息
    pdf_info = load_pdf_info()

    # 遍历每个PDF
    for key in pdf_info.keys():
        print(key)
        load_pdf_text(key)
