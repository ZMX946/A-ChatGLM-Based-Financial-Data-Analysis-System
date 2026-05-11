# 导入操作系统模块
import os
# 导入JSON处理模块
import json
# 导入复制模块
import copy
# import parse
# 导入正则表达式模块
import re
# 导入文件操作模块
import shutil
# 导入numpy库
import numpy as np
# 导入比较函数转换工具
from functools import cmp_to_key
# 导入多进程池
from multiprocessing import Pool
# 导入计数器模块
from collections import Counter
# 导入日志模块
from loguru import logger
# 导入日期时间模块
from datetime import datetime

# 导入配置文件
from config import cfg
# 导入正则工具函数
from re_util import clean_row_name
# 导入PDF提取器
from pdf_util import PdfExtractor
# 导入文件路径函数
from file import get_raw_pdf_path, get_pdf_table_path
# 导入PDF信息加载函数
from file import load_pdf_info, load_test_questions
# 导入PDF纯文本加载函数
from file import load_pdf_pure_text

# 调试模式开关
DEBUG = False


# 查找匹配页面函数
def find_match_page(pdf_name, max_continuous_lines=100,
        min_match_number = 0,
        required_line_keywords=[],
        invalid_line_keywords=[],
        required_post_keywords=[],
        invalid_pre_keywords=[],
        invalid_post_keywords=[]):
    # 加载PDF纯文本
    pure_text = load_pdf_pure_text(pdf_name)
    # 初始化文本行列表
    text_lines = []
    # 遍历每一页
    for page in pure_text:
        # 分割页面文本为行
        page_lines = page['text'].split('\n')
        # 扩展文本行列表，过滤空行并去除空格
        text_lines.extend([{'page': page['page'], 'text': t.replace(' ', '')} \
            for t in page_lines if len(t.replace(' ', '')) > 0])
    # 初始化匹配行索引
    matched_line_index = None
    
    # 遍历每一行文本
    for i in range(len(text_lines)):
        # 初始化查找标志
        find = False

        # 匹配行关键词
        for keyword in required_line_keywords:
            if keyword in text_lines[i]['text']:
                if DEBUG:
                    print(keyword, text_lines[i]['page'])
                find = True
                break
        # 检查无效行关键词
        for keyword in invalid_line_keywords:
            if keyword in text_lines[i]['text']:
                if DEBUG:
                    print('Filter as invalid line keyword {}'.format(keyword))
                find = False

        # 没找到直接跳过
        if not find:
            continue

        # 计算上下文文本范围
        start = max(0, i-max_continuous_lines)
        pre_text = '\n'.join([t['text'] for t in text_lines[start:i]])
        end = min(len(text_lines), i+max_continuous_lines)
        post_text = '\n'.join([t['text'] for t in text_lines[i:end]])
        
        # 检查后面的文本是否包含足够的关键词数量
        num_match = 0
        for keyword in required_post_keywords:
            if keyword in post_text:
                num_match += 1
        if num_match < min_match_number:
            if DEBUG:
                print('Filter as not enough post keywords {}<{}'.format(num_match, min_match_number))
                if text_lines[i]['page'] == 154:
                    print(post_text)
            find = False

        # 检查前面的文本是否包含无效关键词
        for invalid_keyword in invalid_pre_keywords:
            if invalid_keyword in pre_text:
                print('Filter as invalid pre keyword {}'.format(invalid_keyword))
                find = False
        # 检查后面的文本是否包含无效关键词
        for invalid_keyword in invalid_post_keywords:
            if invalid_keyword in post_text:
                if DEBUG:
                    print('Filter as invalid post keyword {}'.format(invalid_keyword))
                find = False

        # 找到匹配页面
        if find:
            matched_line_index = i
            break
    
    # 计算最大页面ID
    if len(pure_text) > 0:
        max_page_id = np.max([t['page'] for t in pure_text])
    else:
        max_page_id = None

    # 返回匹配页面和最大页面ID
    if matched_line_index is None:
        return None, max_page_id
    else:
        return text_lines[matched_line_index]['page'], max_page_id


# 提取表格函数
def extract_table_for_rows(pdf_name, max_continuous_lines=100,
        min_match_number = 0,
        required_line_keywords=[],
        invalid_line_keywords=[],
        required_post_keywords=[],
        invalid_pre_keywords=[],
        invalid_post_keywords=[],
        prefix_pages=1, post_pages=1):
    
    # 查找匹配页面
    match_page_id, max_page_id = find_match_page(pdf_name, max_continuous_lines,
        min_match_number, required_line_keywords, invalid_line_keywords,
        required_post_keywords, invalid_pre_keywords, invalid_post_keywords)
    print(match_page_id)
    # 初始化表格列表
    tables = []
    # 如果没有找到匹配页面，返回空列表
    if match_page_id is None:
        return tables

    # 获取PDF路径并创建提取器
    pdf_path = get_raw_pdf_path(pdf_name)
    extractor = PdfExtractor(pdf_path)
    
    # 计算页面范围
    page_start = max(0, match_page_id-prefix_pages)
    page_end = min(match_page_id + post_pages + 1, max_page_id+1)
    try:
        # 提取页面表格
        near_tables = extractor.extract_table_of_pages(range(page_start, page_end))
    except Exception as e:
        print(e, pdf_name, 'parse error')
        near_tables = []
    # 过滤包含关键词的表格
    for table in near_tables:
        table_text = table.df.to_string().replace(' ', '')
        has_match = False
        for name in required_post_keywords:
            if name in table_text:
                has_match = True
                break
        if has_match:
            tables.append(table)

    return tables


# 过滤表格函数
def filter_tables(tables, invalid_keywords):
    # 初始化过滤后的表格列表
    filtered_tables = []
    # 遍历每个表格
    for table in tables:
        table_text = table.df.to_string().replace(' ', '')
        has_match = False
        # 检查是否包含无效关键词
        for keyword in invalid_keywords:
            if keyword in table_text:
                has_match = True
                break
        # 如果不包含无效关键词且"指"字出现次数少于5次，添加到过滤列表
        if not has_match:
            if table_text.count('指') < 5:
                filtered_tables.append(table)
    # 如果过滤后为空，返回原表格列表
    if len(filtered_tables) == 0:
        filtered_tables = tables
    return filtered_tables


# 表格保存到文件函数
def tables_to_file(tables, file_path):
    # 初始化文本内容
    text = ''
    # 遍历每个表格
    for table in tables:
        # 添加页面信息
        text += 'page|{}\n'.format(table.page)
        # 遍历表格的每一行
        for i, row in table.df.iterrows():
            # 处理行数据，去除换行符
            row = [re.sub('\n', '', t) for t in row]
            # 添加行数据
            text += '|'.join(row) + '\n'
    # 写入文件
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(text)


# 公司网址 8640
# 电子信箱 11504
# 2020-03-30__华安证券股份有限公司__600909__华安证券__2019年__年度报告.pdf 跨页太多
# 招商局蛇口工业区控股股份有限公司 不是表格
# 中国国际海运集装箱（集团）股份有限公司 不是表格
# 提取基本信息函数
def extract_basic_info(key):
    logger.info('Extract basic info for {}'.format(key))

    # 获取基本信息表格路径
    bi_path = get_pdf_table_path(key)['basic_info']

    # 基本信息关键词
    row_keywords = ['股票简称', '股票代码', '中文简称', '外文名称', '法定代表人',
        '注册地址', '邮政编码', '办公地址', '电子信箱']
    # 提取基本信息表格
    bi_tables = extract_table_for_rows(key, int(len(row_keywords)*1.5),
        min_match_number=0.3*len(row_keywords),
        required_line_keywords=['公司简介', '基本情况', '公司信息', '中文简称', '电子信箱'],
        invalid_line_keywords=[],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=[],
        prefix_pages=1, post_pages=1)

    # 无效关键词
    invalid_keywords = ['会计师事务所', '董事会秘书', '证券事务代表', '保荐机构',
        '公司股票简况', '持续督导', '变更前股票']
    # 过滤表格
    filtered_tables = filter_tables(bi_tables, invalid_keywords)
    
    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print(table.page, '*'*30)
            print(table.df)
    
    # 保存表格到文件
    tables_to_file(filtered_tables, bi_path)


# 提取员工信息函数
def extract_employee_info(key):
    logger.info('Extract employee info for {}'.format(key))

    # 获取员工信息表格路径
    ei_path = get_pdf_table_path(key)['employee_info']

    # 员工信息关键词
    row_keywords = ['在职员工', '职工人数', '专业构成', '离退休职',
        '生产人员', '销售人员', '技术人员',
        '行政人员', '管理人员', '业务人员',
        '教育程度', '硕士', '本科', '大专', '研究生',
        '专科']
    
    # 提取员工信息表格
    ei_tables = extract_table_for_rows(key, int(1.5*len(row_keywords)),
        min_match_number=0.3*len(row_keywords),
        required_line_keywords=['员工情况', '员工的数量', '员工数量', '专业构成',
            '离退休职工人数', '员工教育结构'],
        invalid_line_keywords=[],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=[],
        prefix_pages=1, post_pages=1)

    # 无效关键词
    invalid_keywords = ['其他单位', '董事', '经理', '审议']
    # 过滤表格
    filtered_tables = filter_tables(ei_tables, invalid_keywords)

    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print(table.page, '*'*30)
            print(table.df)
    
    # 保存表格到文件
    tables_to_file(filtered_tables, ei_path)


# 排序表格组函数
def sort_table_groups(table_groups):
    '''
        先按页面排序，再按位置排序
    '''
    # 排序函数
    def sort_func(a, b):
        # 计算平均页面
        a_page = np.mean([t.page for t in a])
        b_page = np.mean([t.page for t in b])
        if a_page != b_page:
            return a_page - b_page
        else:
            # 在camlelot中，左下角是(0, 0)
            a_top = np.mean([t._bbox[1] for t in a])
            b_top = np.mean([t._bbox[1] for t in b])
            return b_top - a_top
    # 排序表格组
    table_groups = sorted(table_groups, key=cmp_to_key(sort_func))
    return table_groups


# 排序表格函数
def sort_tables(tables):
    '''
        先按页面排序，再按位置排序
    '''
    # 排序函数
    def sort_func(a, b):
        if a.page != b.page:
            return a.page - b.page
        else:
            # 在camlelot中，左下角是(0, 0)
            return b._bbox[1] - a._bbox[1]
    # 排序表格
    tables = sorted(tables, key=cmp_to_key(sort_func))
    return tables


# 移除重叠表格函数
def remove_overlap_tables(tables, valid_overlap_words=[], maximum_overlap_words=2):
    '''表格应该已经排序'''
    # 获取行名称函数
    def get_row_names(table):
        names = table.df.iloc[:, 0]
        names = [clean_row_name(name) for name in names]
        names = [name for name in names if name != '']
        return set(names)

    # 初始化要移除的索引
    idx_to_remove = []
    # 获取所有表格的行名称
    table_row_names = [get_row_names(table) for table in tables]
    # 检查表格间的重叠
    for i in range(len(tables)):
        for j in range(i+1, len(tables)):
            num_overlap_words = 0
            overlap_words = []
            # 计算重叠词数量
            for name_i in table_row_names[i]:
                for name_j in table_row_names[j]:
                    if name_i == name_j:
                        is_valid_overlap = False
                        # 检查是否为有效重叠词
                        for word in valid_overlap_words:
                            if word in name_i:
                                is_valid_overlap = True
                        if not is_valid_overlap:
                            num_overlap_words += 1
                            overlap_words.append(name_i)
            # 如果重叠词数量超过阈值，标记为移除
            if num_overlap_words >= maximum_overlap_words:
                idx_to_remove.append(j)
                if DEBUG:
                    print(tables[j].page, overlap_words)
    # 过滤表格
    filtered_tables = []
    for i in range(len(tables)):
        if i not in idx_to_remove:
            filtered_tables.append(tables[i])
    return filtered_tables


# 按关键词移除同一页的表格函数
def remove_tables_same_page_by_keywords(tables, keywords):
    '''
        同一页上不会有两个表格
    '''
    # 获取重叠计数函数
    def get_overlap_count(table, words):
        count = 0
        for word in words:
            if word in table.df.to_string():
                count += 1
        return count
    # 计算每个表格的关键词匹配数
    table_keyword_counts = [get_overlap_count(table, keywords) for table in tables]
    # 初始化要移除的索引
    idx_to_remove = []
    # 检查同一页的表格
    for i in range(len(tables)):
        for j in range(i+1, len(tables)):
            if tables[i].page == tables[j].page:
                # 保留关键词匹配数多的表格
                if table_keyword_counts[i] > table_keyword_counts[j]:
                    idx_to_remove.append(j)
                elif table_keyword_counts[i] < table_keyword_counts[j]:
                    idx_to_remove.append(i)
    # 过滤表格
    filtered_tables = []
    for i in range(len(tables)):
        if i not in idx_to_remove:
            filtered_tables.append(tables[i])
    return filtered_tables


# 移除跨页表格函数
def remove_tables_over_pages(tables):
    # 删除跨页的表格
    idx_to_remove = []
    for i in range(len(tables)):
        j = i+1
        if j >= len(tables):
            continue
        # 如果页面差大于1，标记为移除
        if tables[j].page - tables[i].page > 1:
            idx_to_remove.append(j)
    # 过滤表格
    filtered_tables = []
    for i in range(len(tables)):
        if i not in idx_to_remove:
            filtered_tables.append(tables[i])
    return filtered_tables



# 合并资产负债表
# 先找到第一页
# 2021-04-27__浙江蓝特光学股份有限公司__688127__蓝特光学__2020年__年度报告.pdf 解析失败, 3个资产负债表
# 2021-03-30__中铁高新工业股份有限公司__600528__中铁工业__2020年__年度报告.pdf为图片
# 2020-03-26__丽珠医药集团股份有限公司__000513__丽珠集团__2019年__年度报告.pdf 表格无法识别, stream模式可以
# 提取资产负债表信息函数
def extract_cbs_info(key):
    logger.info('Extract cbs info for {}'.format(key))

    # 获取资产负债表路径
    cbs_path = get_pdf_table_path(key)['cbs_info']
    
    # 资产负债表关键词
    row_names = [
        '流动资产', '货币资金', '结算备付金', '拆出资金', '交易性金融资产',
        '应收保费', '应收分保账款', '应收分保合同准备金', '其他应收款',
        '存货', '合同资产', '持有待售资产', '返售金融资产',
        '非流动资产', '债权投资', '其他债权投资', '长期应收款',
        '固定资产', '油气资产', '商誉', '无形资产', 
        '递延所得税资产', '其他非流动资产', '资产合计', '资产总计',
        '应付账款', '预收款项', '合同负债', '应付职工薪酬',
        '持有待售负债', '一年内到期的非流动负债', '其他流动负债', '流动负债合计',
        '长期应付职工薪酬', '预计负债', '递延收益', '递延所得税负债',
        '其他权益工具', '优先股', '资本公积', '负债合计', '股本',
        '未分配利润', '股东权益合计',
        '所有者权益', '少数股东权益'
        ]
    
    # 提取资产负债表表格
    cbs_tables = extract_table_for_rows(key, int(1.5*len(row_names)),
        min_match_number=0.3*len(row_names),
        required_line_keywords=['资产负债表'],
        invalid_line_keywords=['母公司资产负债表'],
        required_post_keywords=row_names,
        invalid_pre_keywords=[],
        invalid_post_keywords=['调整', '变动比例', '变更'],
        prefix_pages=0, post_pages=5)
    
    # 尝试其他关键词提取
    if len(cbs_tables) == 0:
        # 2021-03-25__江苏金融租赁股份有限公司__600901__江苏金租__2020年__年度报告.pdf
        cbs_tables = extract_table_for_rows(key, int(1.5*len(row_names)),
            min_match_number=0.2*len(row_names),
            required_line_keywords=['合并及母公司资产负债表'],
            invalid_line_keywords=[],
            required_post_keywords=row_names,
            invalid_pre_keywords=[],
            invalid_post_keywords=['调整', '变更'],
            prefix_pages=0, post_pages=5)
        
    # 尝试另一种关键词提取
    if len(cbs_tables) == 0:
        # 2021-03-27__中国光大银行股份有限公司__601818__光大银行__2020年__年度报告.pdf
        cbs_tables = extract_table_for_rows(key, int(2*len(row_names)),
            min_match_number=0.2*len(row_names),
            required_line_keywords=['合并资产负债表和资产负债表'],
            invalid_line_keywords=[],
            required_post_keywords=row_names,
            invalid_pre_keywords=[],
            invalid_post_keywords=['调整', '变更'],
            prefix_pages=0, post_pages=5)

    # 无效关键词
    invalid_keywords = ['非流动资产处置损益']
    # 过滤表格
    filtered_tables = filter_tables(cbs_tables, invalid_keywords)

    # 排序表格
    filtered_tables = sort_tables(filtered_tables)

    # 移除重叠表格
    filtered_tables = remove_overlap_tables(filtered_tables,
        valid_overlap_words=['优先股', '永续债', '金额单位', '年度报告'])

    # 移除同一页的表格
    filtered_tables = remove_tables_same_page_by_keywords(filtered_tables, row_names)
    # 移除跨页表格
    filtered_tables = remove_tables_over_pages(filtered_tables)
    filtered_tables = remove_tables_over_pages(filtered_tables)

    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print(table.page, '*'*30)
            print(table.df)

    # 保存表格到文件
    tables_to_file(filtered_tables, cbs_path)


# 合并现金流量表
# 2020-04-28__山煤国际能源集团股份有限公司__600546__山煤国际__2019年__年度报告.pdf 表格无法识别, stream模式可以
# 提取现金流量表信息函数
def extract_cscf_info(key):
    logger.info('Extract cscf info for {}'.format(key))

    # 现金流量表关键词
    row_keywords = [
        '经营活动产生的', '收到的现金', '客户存款',
        '其他金融机构', '中央银行', '原保险合同',
        '收取利息', '拆入资金', '买卖证券',
        '税费返还', '经营活动有关',
        '经营活动现金', '支付的现金',
        '客户贷款及垫款', '原保险合同',
        '拆出资金', '手续费及佣金',
        '支付给职工', '支付的各项税费',
        '投资活动现金', '收回投资',
        '处置固定资产', '处置子公司',
        '投资支付', '筹资活动',
        '汇率变动', '现金及现金等价物',
        '现金等价物余额'
        ]

    # 提取现金流量表表格
    cscf_tables = extract_table_for_rows(key, 50,
        min_match_number=0.3*len(row_keywords),
        required_line_keywords=['合并现金流量表'],
        invalid_line_keywords=['母公司现金流量表'],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=['变动比例', '调整', '变更'],
        prefix_pages=0, post_pages=3)
    
    # 尝试其他关键词提取
    if len(cscf_tables) == 0:
        cscf_tables = extract_table_for_rows(key, 50,
        min_match_number=0.3*len(row_keywords),
        required_line_keywords=['现金流量表'],
        invalid_line_keywords=['母公司现金流量表'],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=['变动比例', '调整', '变更'],
        prefix_pages=0, post_pages=3)
    
    # 排序表格
    cscf_tables = sort_tables(cscf_tables)

    # 移除重叠表格
    filtered_tables = remove_overlap_tables(cscf_tables,
        valid_overlap_words=['净额', '人民币'])
    # 移除同一页的表格
    filtered_tables = remove_tables_same_page_by_keywords(filtered_tables, row_keywords)
    # 移除跨页表格
    filtered_tables = remove_tables_over_pages(filtered_tables)

    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print(table.page, '*'*30)
            print(table.df)

    # 获取现金流量表路径并保存
    cscf_path = get_pdf_table_path(key)['cscf_info']
    tables_to_file(filtered_tables, cscf_path)


# 合并利润表
# 2022-06-14__上海医药集团股份有限公司__601607__上海医药__2021年__年度报告.pdf 为图片
# 2020-03-26__丽珠医药集团股份有限公司__000513__丽珠集团__2019年__年度报告.pdf 表格无法识别
# 提取利润表信息函数
def extract_cis_info(key):
    logger.info('Extract cis info for {}'.format(key))

    # 利润表关键词
    row_keywords = [
        '营业总收入', '营业收入', '利息收入', '已赚保费',
        '手续费及佣金收入', '营业总成本', '营业成本', '利息支出',
        '保单红利支出', '分保费用', '营业税金及附加', '销售费用',
        '管理费用', '研发费用', '财务费用', '利息费用',
        '以摊余成本计量', '汇兑收益', '净敞口套期收益', '公允价值变动收益',
        '营业外收入', '营业外支出', '利润总额', '所得税费用',
        '少数股东损益', '其他综合收益的税后净额', '收益的税后净额', '不能重分类进损益',
        '权益法下可转损益', '其他债权投资公允价值', '可供出售金融资产', '金融资产重分类计入',
        '外币财务报表', '归属于少数股东的', 
        '归属于少数股东的',
        '基本每股收益', '稀释每股收益']
    # 提取利润表表格
    cis_tables = extract_table_for_rows(key, int(1.5*len(row_keywords)),
        min_match_number=0.3*len(row_keywords),
        required_line_keywords=['利润表'],
        invalid_line_keywords=['母公司利润表'],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=['变动比例', '变更', '调整'],
        prefix_pages=0, post_pages=3)
    
    # 排序表格
    filtered_tables = sort_tables(cis_tables)
    # 删除母公司相关表格
    filtered_tables = remove_overlap_tables(filtered_tables,
        valid_overlap_words=['利息收入', '项目'])
    # 删除没过滤掉的表格
    filtered_tables = remove_tables_same_page_by_keywords(filtered_tables, row_keywords)
    # 删除跨页的表格
    filtered_tables = remove_tables_over_pages(filtered_tables)

    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print('*'*50, table.page)
            print(table.df)
    # 获取利润表路径并保存
    cis_path = get_pdf_table_path(key)['cis_info']
    tables_to_file(filtered_tables, cis_path)


# 提取研发信息函数
def extract_dev_info(key):
    logger.info('Extract dev info for {}'.format(key))

    # 研发信息关键词
    row_keywords = [
        '研发人员数量', '研发人员的数量']
    
    # 提取研发信息表格
    dev_tables = extract_table_for_rows(key, int(1.5*len(row_keywords)),
        min_match_number=0.2*len(row_keywords),
        required_line_keywords=['研发人员数量', '研发人员的数量'],
        invalid_line_keywords=[],
        required_post_keywords=row_keywords,
        invalid_pre_keywords=[],
        invalid_post_keywords=[],
        prefix_pages=0, post_pages=2)
    
    # 排序表格
    filtered_tables = sort_tables(dev_tables)

    # 调试信息
    if DEBUG:
        for table in filtered_tables:
            print('*'*50, table.page)
            print(table.df)
    # 获取研发信息路径并保存
    dev_path = get_pdf_table_path(key)['dev_info']
    tables_to_file(filtered_tables, dev_path)


# 清理信息函数
def clean_info(table_name):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 遍历每个PDF
    for key in list(pdf_info.keys()):
        # 获取表格路径
        table_path = get_pdf_table_path(key)[table_name]
        # 如果文件存在，删除
        if os.path.exists(table_path):
            logger.info('Remove {}'.format(table_path))
            os.remove(table_path)

# 合并信息函数
def merge_info(table_name):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 遍历每个PDF
    for key in list(pdf_info.keys()):
        # 获取表格路径
        table_path = get_pdf_table_path(key)[table_name]
        # 如果文件不存在，从PDF信息中删除
        if not os.path.exists(table_path):
            del pdf_info[key]
            continue
        # 读取表格内容
        with open(table_path, 'r', encoding='utf-8') as f:
            table_content = f.readlines()
        # 将表格内容添加到PDF信息中
        pdf_info[key][table_name] = table_content
    # 保存合并后的信息
    with open(os.path.join(cfg.DATA_PATH, '{}.json'.format(table_name)), 'w', encoding='utf-8') as f:
        json.dump(pdf_info, f, ensure_ascii=False, indent=4)



if __name__ == '__main__':
    from file import load_pdf_tables

    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 获取PDF键列表
    pdf_keys = list(pdf_info.keys())

    # 提取研发信息
    table_name = 'dev_info'
    # 使用多进程池提取信息
    with Pool(processes=32) as pool:
        results = pool.map(extract_dev_info, pdf_keys)
    # 合并信息
    merge_info(table_name)

