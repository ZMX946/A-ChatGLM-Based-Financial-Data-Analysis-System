# 导入正则表达式模块
import re
# 导入操作系统模块
import os
# 导入计数器模块
from collections import Counter
# 导入JSON处理模块
import json
# 导入SQLite3模块
import sqlite3
# 导入numpy库
import numpy as np
# 导入pandas库
import pandas as pd

# 导入配置文件
from config import cfg
# 导入文件操作函数
from file import load_pdf_info, load_tables_of_years
from file import load_total_tables



# 计算表格键函数
def count_table_keys():
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 加载所有表格
    all_tables = load_total_tables()
    
    # 初始化键列表
    all_keys = []

    # 遍历每个PDF
    for pdf_key, pdf_item in list(pdf_info.items()):
        # 获取公司名称
        company = pdf_item['company']
        # 获取年份
        year = pdf_item['year'].replace('年', '')
        # 加载对应年份的表格
        table = load_tables_of_years(company, [year], all_tables, pdf_info)

        # 提取所有行名
        row_names = list(set([t[2] for t in table]))

        # 添加到键列表
        all_keys.extend(row_names)
    # 统计键的出现次数
    all_keys = Counter(all_keys)
    # 保存键统计结果
    with open(os.path.join(cfg.DATA_PATH, 'key_count.json'), 'w', encoding='utf-8') as f:
        json.dump(all_keys, f, ensure_ascii=False, indent=4)


# 构建公司总表函数
def build_table(min_ratio=0.1):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 加载所有表格
    all_tables = load_total_tables()

    # 加载键统计结果
    with open(os.path.join(cfg.DATA_PATH, 'key_count.json'), 'r', encoding='utf-8') as f:
        key_count = json.load(f)
    
    # 计算最大出现次数
    max_count = max(key_count.values())
    # 按出现次数排序
    key_count = sorted(key_count.items(), key=lambda x: x[1], reverse=True)
    # 筛选出现次数超过阈值的键
    used_keys = [key for key, count in key_count if count > min_ratio * max_count]

    # 构建列名
    columns = ['公司全称', '年份'] + used_keys
    # 初始化数据字典
    df_dict = {}
    for col in columns:
        df_dict[col] = []
    
    # 遍历每个PDF
    for pdf_key, pdf_item in list(pdf_info.items()):
        # 获取公司名称
        company = pdf_item['company']
        # 获取年份
        year = pdf_item['year'].replace('年', '')
        # 加载对应年份的表格
        table = load_tables_of_years(company, [year], all_tables, pdf_info)
        
        # 添加公司名称和年份
        df_dict['公司全称'].append(company)
        df_dict['年份'].append(year)

        # 处理每个键
        for key in used_keys:
            # 初始化值为NULLVALUE
            value = 'NULLVALUE'
            # 遍历表格行
            for table_name, year, row_name, row_value in table:
                # 跳过年份不匹配的行
                if year != year:
                    continue
                # 找到匹配的键
                if row_name == key:
                    value = row_value
                    break
            # 清理值
            value = value.replace('人', '').replace('元', '').replace(' ', '')
            # 添加到数据字典
            df_dict[key].append(value)
    # 保存为CSV文件
    pd.DataFrame(df_dict).to_csv(os.path.join(cfg.DATA_PATH, 'CompanyTable.csv'), sep='\t', index=False, encoding='utf-8')


# 加载公司表格函数
def load_company_table():
    # 表格文件路径
    df_path = os.path.join(cfg.DATA_PATH, 'CompanyTable.csv')
    # 加载表格数据
    df = pd.read_csv(df_path, sep='\t', encoding='utf-8')

    # 生成键列
    df['key'] = df.apply(lambda t: t['公司全称'] + str(t['年份']), axis=1)

    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 生成公司键列表
    company_keys = [v['company'] + v['year'].replace('年', '').replace(' ', '') for v in pdf_info.values()]
    # 筛选出在PDF信息中的公司
    df = df[df['key'].isin(company_keys)]

    # 删除键列
    del df['key']

    return df


# 列转换为数值函数
def col_to_numeric(t):
    try:
        # 尝试转换为浮点数
        value = float(t)
        # 处理过大的值
        if value > 2**63 - 1:
            return np.nan
        # 处理整数
        elif int(value) == value:
            return int(value)
        # 处理浮点数
        else:
            return float(t)
    except:
        # 转换失败返回NaN
        return np.nan


# 获取SQL搜索游标函数
def get_sql_search_cursor():
    # 创建内存数据库
    conn = sqlite3.connect(':memory:')

    # 加载公司表格
    df = load_company_table()

    # 初始化数据类型字典
    dtypes = {}
    # 遍历每列
    for col in df.columns:
        # 初始化数值计数和总计数
        num_count = 0
        tot_count = 0
        # 遍历列中的每个值
        for v in df[col]:
            # 跳过NULLVALUE
            if v == 'NULLVALUE':
                continue
            # 增加总计数
            tot_count += 1
            # 尝试转换为浮点数
            try:
                number = float(v)
            except ValueError:
                continue
            # 增加数值计数
            num_count += 1
        # 如果超过一半的值是数值，转换为数值类型
        if tot_count > 0 and num_count / tot_count > 0.5:
            print('Find numeric column {}, number count {}, total count {}'.format(col, num_count, tot_count))
            df[col] = df[col].apply(lambda t: col_to_numeric(t)).replace([np.inf, -np.inf], np.nan)
            dtypes[col] = 'REAL'
        else:
            dtypes[col] = 'TEXT'
    
    # 年份列设置为文本类型
    dtypes['年份'] = 'TEXT'
    # 将DataFrame写入数据库
    df.to_sql(name='company_table', con=conn, if_exists='replace', dtype=dtypes)

    # 获取游标
    cursor = conn.cursor()
    return cursor


# 获取搜索结果函数
def get_search_result(cursor, query):
    # 执行查询
    result = cursor.execute(query)
    return result



# 获取中英文键映射函数
def get_cn_en_key_map(model, keys):
    # 内部函数：获取英文键
    def get_en_key(cn_key):
        # 提示词
        prompt = '''
    你的任务是将中文翻译为英文短语。
    注意：
    1. 你只需要回答英文短语，不要进行解释或者回答其他内容。
    2. 尽可能简短的回答。
    3. 你输出的格式是:XXX对应的英文短语是XXXXX。
    -----------------------
    需要翻译的中文为：{}
    '''.format(cn_key)
        # 使用模型生成英文键
        en_key = model(prompt)
        print(en_key)
        # 提取英文部分
        en_key = ' '.join(re.findall('[ a-zA-Z]+', en_key)).strip(' ').split(' ')
        # 处理英文键格式
        en_key = [w[0].upper() + w[1:] for w in en_key if len(w)>1]
        en_key = '_'.join(en_key)
        return en_key
    # 生成所有英文键
    en_keys = [get_en_key(key) for key in keys]
    # 构建映射字典
    key_map = dict(zip(keys, en_keys))
    # 保存映射结果
    with open(os.path.join(cfg.DATA_PATH, 'key_map.json'), 'w', encoding='utf-8') as f:
        json.dump(key_map, f, ensure_ascii=False, indent=4)


# 加载中英文键映射函数
def load_cn_en_key_map():
    # 加载映射文件
    with open(os.path.join(cfg.DATA_PATH, 'key_map.json'), 'r', encoding='utf-8') as f:
        key_map = json.load(f)
    return key_map


# 检查公司表格函数
def check_company_table():
    # 加载公司表格
    df = load_company_table()

    # 生成键列
    df['key'] = df.apply(lambda t: t['公司全称'] + str(t['年份']), axis=1)

    # 加载B类PDF名称
    with open(os.path.join(cfg.DATA_PATH, 'B-pdf-name.txt'), 'r', encoding='utf-8') as f:
        pdf_names = [t.strip() for t in f.readlines()]
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 生成B类PDF键列表
    B_pdf_keys = []
    for pdf_name, pdf_item in pdf_info.items():
        if pdf_name not in pdf_names:
            continue
        B_pdf_keys.append(pdf_item['company'] + pdf_item['year'].replace('年', ''))
    print(B_pdf_keys[:10])
    # df = df[df['key'].isin(B_pdf_keys)]

    # 选择需要的列
    cols = ['公司全称', '年份', '其他非流动资产', '利润总额', '负债合计', '营业成本',
        '注册地址', '流动资产合计', '营业收入', '货币资金', '资产总计']

    # 保存为B类公司表格
    df.loc[:, cols].to_csv(os.path.join(cfg.DATA_PATH, 'B_CompanyTable.csv'), index=False, sep='\t', encoding='utf-8')
 

if __name__ == '__main__':
    # 计算表格键
    count_table_keys()
    # 构建公司总表
    build_table()
