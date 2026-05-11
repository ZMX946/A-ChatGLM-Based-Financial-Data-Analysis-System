import os
import json
import re
import pandas as pd
from loguru import logger
from functools import cmp_to_key
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from config import cfg
import re_util


# 下载PDF数据信息并生成pdf_info.json文件
def download_data():
    # 读取PDF文件名列表
    with open(cfg.DATA_PATH + 'test/C-list-pdf-name.txt', 'r', encoding='utf-8') as f:
        pdf_names = [line.strip('\n') for line in f.readlines()]
        print(pdf_names[:10])
    # 构建PDF信息字典
    ds = {}
    for name in pdf_names:
        # 构建PDF文件路径
        pdf_path = os.path.join(cfg.DATA_PATH + 'allpdf', name)
        # 分割文件名获取公司信息
        split = name.split('__')
        ds[name] = {
            'key': name,
            'pdf_path': pdf_path,
            'company': split[1],  # 公司名称
            'code': split[2],     # 股票代码
            'abbr': split[3],     # 公司简称
            'year': split[4]      # 报告年份
        }
    # 保存PDF信息到json文件
    with open(os.path.join(cfg.DATA_PATH, 'pdf_info.json'), 'w', encoding='utf-8') as f:
        json.dump(ds, f, ensure_ascii=False, indent=4)


# 加载测试问题
def load_test_questions():
    # 构建测试问题文件路径
    path = os.path.join(cfg.DATA_PATH, 'test/C-list-question.json')
    # 读取测试问题
    with open(path, 'r', encoding='utf-8') as f:
        test_questions = [json.loads(line) for line in f.readlines()]
    test_questions = test_questions
    return test_questions


# 加载PDF信息
def load_pdf_info():
    # 读取pdf_info.json文件
    with open(os.path.join(cfg.DATA_PATH, 'pdf_info.json'), 'r', encoding='utf-8') as f:
        pdf_info = json.load(f)
    # 复制PDF信息到新字典
    part = {}
    for k, v in list(pdf_info.items()):
        part[k] = v
    return part


# 根据key获取原始PDF路径
def get_raw_pdf_path(key):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 返回PDF路径
    return pdf_info[key]['pdf_path']



# 加载所有表格数据
def load_total_tables():
    # 定义表格类型和对应文件路径
    key_and_paths = [
        ('basic_info', os.path.join(cfg.DATA_PATH, 'basic_info.json')),       # 基本信息
        ('employee_info', os.path.join(cfg.DATA_PATH, 'employee_info.json')), # 员工信息
        ('cbs_info', os.path.join(cfg.DATA_PATH, 'cbs_info.json')),           # 资产负债表
        ('cscf_info', os.path.join(cfg.DATA_PATH, 'cscf_info.json')),         # 现金流量表
        ('cis_info', os.path.join(cfg.DATA_PATH, 'cis_info.json')),           # 利润表
        ('dev_info', os.path.join(cfg.DATA_PATH, 'dev_info.json')),           # 研发信息
    ]
    # 加载所有表格数据
    tables = {}
    for key, path in key_and_paths:
        with open(path, 'r', encoding='utf-8') as f:
            tables[key] = json.load(f)
    return tables


# 获取PDF表格文件路径
def get_pdf_table_path(key):
    # 构建各类型表格的文件路径
    path = {
        'basic_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'basic_info.txt'),
        'employee_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'employee_info.txt'),
        'cbs_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'cbs_info.txt'),
        'cscf_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'cscf_info.txt'),
        'cis_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'cis_info.txt'),
        'dev_info': os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'dev_info.txt'),
    }
    return path


# 加载指定PDF的表格数据
def load_pdf_tables(key, all_tables):
    # 存储加载的表格数据
    tables = {}
    # 遍历所有表格类型
    for k, v in all_tables.items():
        # 检查当前PDF是否有对应表格数据
        if key in v.keys() and k in v[key]:
            # 获取表格数据
            lines = v[key][k]
            # 处理表格中的数字
            lines = [re_util.sep_numbers(line) for line in lines]
            tables[k] = lines
        else:
            # 记录警告信息
            logger.warning('{} not in {}'.format(key, k))
            tables[k] = []
    return tables


# 将基本信息表格转换为元组格式
def basic_info_to_tuple(year, table_lines):
    # 存储转换后的元组
    tuples = []
    # 遍历表格行
    for line in table_lines:
        # 跳过包含页码的行
        if 'page' in line:
            continue
        # 分割行数据
        line = line.strip('\n').split('|')
        line_text = []
        # 处理行中的每个元素
        for sp in line:
            # 跳过空元素
            if sp == '':
                continue
            # 移除空格和引号
            sp = sp.replace(' ', '').replace('"', '')
            # 跳过重复元素
            if len(line_text) >= 1 and line_text[-1] == sp:
                continue
            line_text.append(sp)
        # 处理非空行
        if len(line_text) >= 1:
            # 提取行名
            row_name = line_text[0]
            # 移除括号内容
            row_name = re.sub('[(（].*[）)]', '', row_name)
            # 移除"公司"和"的"等关键词
            row_name = re.sub('(公司|的)', '', row_name)
            # row_name = '"{}"'.format(row_name)
        # 根据行长度构建元组
        if len(line_text) == 1:
            tuples.append(('basic_info', year, row_name, ''))
        elif len(line_text) == 2:
            tuples.append(('basic_info', year, row_name, line_text[1]))
        elif len(line_text) == 3:
            tuples.append(('basic_info', year, row_name, '|'.join(line_text[1:])))
        elif len(line_text) >= 4:
            tuples.append(('basic_info', year, row_name, line_text[1]))
            tuples.append(('basic_info', year, line_text[2], line_text[3]))
    return tuples


# 将员工信息表格转换为元组格式
def employee_info_to_tuple(year, table_lines):
    # 存储转换后的元组
    tuples = []
    # 遍历表格行
    for line in table_lines:
        # 跳过包含页码的行
        if 'page' in line:
            continue
        # 分割行数据
        line = line.strip('\n').split('|')
        line_text = []
        # 处理行中的每个元素
        for sp in line:
            # 跳过空元素
            if sp == '':
                continue
            # 移除空格和逗号
            sp = re.sub('[ ,]', '', sp)
            # 移除"人"单位
            sp = re.sub('[(（]人[）)]', '', sp)
            # 跳过重复元素
            if len(line_text) >= 1 and line_text[-1] == sp:
                continue
            line_text.append(sp)
        # 处理包含至少两个元素的行
        if len(line_text) >= 2:
            try:
                # 尝试将第二个元素转换为数字
                number = float(line_text[1])
                row_name = line_text[0]
                tuples.append(('employee_info', year, row_name, line_text[1]+'人'))
            except:
                continue
    return tuples


# 将研发信息表格转换为元组格式
def dev_info_to_tuple(year, table_lines):
    # 存储转换后的元组
    tuples = []
    # 遍历表格行
    for line in table_lines:
        # 跳过包含页码的行
        if 'page' in line:
            continue
        # 只处理包含"研发人员"的行
        if not '研发人员' in line:
            continue
        # 分割行数据
        line = line.strip('\n').split('|')
        line_text = []
        # 处理行中的每个元素
        for sp in line:
            # 跳过空元素
            if sp == '':
                continue
            # 移除空格和逗号
            sp = re.sub('[ ,]', '', sp)
            # 移除"人"单位
            sp = re.sub('[(（]人[）)]', '', sp)
            # 跳过重复元素
            if len(line_text) >= 1 and line_text[-1] == sp:
                continue
            line_text.append(sp)
        # 处理包含至少两个元素的行
        if len(line_text) >= 2:
            tuples.append(('dev_info', year, line_text[0], line_text[1]+'人'))
    return tuples


# 获取表格数据的单位
def get_unit(pdf_key, table):
    # 默认单位为1
    unit = 1
    # 如果表格为空，返回默认单位
    if len(table) == 0:
        return unit
    # 获取表格第一行的页码
    page_num = table[0].strip().split('|')[1]
    # 加载PDF纯文本
    pages = load_pdf_pure_text(pdf_key)
    # 遍历所有页面
    for idx, page_item in enumerate(pages):
        # 找到对应页码的页面
        if str(page_item['page']) == page_num:
            # 获取前一页的最后10行
            last_page_lines = []
            if idx > 0:
                last_page_lines = pages[idx-1]['text'].split('\n')[-10:]
            # 获取当前页面的所有行
            current_page_lines = page_item['text'].split('\n')
            # 搜索单位信息
            search_string = None
            for line in last_page_lines + current_page_lines:
                # 查找单位信息
                re_unit = re.findall('单位\s*[:：；].{0,3}元', line) + \
                    re.findall('人民币.{0,3}元', line)
                if len(re_unit) != 0:
                    search_string = re_unit[0]
                    break
            # 根据搜索结果确定单位
            if search_string is not None:
                if '百万' in search_string:
                    unit = 1000000
                elif '万' in search_string:
                    unit = 10000
                elif '千' in search_string:
                    unit = 1000
                else:
                    pass
            else:
                print('cannot find unit for key {} page {}'.format(pdf_key, page_num))
                print(page_item['text'])

            if unit != 1:
                print(pdf_key)
                print(search_string)
                print(page_item['text'])
            break
    if unit != 1:
        logger.info('{}的单位是{}'.format(pdf_key, unit))
    return unit


# 将财务报表表格转换为元组格式
def fs_info_to_tuple(pdf_key, table_name, year, table_lines):
    # 获取表格单位
    unit = get_unit(pdf_key, table_lines)
    # print('table name and unit ', table_name, unit)
    # 存储转换后的元组
    tuples = []
    page_id = None
    # 遍历表格行
    for line in table_lines:
        # 处理页码信息
        if 'page' in line:
            page_id = line.split('page')[1]
            continue
        # 分割行数据
        line = line.strip('\n').split('|')
        line_text = []
        # 处理行中的每个元素
        for sp in line:
            # 跳过空元素
            if sp == '':
                continue
            # 移除空格和逗号
            sp = re.sub('[ ,]', '', sp)
            # 跳过重复元素
            if len(line_text) >= 1 and line_text[-1] == sp:
                continue
            line_text.append(sp)
        # 跳过只有一个元素的行
        if len(line_text) == 1:
            continue
        # 处理包含至少两个元素的行
        if len(line_text) >= 2:
            # 提取行名
            row_name = line_text[0]
            # 清理行名
            row_name = re.sub('[\d \n\.．]', '', line[0])
            row_name = re.sub('（[一二三四五六七八九十]）', '', row_name)
            row_name = re.sub('\([一二三四五六七八九十]\)', '', row_name)
            row_name = re.sub('[一二三四五六七八九十][、.]', '', row_name)
            row_name = re.sub('其中：', '', row_name)
            row_name = re.sub('[加减]：', '', row_name)
            row_name = re.sub('（.*）', '', row_name)
            row_name = re.sub('\(.*\)', '', row_name)

            # 跳过空行名
            if row_name == '':
                continue

            # 处理行值
            row_values = []
            for value in line_text[1:]:
                # 跳过空值和破折号
                if value == '' or value == '-':
                    continue
                # 处理数字值
                if set(value).issubset(set('0123456789.,-')):
                    try:
                        # 检查是否为有效数字
                        if re_util.is_valid_number(value):
                            # 应用单位并格式化
                            row_values.append('{:.2f}元'.format(float(value)*unit))
                    except:
                        # 记录错误信息
                        logger.error('Invalid value {} {} {}'.format(value, pdf_key, table_name))
                        row_values.append(value + '元')
            # print(line_text)
            # print(row_values, '----')
            # 根据值的数量构建元组
            if len(row_values) == 1:
                # logger.warning('Invalid line(2 values) {} in {} {}'.format(line_text, table_name, year))
                tuples.append((table_name, year, row_name, row_values[0]))
            elif len(row_values) == 2:
                # 当前年份和上一年份
                tuples.append((table_name, year, row_name, row_values[0]))
                tuples.append((table_name, str(int(year)-1), row_name, row_values[1]))
            elif len(row_values) >= 3:
                # 通常财务报表会有三年数据，取最近两年
                tuples.append((table_name, year, row_name, row_values[1]))
                tuples.append((table_name, str(int(year)-1), row_name, row_values[2]))
    return tuples


# 根据表格类型选择对应的转换函数
def table_to_tuples(pdf_key, year, table_name, table_lines):
    # 根据表格类型调用不同的转换函数
    if table_name == 'basic_info':
        return basic_info_to_tuple(year, table_lines)
    elif table_name == 'employee_info':
        return employee_info_to_tuple(year, table_lines)
    elif table_name == 'dev_info':
        return dev_info_to_tuple(year, table_lines)
    else:
        # 财务报表表格
        return fs_info_to_tuple(pdf_key, table_name, year, table_lines)


# 加载指定公司和年份的表格数据
def load_tables_of_years(company, years, pdf_tables, pdf_info):
    # 存储表格数据
    table = []
    # 遍历所有年份
    for year in years:
        # 移除年份中的"年"字
        year = year.replace('年', '')
        pdf_key = None
        # 查找对应公司和年份的PDF
        for k, v in pdf_info.items():
            if v['company'] == company and year in v['year']:
                pdf_key = k
        # 如果找不到对应PDF，记录错误信息
        if pdf_key is None:
            logger.error('Cannot find pdf key for {} {}'.format(company, year))
            continue
        # 加载PDF表格
        year_tables = load_pdf_tables(pdf_key, pdf_tables)
        # 转换表格数据
        for table_name, table_lines in year_tables.items():
            table.extend(table_to_tuples(pdf_key, year, table_name, table_lines))

    # 定义行名别名
    alias = {
        '在职员工的数量合计': '职工总人数',
        '负债合计': '总负债',
        '资产总计': '总资产',
        '流动负债合计': '流动负债',
        '非流动负债合计': '非流动负债',
        '流动资产合计': '流动资产',
        '非流动资产合计': '非流动资产'
    }
    # 构建新表格，包含别名
    new_table = []
    for row in table:
        table_name, row_year, row_name, row_value = row
        # 添加原始行
        new_table.append((table_name, row_year, row_name, row_value))
        # 如果行名有别名，添加别名行
        if row_name in alias:
            new_table.append((table_name, row_year, alias[row_name], row_value))
    
    return new_table


# 将表格行转换为DataFrame
def table_to_dataframe(table_rows):
    # 创建DataFrame
    df = pd.DataFrame(table_rows, columns=['table_name', 'row_year', 'row_name', 'row_value'])
    # 将年份转换为数值类型
    df['row_year'] = pd.to_numeric(df['row_year'])
    # 去重
    df.drop_duplicates(inplace=True)
    # 按行名和年份排序
    df.sort_values(by=['row_name', 'row_year'], inplace=True)
    return df


# 在表格中添加增长率信息
def add_growth_rate_in_table(table_rows):
    # 转换为DataFrame
    df = table_to_dataframe(table_rows)
    # 存储新增的行
    added_rows = []
    # 遍历所有行
    for idx, (index, row) in enumerate(df.iterrows()):
        # 获取上一行
        last_row = df.iloc[idx-1]
        # 检查是否为同一行名且年份连续
        if last_row['row_name'] == row['row_name'] and last_row['row_year'] == row['row_year'] -1:
            # 提取数值
            last_values = re_util.find_numbers(last_row['row_value'])
            current_values = re_util.find_numbers(row['row_value'])
            # 计算增长率
            if len(last_values) > 0 and len(current_values) > 0:
                if last_values[0] != 0:
                    growth_rate = (current_values[0]-last_values[0])/last_values[0] * 100
                    added_rows.append([row['table_name'], str(row['row_year']), row['row_name'] + '增长率', '{:.2f}%'.format(growth_rate)])
    # 合并原始行和新增行
    merged_rows = table_rows + added_rows
    return merged_rows


# 在表格中添加文本比较信息
def add_text_compare_in_table(table_rows):
    # 转换为DataFrame
    df = table_to_dataframe(table_rows)
    # 存储新增的行
    added_rows = []
    # 遍历所有行
    for idx, (index, row) in enumerate(df.iterrows()):
        # 跳过第一行
        if idx == 0:
            continue

        # 获取上一行
        last_row = df.iloc[idx-1]
        # 检查是否为同一行名
        if last_row['row_name'] == row['row_name']:
            # 提取数值
            last_values = re_util.find_numbers(last_row['row_value'])
            current_values = re_util.find_numbers(row['row_value'])
            # 如果都不是数字，进行文本比较
            if len(last_values) == 0 and len(current_values) == 0:
                if row['row_value'] != last_row['row_value']:
                    row_value = '不相同且不同'
                else:
                    row_value = '相同'
                added_rows.append([row['table_name'], '{}与{}相比'.format(row['row_year'], last_row['row_year']),
                    row['row_name'], row_value])
    # 合并原始行和新增行
    merged_rows = table_rows + added_rows
    return merged_rows


# 将表格数据转换为文本
def table_to_text(company, question, table_rows, with_year=True):
    # 存储文本行
    text_lines = []
    # 遍历表格行
    for row in table_rows:
        table_name, row_year, row_name, row_value = row
        
        # 处理基本信息表格
        if table_name == 'basic_info':
            row_value = '"{}"'.format(row_value)
        else:
            row_name = '"{}"'.format(row_name)

        # 处理年份信息
        if not with_year:
            row_year = ''
        else:
            row_year += '年的'
        # 构建文本行
        if row_value in ['相同', '不相同且不同']:
            # print(row_year, row_name, row_value)
            line = '{}的{}{},'.format(row_year, row_name, row_value)
        else:
            if table_name == 'employee_info':
                line = '{}{}有{},'.format(row_year, row_name, row_value)
            else:
                line = '{}{}是{},'.format(row_year, row_name, row_value)
        # 避免重复行
        if line not in text_lines:
            text_lines.append(line)
    # 连接所有文本行
    return ''.join(text_lines)


# 加载PDF文本数据
def load_pdf_text(key):
    # 存储文本数据
    text = []
    # 构建文本文件路径
    text_path = os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'docs.txt')
    # 检查文件是否存在
    if not os.path.exists(text_path):
        logger.warning('{} not exists'.format(text_path))
        return text
    # 读取文本数据
    with open(text_path, 'r', encoding='utf-8') as f:
        text_lines = [json.loads(line) for line in f.readlines()]
    # 过滤有效文本
    text = [line for line in text_lines if \
            'inside' in line and \
            'allrow' in line and \
            line['type'] in ['text', 'excel'] and \
            line['inside'].strip(' ') != '']
    return text


# 将页面数据转换为文本
def page_to_text(page: list):
    # 存储页面文本
    text = ''
    line_index = 0
    # 遍历页面行
    while line_index < len(page):
        # 处理文本行
        if page[line_index]['type'] == 'text':
            text += page[line_index]['inside'] + '\n'
            line_index += 1
        # 处理表格行
        elif page[line_index]['type'] == 'excel':
            table = []
            # 收集表格行
            while line_index < len(page) and page[line_index]['type'] == 'excel':
                table.append(page[line_index])
                line_index += 1
            # 转换表格为文本
            table_text = table_to_text(table)
            text += table_text + '\n'
    return text


# 加载PDF纯文本数据
def load_pdf_pure_text(key):
    # 存储文本行
    text_lines = []
    # 构建纯文本文件路径
    text_path = os.path.join(cfg.DATA_PATH, 'pdf_docs', key, 'pure_content.txt')
    # 检查文件是否存在
    if not os.path.exists(text_path):
        logger.warning('{} not exists'.format(text_path))
        return text_lines
    # 读取纯文本数据
    with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
        try:
            lines = f.readlines()
            text_lines = [json.loads(line) for line in lines]
            # 按页码排序
            text_lines = sorted(text_lines, key=lambda x: x['page'])
            # 检查是否为空
            if len(text_lines) == 0:
                logger.warning('{} is empty'.format(text_path))
        except Exception as e:
            logger.error('Unable to load {}, {}'.format(text_path, e))
    return text_lines


# 加载PDF纯文本数据（从alltxt目录）
def load_pdf_pure_text_alltxt(key):
    # 存储文本行
    text_lines = []
    # 构建文本文件路径
    text_path = os.path.join(cfg.DATA_PATH, 'alltxt', '{}.txt'.format(os.path.splitext(key)[0]))
    # print(text_path)
    # 检查文件是否存在
    if not os.path.exists(text_path):
        logger.warning('{} not exists'.format(text_path))
        return text_lines
    # 读取文本数据
    with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
        raw_lines = [json.loads(line) for line in lines]
        # 处理每行数据
        for line in raw_lines:
            # 检查必要字段
            if 'type' not in line or 'inside' not in line:
                continue
            # 跳过空内容
            if len(line['inside'].replace(' ', '')) ==  0:
                continue
            # 跳过页眉页脚
            if line['type'] in ['页脚', '页眉']:
                continue
            # 处理文本行
            if line['type'] == 'text':
                text_lines.append(line)
            # 处理表格行
            elif line['type'] == 'excel':
                try:
                    row = eval(line['inside'])
                    line['inside'] = '\t'.join(row)
                    text_lines.append(line)
                except:
                    logger.warning('Invalid line {}'.format(line))
            else:
                logger.warning('Invalid line {}'.format(line))

        # 按行号排序
        text_lines = sorted(text_lines, key=lambda x: x['allrow'])

        # 检查是否为空
        if len(text_lines) == 0:
            logger.warning('{} is empty'.format(text_path))
    return text_lines


# 加载PDF页面数据
def load_pdf_pages(key):
    # 加载所有文本行
    all_lines = load_pdf_pure_text_alltxt(key)
    # 存储页面数据
    pages = []
    # 检查是否有数据
    if len(all_lines) == 0:
        return pages
    # 初始化当前页面
    current_page_id = all_lines[0]['page']
    current_page = []
    # 遍历所有行
    for line in all_lines:
        # 如果是当前页面的行
        if line['page'] == current_page_id:
            current_page.append(line)
        else:
            # 完成当前页面，开始新页面
            pages.append('\n'.join([t['inside'] for t in current_page]))
            current_page_id = line['page']
            current_page = [line]
    # 添加最后一页
    pages.append('\n'.join([t['inside'] for t in current_page]))
    return pages


if __name__ == '__main__':
    # 加载PDF信息
    pdf_info = load_pdf_info()

    # 遍历所有PDF
    for key in pdf_info.keys():
        # key = '2021-03-23__苏州科达科技股份有限公司__603660__苏州科达__2020年__年度报告.pdf'
        print(key)
        # 加载PDF页面
        pdf_pages = load_pdf_pages(key)
