# 导入操作系统模块
import os
# 导入JSON处理模块
import json
# 导入深拷贝模块
import copy
# 导入解析模块
import parse
# 导入正则表达式模块
import re
# 导入链式操作模块
from itertools import chain
# 导入日志模块
from loguru import logger
# 导入日期时间模块
from datetime import datetime

# 导入正则工具模块
import re_util
# 导入配置文件
from config import cfg
# 导入表格处理相关函数
from file import load_total_tables
from file import load_tables_of_years
from file import add_growth_rate_in_table
from file import table_to_text, add_text_compare_in_table
from file import load_pdf_info, load_test_questions
# 导入数据库相关函数
from company_table import get_sql_search_cursor, load_company_table
# 导入年报文本召回函数
from recall_report_text import recall_annual_report_texts
# 导入PDF表格召回函数
from recall_report_names import recall_pdf_tables
# 导入ChatGLM微调类
from chatglm_ptuning import ChatGLM_Ptuning
# 导入问题类型处理模块
import type2, type1
# 导入提示词工具模块
import prompt_util
# 导入问题处理工具模块
import question_util
# 导入SQL纠正工具模块
import sql_correct_util


# 问题分类函数
def do_classification(model: ChatGLM_Ptuning):
    # 记录开始分类
    logger.info('Do classfication...')
    # 加载测试问题
    test_questions = load_test_questions()
    
    # 加载PDF信息
    pdf_info = load_pdf_info()

    # 创建分类结果存储目录
    classify_dir = os.path.join(cfg.DATA_PATH, 'classify')
    if not os.path.exists(classify_dir):
        os.mkdir(classify_dir)

    # 处理每个测试问题
    for question in test_questions:
        # 分类结果文件路径
        class_csv = os.path.join(classify_dir, '{}.csv'.format(question['id']))

        # 匹配问题中的公司名称
        mactched_comp_names = question_util.get_match_company_names(question['question'], pdf_info)

        # 记录开始处理问题
        logger.opt(colors=True).info('<blue>Start process question {} {}</>'.format(question['id'], question['question']))
        # 使用模型进行分类
        result = model.classify(question['question'])

        # 特殊情况处理：包含状况、介绍等关键词的问题归为F类
        if re.findall('(状况|简要介绍|简要分析|概述|具体描述|审计意见)', question['question']):
            result = 'F'
        
        # 特殊情况处理：包含定义、含义等关键词的问题归为F类
        if re.findall('(什么是|指什么|什么意思|定义|含义|为什么)', question['question']):
            result = 'F'

        # 特殊情况处理：如果分类为A/B/C/D但没有匹配到公司名称，归为F类
        if result in ['A', 'B', 'C', 'D'] and len(mactched_comp_names) == 0:
            logger.info('AAAA{}'.format(question['question']))
            result = 'F'

        # 特殊情况处理：如果分类为E且匹配到公司名称，归为G类
        if result in ['E'] and len(mactched_comp_names) > 0:
            logger.info('BBBBB{}'.format(question['question']))
            result = 'G'

        # 记录分类结果
        logger.info(result.replace('<', ''))

        # 保存分类结果
        with open(class_csv, 'w', encoding='utf-8') as f:
            save_result = copy.deepcopy(question)
            save_result['class'] = result

            json.dump(save_result, f, ensure_ascii=False)


# 关键词生成函数
def do_gen_keywords(model: ChatGLM_Ptuning):
    # 记录开始生成关键词
    logger.info('Do gen keywords...')
    # 加载测试问题
    test_questions = load_test_questions()

    # 加载PDF信息
    pdf_info = load_pdf_info()

    # 创建关键词存储目录
    keywords_dir = os.path.join(cfg.DATA_PATH, 'keywords')
    if not os.path.exists(keywords_dir):
        os.mkdir(keywords_dir)

    # 处理每个测试问题
    for question in test_questions:
        # 关键词结果文件路径
        keywords_csv = os.path.join(keywords_dir, '{}.csv'.format(question['id']))
        # 记录开始处理问题
        logger.opt(colors=True).info('<blue>Start process question {} {}</>'.format(question['id'], question['question']))
        # 使用模型生成关键词并分割
        result = model.keywords(question['question']).split(',')

        # 记录关键词结果
        logger.info(result)

        # 保存关键词结果
        with open(keywords_csv, 'w', encoding='utf-8') as f:
            save_result = copy.deepcopy(question)
            # 如果关键词为空，使用问题本身作为关键词
            if len(result) == 0:
                logger.warning('问题{}的关键词为空'.format(question['question']))
                result = [question['question']]
            save_result['keywords'] = result

            json.dump(save_result, f, ensure_ascii=False)



# SQL生成函数
def do_sql_generation(model: ChatGLM_Ptuning):
    # 记录开始生成SQL
    logger.info('Do sql generation...')
    # 加载测试问题
    test_questions = load_test_questions()

    # 创建SQL存储目录
    sql_dir = os.path.join(cfg.DATA_PATH, 'sql')
    if not os.path.exists(sql_dir):
        os.mkdir(sql_dir)

    # 处理每个测试问题
    for question in test_questions:

        # SQL结果文件路径
        sql_csv = os.path.join(sql_dir, '{}.csv'.format(question['id']))

        # 初始化SQL变量
        sql = None
        # 分类结果文件路径
        class_csv = os.path.join(cfg.DATA_PATH, 'classify', '{}.csv'.format(question['id']))
        # 如果分类结果文件存在
        if os.path.exists(class_csv):
            # 读取分类结果
            with open(class_csv, 'r', encoding='utf-8') as f:
                class_result = json.load(f)
                question_type = class_result['class']

            # 如果问题类型为E（统计题）
            if question_type == 'E':
                # 记录开始处理问题
                logger.opt(colors=True).info('<blue>Start process question {} {}</>'.format(question['id'], question['question'].replace('<', '')))
                # 使用模型生成SQL
                sql = model.nl2sql(question['question'])
                # 记录生成的SQL
                logger.info(sql.replace('<>', ''))

        # 保存SQL结果
        with open(sql_csv, 'w', encoding='utf-8') as f:
            save_result = copy.deepcopy(question)
            save_result['sql'] = sql
            json.dump(save_result, f, ensure_ascii=False)


# 生成答案函数
def generate_answer(model):
    # 记录开始加载PDF信息
    logger.info('Load pdf info...')
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 加载所有表格
    pdf_tables = load_total_tables()

    # 加载测试问题
    test_questions = load_test_questions()

    # 获取SQL查询游标
    sql_cursor = get_sql_search_cursor()
    # 加载公司表格的列名作为关键词
    key_words = list(load_company_table().columns)
    logger.info('key_words:{}'.format(key_words))

    # 创建答案存储目录
    answer_dir = os.path.join(cfg.DATA_PATH, 'answers')
    if not os.path.exists(answer_dir):
        os.mkdir(answer_dir)

    # 处理每个测试问题
    for question in test_questions:

        # 分类结果文件路径
        class_csv = os.path.join(cfg.DATA_PATH, 'classify', '{}.csv'.format(question['id']))
        # 如果分类结果文件存在
        if os.path.exists(class_csv):
            # 读取分类结果
            with open(class_csv, 'r', encoding='utf-8') as f:
                class_result = json.load(f)
                question_type = class_result['class']
        else:
            # 分类文件不存在，默认为F类
            logger.warning('分类文件不存在!')
            question_type = 'F'

        # 关键词结果文件路径
        keyword_csv = os.path.join(cfg.DATA_PATH, 'keywords', '{}.csv'.format(question['id']))
        # 如果关键词结果文件存在
        if os.path.exists(keyword_csv):
            # 读取关键词结果
            with open(keyword_csv, 'r', encoding='utf-8') as f:
                keyword_result = json.load(f)
                question_keywords = keyword_result['keywords']
        else:
            # 关键词文件不存在，使用空列表
            logger.warning('关键词文件不存在!')
            question_keywords = []

        # 答案文件路径
        answer_csv = os.path.join(answer_dir, '{}.csv'.format(question['id']))
        # 处理问题文本，去除括号
        ori_question = re.sub('[(（）]', '', question['question'])
        
        # 提取问题中的年份
        years = question_util.get_years_of_question(ori_question)
        # 匹配PDF名称
        mactched_pdf_names = question_util.get_match_pdf_names(ori_question, pdf_info)
        # 获取公司名称、简称和代码
        company_abbrs = question_util.get_company_name_and_abbr_code_of_question(mactched_pdf_names, pdf_info)

        # 初始化答案
        answer = '经查询，无法回答{}'.format(ori_question)

        # 如果匹配到公司信息
        if len(company_abbrs) > 0:
            # 获取公司名称、简称和代码
            company = company_abbrs[0][0]
            abbr= company_abbrs[0][1]
            code = company_abbrs[0][2]
            # 确定实际使用的公司名称（优先使用问题中出现的名称）
            real_comp = company if company in ori_question else abbr

        # 记录开始处理问题
        logger.opt(colors=True).info('<blue>Start process question {} {}</>'.format(question['id'], question['question'].replace('<', '')))
        # 记录问题类型
        logger.opt(colors=True).info('<cyan>问题类型{}</>'.format(question_type.replace('<', '')))

        try:
            # 处理基本信息类问题（A/B/C/G类）
            if question_type in ['A', 'B', 'C', 'G']:
                # 不同类型问题对应的表格
                table_dict = {
                    'A': ['basic_info'],  # 基本信息
                    'B': ['employee_info', 'dev_info'],  # 员工信息和研发信息
                    'C': ['cbs_info', 'cscf_info', 'cis_info'],  # 财务报表信息
                    'G': ['basic_info', 'employee_info', 'dev_info', 'cbs_info', 'cscf_info', 'cis_info']  # 综合信息
                }
                # 如果没有匹配到公司信息
                if len(company_abbrs) == 0:
                    logger.warning('匹配到了类别{}, 但是不存在报表'.format(question_type))
                else:
                    # 记录问题关键词
                    logger.info('问题关键词: {}'.format(question_keywords))

                    # 初始化背景信息
                    background = ''
                    # 初始化匹配的表格行
                    tot_matched_rows = []
                    # 处理每个年份
                    for year in years:
                        # 加载对应年份的表格
                        pdf_table = load_tables_of_years(company, [year], pdf_tables, pdf_info)

                        # 添加背景信息
                        background += '已知{}(简称:{},证券代码:{}){}年的资料如下:\n    '.format(company, abbr, code, year)
                        # 初始化匹配的表格行
                        matched_table_rows = []
                        # 处理每个关键词
                        for keyword in question_keywords:
                            # 召回相关表格行
                            matched_table_rows.extend(recall_pdf_tables(keyword, [year], pdf_table, 
                                min_match_number=3, valid_tables=table_dict[question_type]))

                        # 如果没有匹配到表格行，使用对应类型的所有表格
                        if len(matched_table_rows) == 0:
                            for table_row in pdf_table:
                                if table_row[0] in table_dict[question_type]:
                                    matched_table_rows.append(table_row)
                        
                        # 将表格转换为文本
                        table_text = table_to_text(real_comp, ori_question, matched_table_rows, with_year=False)
                        # 添加到背景信息
                        background += table_text
                        background += '\n'

                        # 添加到总匹配表格行
                        tot_matched_rows.extend(matched_table_rows)

                    # 添加文本比较信息
                    tot_matched_rows = add_text_compare_in_table(tot_matched_rows)
                    # 转换为文本
                    tot_text = table_to_text(real_comp, ori_question, tot_matched_rows, with_year=True)

                    # 如果文本中包含比较结果，直接使用
                    if '相同' in tot_text or '不相同且不同' in tot_text:
                        answer = tot_text
                    else:
                        # 生成模型提示词
                        question_for_model = type1.get_prompt(ori_question, company, abbr, years).format(background, ori_question)
                        # 记录提示词长度
                        logger.info('Prompt length {}'.format(len(question_for_model)))
                        # 限制提示词长度
                        if len(question_for_model) > 5120:
                            question_for_model = question_for_model[:5120]
                        # 记录提示词内容
                        logger.info(question_for_model.replace('<', ''))
                        # 使用模型生成答案
                        answer = model(question_for_model)
                    # 记录生成的答案
                    logger.opt(colors=True).info('<magenta>{}</>'.format(answer.replace('<', '')))

            # 处理计算类问题（D类）
            elif question_type == 'D':
                # 如果没有匹配到公司信息
                if len(company_abbrs) == 0:
                    logger.warning('匹配到了类别{}, 但是不存在报表'.format(question_type))
                else:
                    # 记录问题关键词
                    logger.info('问题关键词: {}'.format(question_keywords))

                    # 判断计算类型
                    if type2.is_type2_growth_rate(ori_question):
                        # 增长率计算，需要当前年份和上一年份的数据
                        years_of_table = []
                        for year in years:
                            years_of_table.extend([year, str(int(year)-1)])
                        # 加载对应年份的表格
                        pdf_table = load_tables_of_years(company, years_of_table, pdf_tables, pdf_info)
                        # 添加增长率信息
                        pdf_table = add_growth_rate_in_table(pdf_table)
                    elif type2.is_type2_formula(ori_question):
                        # 公式计算，只需要当前年份的数据
                        pdf_table = load_tables_of_years(company, years, pdf_tables, pdf_info)
                    else:
                        # 无法匹配计算类型
                        logger.error('无法匹配, 该问题既不是增长率也不是公式计算')
                        # 加载对应年份的表格
                        pdf_table = load_tables_of_years(company, years, pdf_tables, pdf_info)

                    # 分解问题，获取步骤问题、关键词、变量名、年份、公式等
                    step_questions, step_keywords, variable_names, step_years, formula, question_formula = type2.get_step_questions(
                        ori_question, ''.join(question_keywords), real_comp, years[0])
                    # 初始化步骤答案和变量值
                    step_answers = []
                    variable_values = []
                    # 如果有步骤问题
                    if len(step_questions) > 0:
                        # 处理每个步骤
                        for step_question, step_keyword, step_year in zip(step_questions, step_keywords, step_years):
                            # 如果关键词为空
                            if len(step_keyword) == 0:
                                logger.error('关键词为空')

                            # 初始化背景信息
                            background = '已知{}{}年的资料如下:\n'.format(real_comp, step_year)
                            
                            # 召回相关表格行
                            matched_table_rows = recall_pdf_tables(step_keyword, [step_year], pdf_table, 
                                min_match_number=3, top_k=5)
                            # 如果没有匹配到表格行，降低匹配阈值
                            if len(matched_table_rows) == 0:
                                logger.warning('无法匹配keyword {}, 尝试不设置限制'.format(step_keyword))
                                matched_table_rows = recall_pdf_tables(step_keyword, [step_year], pdf_table, 
                                min_match_number=2, top_k=None)
                            # 如果仍然没有匹配到表格行，进一步降低匹配阈值
                            if len(matched_table_rows) == 0:
                                logger.error('仍然无法匹配keyword {}'.format(step_keyword))
                                matched_table_rows = recall_pdf_tables(step_keyword, [step_year], pdf_table, 
                                min_match_number=0, top_k=10)
                            
                            # 将表格转换为文本
                            table_text = table_to_text(real_comp, ori_question, matched_table_rows, with_year=False)
                            # 如果文本不为空，添加到背景信息
                            if table_text != '':
                                background += table_text

                            # 生成模型提示词
                            question_for_model = prompt_util.get_prompt_single_question(ori_question, real_comp, step_year).format(background, step_question)
                            # 记录提示词内容
                            logger.opt(colors=True).info('<cyan>{}</>'.format(question_for_model.replace('<', '')))
                            # 使用模型生成步骤答案
                            step_answer = model(question_for_model)
                            # 从答案中提取变量值
                            variable_value = type2.get_variable_value_from_answer(step_answer)
                            # 如果提取到变量值，添加到列表
                            if variable_value is not None:
                                step_answers.append(step_answer)
                                variable_values.append(variable_value)
                            # 记录步骤答案和变量值
                            logger.opt(colors=True).info('<green>{}</><red>{}</>'.format(step_answer.replace('<', ''), variable_value))
                    # 如果步骤问题和变量值数量匹配
                    if len(step_questions) == len(variable_values):
                        # 替换公式中的变量
                        for name, value in zip(variable_names, variable_values):
                            formula = formula.replace(name, value)
                        # 计算结果
                        result = None
                        try:
                            result = eval(formula)
                        except:
                            logger.error('Eval formula {} failed'.format(formula))
                        # 如果计算成功
                        if result is not None:
                            # 生成最终答案
                            answer = ''.join(step_answers)
                            answer += question_formula
                            answer += '得出结果{:.2f}({:.2f}%)'.format(result, result*100)
                            # 记录最终答案
                            logger.opt(colors=True).info('<magenta>{}</>'.format(answer.replace('<', '')))

            # 处理统计类问题（E类）
            elif question_type == 'E':
                logger.info('这是个统计题')
                # SQL结果文件路径
                sql_csv = os.path.join(cfg.DATA_PATH, 'sql', '{}.csv'.format(question['id']))
                # 如果SQL结果文件存在
                if os.path.exists(sql_csv):
                    # 读取SQL结果
                    with open(sql_csv, 'r', encoding='utf-8') as f:
                        sql_result = json.load(f)
                        sql = sql_result['sql']
                    # 如果SQL不为空
                    if sql is not None:
                        # 替换SQL中的字段名
                        sql = sql.replace('总资产', '资产总计')
                        sql = sql.replace('总负债', '负债合计')
                        sql = sql.replace('资产总额', '资产总计')
                        sql = sql.replace('其余资产', '其他流动资产')
                        sql = sql.replace('公司注册地址', '注册地址')
                        # 纠正SQL中的数字
                        sql = sql_correct_util.correct_sql_number(sql, ori_question)
                        # 执行SQL查询
                        answer, exec_log = sql_correct_util.exc_sql(ori_question, sql, sql_cursor)

                        # 如果查询失败
                        if answer is None:
                            # 尝试修复SQL
                            try:
                                # 如果是字段不存在的错误
                                if 'no such column' in exec_log:
                                    # 纠正SQL字段
                                    sql = sql_correct_util.correct_sql_field(sql, ori_question, model)
                                    # 重新执行查询
                                    answer, _ = sql_correct_util.exc_sql(ori_question, sql, sql_cursor)
                                else:
                                    # 记录纠正前的SQL
                                    logger.info('模型纠正前sql：{}'.format(sql.replace('<>', '')))
                                    # 使用模型纠正SQL
                                    correct_sql_answer = model(prompt_util.prompt_sql_correct.format(key_words, sql, str(e)))
                                    # 记录纠正结果
                                    logger.info('模型纠正sql结果：{}'.format(correct_sql_answer.replace('<>', '')))
                                    # 提取SQL
                                    sql_result = re.findall('```sql([\s\S]+)```', correct_sql_answer)
                                    if len(sql_result) > 0:
                                        sql = sql_result[0].replace('\n','').strip()
                                    # 记录纠正后的SQL
                                    logger.info('模型纠正后sql：{}'.format(sql.replace('<>', '')))
                                    # 重新执行查询
                                    answer, _ = sql_correct_util.exc_sql(ori_question, sql, sql_cursor)
                            except Exception as e:
                                # 记录纠正错误
                                logger.error('纠正SQL[{}]错误! {}'.format(sql.replace('<>', ''), e))

                        # 记录SQL和查询结果
                        logger.opt(colors=True).info('<green>{}</>'.format(sql.replace('<>', '')))
                        logger.opt(colors=True).info('<magenta>{}</>'.format(str(answer).replace('<>', '')))

            # 处理开放性问题（F类）
            elif question_type == 'F':
                # 如果问题中没有年份
                if len(years) == 0:
                    logger.warning('匹配到Type3-2')
                    # 直接使用模型回答
                    answer = model(ori_question)
                    # 记录答案
                    logger.opt(colors=True).info('<magenta>{}</>'.format(answer.replace('<', '')))
                # 如果问题中有年份但没有匹配到公司信息
                elif len(company_abbrs) == 0:
                    logger.warning('问题存在年份, 但没有匹配的年报')
                else:
                    # 解析问题关键词
                    anoy_question, _ = question_util.parse_question_keywords(model, ori_question, real_comp, years)
                    # 记录问题关键词
                    logger.info('问题关键词: {}'.format(question_keywords))
                    # 加载对应年份的表格
                    pdf_table = load_tables_of_years(company, years, pdf_tables, pdf_info)

                    # 初始化背景信息
                    background = '***************{}{}年年报***************\n'.format(
                        real_comp, years[0])
                    # 召回年报文本
                    matched_text = recall_annual_report_texts(model, anoy_question, ''.join(question_keywords), 
                        mactched_pdf_names[0], None)
                    # 添加文本片段到背景信息
                    for block_idx, text_block in enumerate(matched_text):
                        background += '{}片段:{}{}\n'.format('-'*15, block_idx+1, '-'*15)
                        background += text_block
                        background += '\n'
                    # 生成模型提示词
                    question_for_model = prompt_util.prompt_question_tp31.format(
                        background, ori_question, ''.join(question_keywords),
                        ''.join(question_keywords), ''.join(question_keywords))

                    # 记录提示词长度
                    logger.info('Prompt length {}'.format(len(question_for_model)))
                    # 限制提示词长度
                    if len(question_for_model) > 5120:
                        question_for_model = question_for_model[:5120]
                    # 记录提示词内容
                    logger.info(question_for_model.replace('<', ''))
                    # 使用模型生成答案
                    answer = model(question_for_model)
                    # 记录答案长度
                    logger.info('Answer length {}'.format(len(answer)))
                    # 记录答案内容
                    logger.opt(colors=True).info('<magenta>{}</>'.format(answer.replace('<', '')))
        except Exception as e:
            # 记录错误
            print(e)

        # 保存答案
        result = copy.deepcopy(question)
        if answer is not None:
            result['answer'] = answer
        else:
            # 无法回答的情况
            logger.error('问题无法找到类别, 无法回答')
            result['answer'] = ''
        
        # 写入答案文件
        with open(answer_csv, 'w', encoding='utf-8') as f:
            try:
                json.dump(result, f, ensure_ascii=False)
            except:
                # 如果写入失败，使用空答案
                result['answer'] = ''
                json.dump(result, f, ensure_ascii=False)


# 生成最终答案文件函数
def make_answer():
    # 初始化答案列表
    answers = []

    # 加载测试问题
    test_questions = load_test_questions()

    # 答案存储目录
    answer_dir = os.path.join(cfg.DATA_PATH, 'answers')

    # 处理每个测试问题
    for question in test_questions:
        # 答案文件路径
        answer_csv = os.path.join(answer_dir, '{}.csv'.format(question['id']))
        # 如果答案文件存在
        if os.path.exists(answer_csv):
            # 读取答案
            with open(answer_csv, 'r', encoding='utf-8') as f:
                answer = json.load(f)
                question = answer
        else:
            # 答案文件不存在，使用空答案
            question['answer'] = ''

        # 重写答案（可能进行格式化等处理）
        question['answer'] = re_util.rewrite_answer(question['answer'])
        # 添加到答案列表
        answers.append(question)
    
    # 生成结果文件路径
    save_path = os.path.join(cfg.DATA_PATH, 'result_{}.json'.format(datetime.now().strftime('%Y%m%d')))
    
    # 写入结果文件
    with open(save_path, 'w', encoding='utf-8') as f:
        for answer in answers:
            try:
                # 序列化答案并写入
                line = json.dumps(answer, ensure_ascii=False).encode('utf-8').decode() + '\n'
            except:
                # 如果序列化失败，使用空答案
                answer['answer'] = ''
                line = json.dumps(answer, ensure_ascii=False).encode('utf-8').decode() + '\n'
            f.write(line)
