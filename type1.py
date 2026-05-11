# 导入正则表达式模块
import re
# 导入日志模块
from loguru import logger


# 将问题中的公司名称和年份匿名化函数
def anoy_question(question, company, abbr, years):
    # 复制问题
    question_new = question
    # 将公司全称替换为"XX公司"
    if company in question_new:
        question_new = question_new.replace(company, 'XX公司')
    # 将公司简称替换为"XX公司"
    if abbr in question_new:
        question_new = question_new.replace(abbr, 'XX公司')
    # 将所有年份替换为"XXXX"
    for year in years:
        question_new = question_new.replace(year, 'XXXX')
    
    return question_new


# 获取问题相关表格函数
def get_question_related_tables(model, question, company, abbr, years):
    # 匿名化问题
    question_new = anoy_question(question, company, abbr, years)
    # 构建分类问题的提示词
    prompt_classify_question = '''
请问“{}”是属于下面哪个类别的问题?
A: 基本信息查询, 例如证券信息、股票简称、股票代码、外文名称、法定代表人、注册地址、办公地址、公司网址、电子信箱等
B: 公司员工人数统计, 例如员工人数、员工专业、员工教育程度等
C: 财务相关, 例如金额、费用、资产、收入等
D: 以上都不是

例如:
1. XXXX的费用收入是多少元?
输出: C
2. XX公司法定代表人是谁?
输出: A
3. 请简要介绍分析XX公司的XXX情况。
输出: D
4. XX公司硕士人数是什么?
输出: B

你只需要回答编号, 不要回答其他内容.
'''.format(question_new)
    # 使用模型进行分类
    response_classify = model(prompt_classify_question)
    # 类别到表格的映射
    class_map = {
        'A': 'basic_info',
        'B': 'employee_info',
    }
    # 提取分类结果
    classes = re.findall('[A-F]+', response_classify)
    # 转换为相关表格
    related_tables = [class_map[c] for c in classes if c in class_map]
    return related_tables


# 生成提示词函数
def get_prompt(question, company, abbr, years):
    # 确定使用公司全称还是简称
    comp = company if company in question else abbr
    # 如果有多个年份
    if len(years) > 1:
        # 构建多个年份的问题
        added_question = ''
        for i, year in enumerate(years):
            added_question += '{}. {}年的是?\n'.format(i+2, year)
        # 构建提示词
        prompt = '''
{{}}

******************************
请回答下面的问题:
1. {{}}
{}'''.format(added_question)
        
    else:
        # 构建回答格式
        answer_format = '{}年{}的XXXX是XXXX'.format(years[0], comp)
        # 构建提示词
        prompt = """
{{}}

请回答问题: {{}}
注意你的回答应该按照以下要求:
1. 你回答的格式应该是:{}。
2. 你只需要回答问题相关的内容, 不要回答无关内容。
3. 你不需要进行计算。
4. 你的回答只能来源于提供的资料。"""".format(answer_format)

    return prompt
