
# 导入正则表达式模块
import re
# 导入日志模块
from loguru import logger
#金额单位：元，金额与元之间无空格。
# 比值、比率问题不需百分号；速动比率、流动比率也不需转化为百分比；其他情况需要。

# 获取计算公式列表函数
def get_formulas():
    # 计算公式列表
    formulas = [
        '研发经费与利润=研发费用/净利润',
        '研发经费与营业收入=研发费用/营业收入',
        '研发人员占职工=研发人员的数量/在职员工的数量合计',
        '研发人员占总职工=研发人员的数量/在职员工的数量合计',
        '研发人员在职工=研发人员的数量/在职员工的数量合计',
        '研发人员所占=研发人员的数量/在职员工的数量合计',
        '流动比率=流动资产合计/流动负债合计',
        '速动比率=(流动资产合计-存货)/流动负债合计',
        '硕士及以上人员占职工=(硕士研究生+博士)/在职员工的数量合计',
        '硕士及以上学历的员工占职工=(硕士研究生+博士)/在职员工的数量合计',
        '硕士及以上学历人员占职工=(硕士研究生+博士)/在职员工的数量合计',
        '研发经费占费用=研发费用/(销售费用+财务费用+管理费用+研发费用)',
        '研发经费在总费用=研发费用/(销售费用+财务费用+管理费用+研发费用)',
        '研发经费占总费用=研发费用/(销售费用+财务费用+管理费用+研发费用)',
        '营业利润率=营业利润/营业收入',
        '资产负债比率=负债合计/资产总计',
        '现金比率=货币资金/流动负债合计',
        '非流动负债比率=非流动负债合计/负债合计',
        '流动负债比率=流动负债合计/负债合计',
        '流动负债的比率=流动负债合计/负债合计',
        '净资产收益率=净利润/净资产',
        '净利润率=净利润/营业收入',
        '营业成本率=营业成本/营业收入',
        '管理费用率=管理费用/营业收入',
        '财务费用率=财务费用/营业收入',
        '毛利率=(营业收入-营业成本)/营业收入',
        '三费比重=(销售费用+管理费用+财务费用)/营业收入',
        '三费（销售费用、管理费用和财务费用）占比=(销售费用+管理费用+财务费用)/营业收入',
        '投资收益占营业收入=投资收益/营业收入',
    ]
    # 分割公式为名称和表达式
    formulas = [t.split('=') for t in formulas]
    return formulas


# 获取增长率计算公式列表函数
def growth_formula():
    # 增长率计算公式列表
    formulas = ['销售费用增长率=(销售费用-上年销售费用)/上年销售费用',
        '财务费用增长率=(财务费用-上年财务费用)/上年财务费用',
        '管理费用增长率=(管理费用-上年管理费用)/上年管理费用',
        '研发费用增长率=(研发费用-上年研发费用)/上年研发费用',
        '负债合计增长率=(负债合计-上年负债合计)上年负债合计',
        '总负债增长率=(总负债-上年总负债)/上年总负债',
        '流动负债增长率=(流动负债-上年流动负债)/上年流动负债',
        '货币资金增长率=(货币资金-上年货币资金)/上年货币资金',
        '固定资产增长率=(固定资产-上年固定资产)/上年固定资产',
        '无形资产增长率=(无形资产-上年无形资产)/上年无形资产',
        '资产总计增长率=(资产总计-上年资产总计)/上年资产总计',
        '投资收益增长率=(投资收益-上年投资收益)/上年投资收益',
        '总资产增长率=(资产总额-上年资产总额)/上年资产总额',
        '营业收入增长率=(营业收入-上年营业收入]/上年营业收入',
        '营业利润增长率=(营业利润-上年营业利润)/上年营业利润',
        '净利润增长率=(净利润-上年净利润)/上年净利润',
        '现金及现金等价物增长率=(现金及现金等价物-上年现金及现金等价物)/上年现金及现金等价物']
    # 分割公式为名称和表达式
    formulas = [t.split('=') for t in formulas]
    return formulas


# 判断是否为增长率类型问题函数
def is_type2_growth_rate(question):
    # 问题不包含年份
    if len(re.findall('\d{4}', question)) == 0:
        return False
    # 问题包含"增长率"
    if '增长率' in question:
        return True
    return False


# 判断是否为公式类型问题函数
def is_type2_formula(question):
    # 问题不包含年份
    if len(re.findall('\d{4}', question)) == 0:
        return False
    # 获取计算公式
    formulas = get_formulas()
    # 检查问题是否包含公式名称
    for k, v in formulas:
        if k in question:
            return True
    return False


# 从公式中提取关键词函数
def get_keywords_of_formula(value):
    # 分割公式表达式
    keywords = re.split('[(+-/)]', value)
    # 过滤空字符串
    keywords = [t for t in keywords if len(t) > 0]
    return keywords


# 获取步骤问题函数
def get_step_questions(question, keywords, real_comp, year):
    # 复制问题
    new_question = question
    # 初始化步骤问题列表
    step_questions = []
    # 初始化问题关键词列表
    question_keywords = []
    # 初始化变量名称列表
    variable_names = []
    # 初始化步骤年份列表
    step_years = []
    # 初始化公式
    formula = None
    # 初始化问题公式
    question_formula = None

    # 如果是增长率问题
    if '增长率' in question:
        # 处理关键词
        if keywords == '增长率':
            keywords = new_question
        # 生成问题关键词
        question_keywords = [keywords.replace('增长率', '')] * 2 + [keywords]
        # 生成变量名称
        variable_names = ['A', 'B', 'C']
        # 生成公式
        formula = '(A-B)/B'
        # 生成问题公式
        question_formula = '根据公式，=(-上年)/上年'
        # 查找匹配的增长率公式
        for formula_key, formula_value in growth_formula():
            if formula_key in new_question.replace('的', ''):
                question_formula = '根据公式，{}={},'.format(formula_key, formula_value)
        # 生成步骤年份
        step_years = [year, str(int(year)-1), year]
        # 生成步骤问题
        step_questions.append(new_question.replace('增长率', ''))
        step_questions.append(new_question.replace('增长率', '').replace(year, str(int(year)-1)))
        step_questions.append(new_question)
    else:
        # 获取计算公式
        formulas = get_formulas()
        # 查找匹配的公式
        for k, v in formulas:
            if k in new_question:
                # 提取变量名称
                variable_names = get_keywords_of_formula(v)
                # 保存公式
                formula = v
                # 生成步骤问题
                for name in variable_names:
                    if '人数' in question or '数量' in question or '人员' in question:
                        step_questions.append('{}年{}{}有多少人?如果已知信息没有提供, 你应该回答为0人。'.format(year, real_comp, name))
                    else:
                        step_questions.append('{}年{}的{}是多少元?'.format(year, real_comp, name))
                    
                    # 添加问题关键词
                    question_keywords.append(name)
                    # 添加步骤年份
                    step_years.append(year)
                # 生成问题公式
                question_formula = '根据公式，{}={}'.format(k, v)
                break
    return step_questions, question_keywords, variable_names, step_years, formula, question_formula


# 获取问题公式提示词函数
def get_question_formula_prompt(question):
    # 初始化提示词
    prompt = None
    # 如果是增长率问题
    if '增长率' in question:
        prompt = '问题"{}"中的计算公式是什么?请按照"(XXXX-上年度的XXXX)/上年度的XXXX"的格式写出, 你只需给出公式,不要回答其他内容.'.format(question)
    else:
        # 获取计算公式
        formulas = get_formulas()
        # 查找匹配的公式
        for k, v in formulas:
            if k in question:
                prompt = '问题"{}"中的计算公式是什么? 你只需给出公式,不要回答其他内容.'.format(question)
                break
    return prompt


# 从回答中提取变量值函数
def get_variable_value_from_answer(answer):
    # 提取数字
    numbers = re.findall(r'[+\-\d\.]*', answer)
    # 过滤年份
    numbers = [t for t in numbers if t not in ['2018', '2019', '2020', '2021', '2022']]
    # 按长度排序
    numbers = sorted(numbers, key=lambda x: len(x), reverse=True)
    # 返回最长的数字
    if len(numbers) >= 1:
        return numbers[0]
    else:
        return None


# 获取问题公式函数
def get_question_formula(question):
    # 获取计算公式
    formulas = get_formulas()
    # 初始化公式
    formula = None
    # 查找匹配的公式
    for k, v in formulas:
        if k in question:
            formula = '{}={}'.format(k, v)
    return formula


if __name__ == '__main__':
    # 测试从公式中提取关键词
    print(get_keywords_of_formula('(净利润-上年净利润)/上年净利润'))
