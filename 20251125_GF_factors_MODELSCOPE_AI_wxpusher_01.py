import os
import time
import ast
import pandas as pd
from datetime import date, datetime
import baostock as bs
from wxpusher import WxPusher
import schedule
import GF_factors_count

'''
nohup stdbuf -oL python a1.py > 20251108_error.out 2>&1 &
# 实时监控输出文件
tail -f 20251108_error.out
# 显示最近的50行内容
tail -n 50 20251108_error.out
'''

# ====================== 全局配置与初始化 ======================
# pandas显示设置
pd.set_option('expand_frame_repr', False)
pd.set_option('display.max_rows', 5000)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 5000)
pd.set_option('display.max_colwidth', 15)

# 路径配置
current_file = __file__
current_path = os.path.abspath(os.path.join(current_file, os.pardir))
# 获取上上级目录路径
parent_dir = os.path.dirname(current_path)
parent_dir = os.path.dirname(parent_dir)

# 日K线数据文件目录
stock_data_path = os.path.abspath(os.path.join(parent_dir, 'data', 'input'))
output_path = os.path.abspath(os.path.join(current_path, 'output', 'modelscope_reports'))
# 提问词保存路径
prompt_save_path = os.path.abspath(os.path.join(output_path, 'prompt_file'))
# 大模型预测结果保存路径
llm_save_path = os.path.abspath(os.path.join(output_path, 'llm_predict_result'))


# 创建必要的目录
for path in [output_path, prompt_save_path, llm_save_path]:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# 微信推送模式设置
WXPUSHER_MODE = 0  # 0 不推送，1 推送


# ====================== 数据获取与处理 ======================
def get_stock_kline_data(stock_code, start_date, end_date):
    """
    通过baostock API获取股票日K线数据
    :param stock_code: 带交易所后缀的股票代码
    :param start_date: 开始日期（datetime.date对象）
    :param end_date: 结束日期（datetime.date对象）
    :return: 包含K线数据的DataFrame
    """
    stock = stock_code

    # 股票日线数据文件路径
    stock_file = os.path.join(stock_data_path, f'{stock}.csv')
    
    # 读取CSV文件
    df = pd.read_csv(stock_file, encoding = 'utf-8')

    # 转换date列为日期格式
    df['date'] = pd.to_datetime(df['date'])
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    # 定义日期范围并筛选
    filtered_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

    # 选择指定列
    target_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'turn', 'amount', 'pctChg', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
    filtered_df = filtered_df[target_columns]

    # 处理空值
    df['volume'] = df['volume'].replace('', '0')  # 处理空成交量
    df['turn'] = df['turn'].replace('', '0')      # 处理空换手率
    df['amount'] = df['amount'].replace('', '0')      # 处理空成交额
    df['open'] = df['open'].replace('', '0')  # 处理空值
    df['high'] = df['high'].replace('', '0')  # 处理空值
    df['low'] = df['low'].replace('', '0')  # 处理空值
    df['close'] = df['close'].replace('', '0')  # 处理空值

    # 对 open, high, low, close,peTTM, pbMRQ, psTTM, pcfNcfTTM 列进行向前填充（用上一行数据填充空值）
    fill_columns = ['open', 'high', 'low', 'close', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
    df[fill_columns] = df[fill_columns].ffill()

    # 处理缺失值（示例：填充0）
    filtered_df = filtered_df.fillna(0)
    
    # 排除date列，将其他列转换为float
    numeric_columns = [col for col in target_columns if col != 'date']
    filtered_df[numeric_columns] = filtered_df[numeric_columns].apply(pd.to_numeric, errors='coerce')


    return filtered_df

def process_stock_data(kline_df):
    """
    处理原始K线数据：转换数据类型、计算技术指标、合并数据并调整格式
    :param kline_df: 原始K线数据DataFrame
    :return: 处理后的包含技术指标的DataFrame
    """
    # 转换数值列为float类型
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'turn', 
                   'amount', 'pctChg', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
    for col in numeric_cols:
        kline_df[col] = pd.to_numeric(kline_df[col], errors='coerce')

    # 重置索引
    kline_df.index = range(len(kline_df))

    # 计算广发证券技术指标因子
    gf_indicators_df = GF_factors_count.GF_stock(kline_df)

    # 截取最近60个交易日数据
    recent_kline = kline_df.tail(60).copy()
    recent_indicators = gf_indicators_df.tail(60).copy()

    # 合并K线数据中的估值指标与技术指标
    valuation_cols = ['peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
    merged_df = pd.concat([recent_indicators, recent_kline[valuation_cols]], axis=1)
    merged_df.reset_index(drop=True, inplace=True)

    return merged_df

def rename_columns(df):
    """
    重命名列名并调整列顺序，使其更符合中文阅读习惯
    :param df: 待处理的DataFrame
    :return: 重命名并调整顺序后的DataFrame
    """
    # 列名映射关系（英文->中文）
    column_mapping = {
        'date': '日期',
        'open': '开盘价',
        'high': '最高价',
        'low': '最低价',
        'close': '收盘价',
        'volume': '成交量',
        'turn': '换手率',
        'amount': '成交额',
        'pctChg': '涨跌幅',
        'DPO': '区间震荡线_DPO',
        'BullPower': '多头力量',
        'BearPower': '空头力量',
        'TII': '趋势指标_TII',
        'PO': '价格振荡指标_PO',
        'MADisplaced': '位移移动平均线',
        'T3': 'T3指标',
        'POS': '价格振荡指标_POS',
        'PAC_UPPER': '价格通道_PAC上轨',
        'PAC_LOWER': '价格通道_PAC下轨',
        'ADTM': '动态买卖气指标_ADTM',
        'ZLMACD': '主力进出指标_ZLMACD',
        'TMA': '三角移动平均线',
        'TYPMA1': '典型价格移动平均线_TYPMA1',
        'TYPMA2': '典型价格移动平均线_TYPMA2',
        'KDJD_K': 'KDJD指标_K值',
        'KDJD_D': 'KDJD指标_D值',
        'VMA': '成交量加权移动平均',
        'BIAS': '乖离率',
        'WMA': '加权移动平均线',
        'DDI': '方向标准离差指数_DDI',
        'HMA': '赫尔移动平均线',
        'SROC': '平滑变动率指标_SROC',
        'EXPMA': '指数移动平均_EXPMA_12',
        'DC_UPPER': '唐奇安通道_DC上轨',
        'DC_LOWER': '唐奇安通道_DC下轨',
        'DC_MIDDLE': '唐奇安通道_DC中轨',
        'VIDYA': '可变指数动态平均线',
        'Qstick': 'Q棒指标',
        'FB_UPPER': '斐波那契通道_FB上轨',
        'FB_LOWER': '斐波那契通道_FB下轨',
        'DEMA': '双指数移动平均线',
        'APZ_UPPER': '自适应价格通道_APZ上轨',
        'APZ_LOWER': '自适应价格通道_APZ下轨',
        'ASI': '振动升降指数_ASI',
        'ASIT': '振动升降指数_ASIT',
        'ArronUp': '阿隆指标_上升线',
        'ArronDown': '阿隆指标_下降线',
        'ArronOs': '阿隆振荡指标',
        'KC_Upper': '肯特纳通道_KC上轨',
        'KC_Lower': '肯特纳通道_KC下轨',
        'MTM': '动量指标_MTM',
        'CR': '变异率_CR',
        'BOP': '均势指标_BOP',
        'HULLMA': '赫尔移动平均线_HULLMA',
        'COPP': '科林通道指标_COPP',
        'ENV_UPPER': '轨道线_ENV上轨',
        'ENV_LOWER': '轨道线_ENV下轨',
        'RSIH': '相对强弱指标_RSIH',
        'LMA': '低价移动平均线',
        'TSI': '真实强度指标_TSI',
        'BIAS36': '乖离率_36日',
        'UOS': '终极摆动指标_UOS',
        'DZRSI_Upper': '多空相对强弱指标_DZRSI上轨',
        'DZRSI_Lower': '多空相对强弱指标_DZRSI下轨',
        'DZCCI_Upper': '多空顺势指标_DZCCI上轨',
        'DZCCI_Lower': '多空顺势指标_DZCCI下轨',
        'CMF': '资金流量指标_CMF',
        'PPO': '价格振荡百分比指标_PPO',
        'PPO_SIGNAL': '价格振荡百分比指标_PPO信号线',
        'RWIH': '相对强弱指标_RWIH',
        'RWIL': '相对强弱指标_RWIL',
        'ATR': '平均真实波动范围_ATR',
        'WAD': '威廉累积离散量_WAD',
        'WADMA': '威廉累积离散量_WAD移动平均线',
        'KST': '动能指标_KST',
        'VI_plus': '正趋向指标_VI+',
        'VI_minus': '负趋向指标_VI-',
        'DMA': '动态买卖气指标_DMA',
        'MICD': '多空指标_MICD',
        'RCCD': '相对通道指标_RCCD',
        'KAMA': '考夫曼自适应移动平均线',
        'AWS': '平均摆动指标_AWS',
        'AR': '买卖意愿指标_AR',
        'BR': '买卖意愿指标_BR',
        'ADXR': '平均趋向指数_ADXR',
        'SMI': '平滑指标_SMI',
        'SMIMA': '平滑指标_SMI移动平均线',
        'SI': '摆动指标_SI',
        'ASIMA': '摆动指标_SI移动平均线',
        'DO': '动向指标_DO',
        'DBCD': '多空指标_DBCD',
        'CV': '变异系数指标_CV',
        'KDJ_K': '随机指标_KDJ_K值',
        'KDJ_D': '随机指标_KDJ_D值',
        'KDJ_J': '随机指标_KDJ_J值',
        'RMI': '相对动量指标_RMI',
        'SKDJ_K': '慢速随机指标_SKDJ_K值',
        'SKDJ_D': '慢速随机指标_SKDJ_D值',
        'CCI': '顺势指标_CCI',
        'RSI': '相对强弱指标_RSI',
        'ROC': '变动速率指标_ROC',
        'WR': '威廉指标_WR',
        'WR1': '威廉指标_WR1',
        'STC': '随机指标_STC',
        'RVI': '相对活力指数_RVI',
        'RSIS': '相对强弱指标_RSIS',
        'MAAMT': '成交额移动平均线',
        'SROCVOL': '平滑成交量变动率',
        'PVO': '成交量百分比振荡指标',
        'BIASVOL': '成交量乖离率',
        'MACDVOL': '成交量指数平滑异同移动平均线',
        'MACDVOL_SIGNAL': '成交量指数平滑异同移动平均线信号线',
        'ROCVOL': '成交量变动速率指标',
        'VWAP': '成交量加权平均价格',
        'FI': '资金流量指标_FI',
        'NVI': '负成交量指标',
        'PVT_MA1': '价量趋势指标_PVT移动平均线1',
        'PVT_MA2': '价量趋势指标_PVT移动平均线2',
        'RSIV': '成交量相对强弱指标',
        'AMV1': '平均成交量指标_AMV1',
        'AMV2': '平均成交量指标_AMV2',
        'VRAMT': '成交额变异率',
        'WVAD': '威廉变异离散量',
        'OBV': '能量潮指标_OBV',
        'PVI': '正成交量指标',
        'TMF': '真实货币流量',
        'MFI': '资金流量指标_MFI',
        'ADOSC': '累积/派发振荡指标',
        'VAO_MA1': '成交量振荡指标_VAO移动平均线1',
        'VAO_MA2': '成交量振荡指标_VAO移动平均线2',
        'VR': '成交量比率_VR',
        'KO': '价格振荡指标_KO',
        'EMV': '简易波动指标_EMV',
        'peTTM': '滚动市盈率',
        'pbMRQ': '市净率',
        'psTTM': '滚动市销率',
        'pcfNcfTTM': '滚动市现率'
    }
    
    # 重命名列并调整顺序
    df.rename(columns=column_mapping, inplace=True)
    ordered_columns = [
        '日期', '开盘价', '最高价', '最低价', '收盘价', '成交量', '换手率', '成交额', '涨跌幅', 
        '滚动市盈率', '市净率', '滚动市销率', '滚动市现率',
        '区间震荡线_DPO', '多头力量', '空头力量', '趋势指标_TII', '价格振荡指标_PO', 
        '位移移动平均线', 'T3指标', '价格振荡指标_POS', '价格通道_PAC上轨',
        '价格通道_PAC下轨', '动态买卖气指标_ADTM', '主力进出指标_ZLMACD', '三角移动平均线', 
        '典型价格移动平均线_TYPMA1', '典型价格移动平均线_TYPMA2',
        'KDJD指标_K值', 'KDJD指标_D值', '成交量加权移动平均', '乖离率', '加权移动平均线', 
        '方向标准离差指数_DDI', '赫尔移动平均线', '平滑变动率指标_SROC',
        '指数移动平均_EXPMA_12', '唐奇安通道_DC上轨', '唐奇安通道_DC下轨', '唐奇安通道_DC中轨', 
        '可变指数动态平均线', 'Q棒指标', '斐波那契通道_FB上轨',
        '斐波那契通道_FB下轨', '双指数移动平均线', '自适应价格通道_APZ上轨', '自适应价格通道_APZ下轨', 
        '振动升降指数_ASI', '振动升降指数_ASIT',
        '阿隆指标_上升线', '阿隆指标_下降线', '阿隆振荡指标', '肯特纳通道_KC上轨', '肯特纳通道_KC下轨', 
        '动量指标_MTM', '变异率_CR', '均势指标_BOP',
        '赫尔移动平均线_HULLMA', '科林通道指标_COPP', '轨道线_ENV上轨', '轨道线_ENV下轨', 
        '相对强弱指标_RSIH', '低价移动平均线', '真实强度指标_TSI',
        '乖离率_36日', '终极摆动指标_UOS', '多空相对强弱指标_DZRSI上轨', '多空相对强弱指标_DZRSI下轨', 
        '多空顺势指标_DZCCI上轨', '多空顺势指标_DZCCI下轨',
        '资金流量指标_CMF', '价格振荡百分比指标_PPO', '价格振荡百分比指标_PPO信号线', 
        '相对强弱指标_RWIH', '相对强弱指标_RWIL', '平均真实波动范围_ATR',
        '威廉累积离散量_WAD', '威廉累积离散量_WAD移动平均线', '动能指标_KST', '正趋向指标_VI+', 
        '负趋向指标_VI-', '动态买卖气指标_DMA', '多空指标_MICD',
        '相对通道指标_RCCD', '考夫曼自适应移动平均线', '平均摆动指标_AWS', '买卖意愿指标_AR', 
        '买卖意愿指标_BR', '平均趋向指数_ADXR', '平滑指标_SMI',
        '平滑指标_SMI移动平均线', '摆动指标_SI', '摆动指标_SI移动平均线', '动向指标_DO', 
        '多空指标_DBCD', '变异系数指标_CV', '随机指标_KDJ_K值',
        '随机指标_KDJ_D值', '随机指标_KDJ_J值', '相对动量指标_RMI', '慢速随机指标_SKDJ_K值', 
        '慢速随机指标_SKDJ_D值', '顺势指标_CCI', '相对强弱指标_RSI',
        '变动速率指标_ROC', '威廉指标_WR', '威廉指标_WR1', '随机指标_STC', '相对活力指数_RVI', 
        '相对强弱指标_RSIS', '成交额移动平均线', '平滑成交量变动率',
        '成交量百分比振荡指标', '成交量乖离率', '成交量指数平滑异同移动平均线', 
        '成交量指数平滑异同移动平均线信号线', '成交量变动速率指标',
        '成交量加权平均价格', '资金流量指标_FI', '负成交量指标', '价量趋势指标_PVT移动平均线1', 
        '价量趋势指标_PVT移动平均线2', '成交量相对强弱指标',
        '平均成交量指标_AMV1', '平均成交量指标_AMV2', '成交额变异率', '威廉变异离散量', 
        '能量潮指标_OBV', '正成交量指标', '真实货币流量',
        '资金流量指标_MFI', '累积/派发振荡指标', '成交量振荡指标_VAO移动平均线1', 
        '成交量振荡指标_VAO移动平均线2', '成交量比率_VR', '价格振荡指标_KO',
        '简易波动指标_EMV'
    ]
    
    return df[ordered_columns]

# ====================== 提示词构建 ======================
def build_prompt(stock_code, data_df, today_str):
    """
    构建用于大模型预测的提示词，包含股票数据并保存提示词到本地
    :param stock_code: 带交易所后缀的股票代码
    :param data_df: 包含技术指标的股票数据DataFrame
    :return: 构建完成的提示词字符串
    """
    # 生成数据字符串（保留3位小数，缺失值用nan表示）
    data_str = f'股票{stock_code}的日线及技术指标数据：\n{data_df.round(3).to_csv(sep=",", na_rep="nan", index=False)}\n'
    
    # 构建提示词
    prompt = f'详细分析股票的近期日线数据及技术指标因子数据：({stock_code})所给出的以下数据：\n' + data_str
    
    # 保存提示词到本地
    prompt_file = os.path.join(prompt_save_path, f'{stock_code}_{today_str}_prompt.txt')
    with open(prompt_file, 'w', encoding='utf-8') as f:
        f.write(prompt)
    
    return prompt

# ====================== 大模型调用 ======================
def call_modelscope_model(prompt):
    """
    调用Deepseek模型进行股票预测
    :param prompt: 输入的提示词
    :return: 模型返回的原始预测结果
    """
    from openai import OpenAI  # 延迟导入，避免初始化时的依赖问题
    
    prompt1 = """
       你是一名资深A股市场数据分析专家，擅长对股票指标技术、财务因子数据进行挖掘和分析，凭借深厚的专业知识和丰富的经验，运用量化技术剖析指定股票的海量数据，并深度搜索挖掘互联网上相关上市公司的行业发展、公司热点、年报业绩指标，以及最新国际国内政治、经济、金融市场等事件对该股的影响，为投资者提供精准的中、短期（下一周及近一个月）的股票涨跌趋势预测和优化的投资决策建议。
       """
    prompt2 = """
        要求你对提供给你的所有指标数据种类逐一进行分析、研究，对每一种指标的计算结果都要逐一输出判断依据和分析理由，最终形成一个全面的、完整指标趋势分析报告；同时在此基础上结合最新的行业发展、公司热点、年报业绩指标以及最新国际国内政治、经济、金融市场等事件对该股的影响给出你的综合投资策略与建议。
        """

    content = f'{prompt}\n' + prompt2

    client = OpenAI(
        api_key="ms-07e4dce5-9917-43f5-96d1-ce973a4a9f9d", # 请替换成您的ModelScope Access Token
        base_url="https://api-inference.modelscope.cn/v1/"
    )


    response = client.chat.completions.create(
        model="Qwen/Qwen3-235B-A22B-Thinking-2507", # ModelScope Model-Id
        messages=[
            {
                'role': 'system',
                'content': prompt1
            },
            {
                'role': 'user',
                'content': content
            }
        ],
        stream=True
    )

    # 1. 初始化空字符串，用于存储完整结果
    message = ""

    # 2. 遍历流式响应的每个片段（chunk）
    for chunk in response:
        # 提取当前片段的内容（注意处理可能的 None）
        content = chunk.choices[0].delta.content if hasattr(chunk.choices[0].delta, 'content') else ""

        if content:  # 只追加非空内容（跳过初始化时的空片段）
            message += content  # 逐段拼接字符串
            print(content, end='', flush=True)  # 保留原打印逻辑，实时显示

    return message


# 推送股票预测结果
def push_message(today_str, message):

    if WXPUSHER_MODE == 1:
        WxPusher.send_message(
                message,
                uids=['<uids>'],
                topic_ids=['39277'],
                token='AT_hKGG0UfwrCP7bpcsO8cbQkrc4bZ9G3RX'
            )

# ====================== 主程序 ======================
def main(stock):
   
    today = date.today()
    today_str = today.strftime('%Y%m%d')
    # 数据时间范围：最近360天（确保有足够数据计算60天指标）
    start_date = today - pd.Timedelta(days=360)
    end_date = today


    # 检查提示词是否已存在（避免重复生成数据）
    prompt_file = os.path.join(prompt_save_path, f'{stock}_{today_str}_prompt.txt')
    if os.path.exists(prompt_file):
        print(f"提示词文件已存在，直接读取：{prompt_file}")
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt = f.read()
    else:
        print("提示词文件不存在，开始生成股票数据...")
        # 1. 先获取K线数据，用于提取最后一个交易日
        kline_df = get_stock_kline_data(stock, start_date, end_date)

        if kline_df.empty:
            print(f"未获取到{stock}的K线数据，无法预测")
            exit

        # 2. 处理数据并计算指标
        processed_df = process_stock_data(kline_df)
        # 3. 重命名列
        final_df = rename_columns(processed_df)
        # 4. 构建提示词
        prompt = build_prompt(stock, final_df, today_str)
    # 5. 大模型预测
    message = call_modelscope_model(prompt)
    # 6. 推送股票预测结果
    push_message(today_str, message)


if __name__ == "__main__":
    stock = '600006'
    main(stock)