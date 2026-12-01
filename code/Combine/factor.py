import pandas as pd
import numpy as np
import statsmodels.api as sm
from Data.dgp_config import CACHE_DIR,PROCESSED_DATA_DIR
# 指定文件路径
file_path = f"{PROCESSED_DATA_DIR}\\us_ret.feather"
df0 = pd.read_feather(file_path)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
# 查看前几行数据
print(df0.head())

mark_path=f"{CACHE_DIR}\\spy_daily.xlsx"
mf=pd.read_excel(mark_path)
print(mf.head())

# 将日期列设置为索引
df0.set_index('Date', inplace=True)
mf.set_index('date', inplace=True)

# 合并数据
df = pd.merge(df0, mf[['ret']], left_index=True, right_index=True, how='left')
df.reset_index(inplace=True)
print(df.head())


#定义beta的函数
def calculate_beta(stock_returns, market_returns):
    X = sm.add_constant(market_returns)
    model = sm.OLS(stock_returns, X).fit()
    return model.params[1]

#动量
df['Close_t_minus_12'] = df.groupby('StockID')['Close'].shift(260)  # 假设一年有252个交易日
df['Close_t_minus_2'] = df.groupby('StockID')['Close'].shift(20)    # 假设两个月有42个交易日
df['MOM'] = (df['Close_t_minus_12'] / df['Close_t_minus_2'] ) - 1

# 计算一个月短期反转（STR）
df['STR'] = (df['Close_t_minus_2'] / df['Close']) - 1

# 计算一周短期反转（WSTR）
df['Close_t_minus_5'] = df.groupby('StockID')['Close'].shift(5)
df['WSTR'] = (df['Close_t_minus_5'] / df['Close']) - 1

# 计算汉、周、朱（2016）趋势策略（TREND）
df['Close_t_minus_1'] = df.groupby('StockID')['Close'].shift(5) / df['Close'] - 1
df['Close_t_minus_2'] = df.groupby('StockID')['Close'].shift(60) / df['Close'] - 1
df['Close_t_minus_12'] = df.groupby('StockID')['Close'].shift(260) / df['Close'] - 1

df['TREND'] =(df['Close_t_minus_1'] +df['Close_t_minus_2'] +df['Close_t_minus_12'])/3
df['Beta'] = df.groupby('StockID').apply(lambda x: x['Ret'].rolling(window=120).apply(
    lambda window: calculate_beta(window, x['ret'].iloc[-window.size:].values), raw=False)).reset_index(level=0, drop=True)

#波动率
df['Volatility'] = df.groupby('StockID')['Ret'].rolling(window=20).std().reset_index(0, drop=True) * np.sqrt(252)  # 年化波动率

#52W高点效应
df['wh']=df.groupby('StockID')['High'].rolling(window=260).max().reset_index(level=0, drop=True)
df['52WH']=1-df['Close']/df['wh']
df['52WH'] = df['52WH'].replace([np.inf, -np.inf], np.nan)  # 将无穷大值替换为 NaN

#成交量
df['Dollar_Volume'] = df['Vol'] * df['Close']
df['Dollar_Volume5'] =  df.groupby('StockID')['Dollar_Volume'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True)
df['Dollar_Volume20'] =  df.groupby('StockID')['Dollar_Volume'].rolling(window=20, min_periods=1).sum().reset_index(level=0, drop=True)
df['Dollar_Volume60'] =  df.groupby('StockID')['Dollar_Volume'].rolling(window=60, min_periods=1).sum().reset_index(level=0, drop=True)

#零交易日效应：
df['Zero_Trade'] = (df['Vol'] == 0).astype(int)
df['Zero_Trade5'] =  df.groupby('StockID')['Zero_Trade'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True)/5
df['Zero_Trade20'] =  df.groupby('StockID')['Zero_Trade'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True)/20
df['Zero_Trade60'] =  df.groupby('StockID')['Zero_Trade'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True)/60

#规模效应
df['Size'] = df['MarketCap']
df['Size5'] = df.groupby('StockID')['Size'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
df['Size20'] = df.groupby('StockID')['Size'].rolling(window=20, min_periods=1).mean().reset_index(level=0, drop=True)
df['Size60'] = df.groupby('StockID')['Size'].rolling(window=60, min_periods=1).mean().reset_index(level=0, drop=True)

#流动性
df['abs'] = abs(df['Ret'])
df['Illiquidity5'] =  df.groupby('StockID')['abs'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True)/ df['Dollar_Volume5']
df['Illiquidity20'] =  df.groupby('StockID')['abs'].rolling(window=20, min_periods=1).sum().reset_index(level=0, drop=True)/ df['Dollar_Volume20']
df['Illiquidity60'] =  df.groupby('StockID')['abs'].rolling(window=60, min_periods=1).sum().reset_index(level=0, drop=True)/ df['Dollar_Volume60']
# 重置索引以便查看
df.reset_index(inplace=True)
# 打印结果
print(df.head())
result_df1 = df[['Date','StockID','MOM', 'STR', 'WSTR', 'TREND','Beta','Volatility','52WH','Dollar_Volume5','Zero_Trade5','Size5','Illiquidity5']].copy()
result_df1.reset_index(inplace=True)
new_column_names1 = {'Date':'Date',
                    'StockID': 'StockID',
                    'MOM':'MOM',
                    'STR':'STR',
                    'WSTR':'WSTR',
                    'TREND':'TREND',
                    'Beta':'Beta',
                    'Volatility':'Volatility',
                    '52WH':'52WH',
                    'Dollar_Volume5':'Dollar Volume',
                    'Zero_Trade5':'Zero Trade',
                    'Size5':'Size',
                    'Illiquidity5': 'Illiquidity'}
# 使用rename方法并传入columns参数
result_df1.rename(columns=new_column_names1, inplace=True)
result_df1.to_parquet(f"{CACHE_DIR}\\week.pq", index=False)


result_df2 = df[['Date','StockID','MOM', 'STR', 'WSTR', 'TREND','Beta','Volatility','52WH','Dollar_Volume20','Zero_Trade20','Size20','Illiquidity20']].copy()
result_df2.reset_index(inplace=True)
new_column_names1 = {'Date':'Date',
                    'StockID': 'StockID',
                    'MOM':'MOM',
                    'STR':'STR',
                    'WSTR':'WSTR',
                    'TREND':'TREND',
                    'Beta':'Beta',
                    'Volatility':'Volatility',
                    '52WH':'52WH',
                    'Dollar_Volume20':'Dollar Volume',
                    'Zero_Trade20':'Zero Trade',
                    'Size20':'Size',
                    'Illiquidity20': 'Illiquidity'}
# 使用rename方法并传入columns参数
result_df2.rename(columns=new_column_names1, inplace=True)
result_df2.to_parquet(f"{CACHE_DIR}\\month.pq", index=False)

result_df3 = df[['Date','StockID','MOM', 'STR', 'WSTR', 'TREND','Beta','Volatility','52WH','Dollar_Volume60','Zero_Trade60','Size60','Illiquidity60']].copy()
result_df3.reset_index(inplace=True)
new_column_names1 = {'Date':'Date',
                    'StockID': 'StockID',
                    'MOM':'MOM',
                    'STR':'STR',
                    'WSTR':'WSTR',
                    'TREND':'TREND',
                    'Beta':'Beta',
                    'Volatility':'Volatility',
                    '52WH':'52WH',
                    'Dollar_Volume60':'Dollar Volume',
                    'Zero_Trade60':'Zero Trade',
                    'Size60':'Size',
                    'Illiquidity60': 'Illiquidity'}
# 使用rename方法并传入columns参数
result_df3.rename(columns=new_column_names1, inplace=True)
result_df3.to_parquet(f"{CACHE_DIR}\\quarter.pq", index=False)

print(f"Data has been saved to ")












