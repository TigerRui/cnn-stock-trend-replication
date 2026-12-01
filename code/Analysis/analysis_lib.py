import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from numpy.polynomial.polynomial import polyfit

from Data.dgp_config import FREQ_DICT, CACHE_DIR, PORTFOLIO, INTERNATIONAL_COUNTRIES
from Misc.config import OOS_YEARS
from Portfolio.portfolio import PortfolioManager
from Misc import utilities as ut


def portfolio_performance_helper(ws: int, pw: int):

    assert ws in [5, 20, 60] and pw in [5, 20, 60]
    freq = FREQ_DICT[pw]
    signal_df = pd.read_csv(CACHE_DIR / f"{freq}ly_prediction_with_rets.csv")
    signal_df["Date"] = pd.to_datetime(signal_df["Date"])
    signal_df["StockID"] = signal_df["StockID"].astype(str)
    signal_df = signal_df.set_index(["Date", "StockID"])
    for name1 in ['TREND','CNN{}D{}P'.format(ws, pw),'MOM','STR','WSTR']:
        df = signal_df.rename({name1: "up_prob"}, axis="columns")
        df = df[["up_prob", "MarketCap"]].copy()
        portfolio_dir = PORTFOLIO /  f"cnn_{freq}ly" / name1
        portfolio = PortfolioManager(df, freq=freq, portfolio_dir=portfolio_dir)
        portfolio.generate_portfolio()


def load_cnn_and_monthly_stock_char(data_type):
    #从 工作空间/CACHE_DIR/cnn_and_monthly_stock_char_{data_type}.parquet导入包含CNN预测和月度股票特征的数据
    assert data_type in ["is", "oos"]
    save_path = CACHE_DIR / f"cnn_and_monthly_stock_char_{data_type}.parquet"
    print(f"loading from {save_path}")
    df = pd.read_parquet(save_path)
    return df


def corr_between_cnn_pred_and_stock_chars():
    '''
    读取数据：从外部函数读取包含CNN预测和股票特征的数据。
    计算相关性：
        使用嵌套循环遍历不同的时间窗口大小和持有期长度。
        对于每个特征，计算预测概率和特征之间的Spearman秩相关系数。
        按日期分组计算相关系数，并求均值。
        将结果存储到结果DataFrame中。
    返回结果表格：返回包含相关性结果的DataFrame。
    '''
    stock_chars = [
        "MOM",
        "STR",
        "Lag Weekly Return",
        "TREND",
        "Beta",
        "Volatility",
        "52WH",
        "Dollar Volume",
        "Zero Trade",
        "Size",
        "Illiquidity",
    ]
    df = pd.DataFrame(columns=stock_chars)
    stock_char_df = load_cnn_and_monthly_stock_char("oos")
    for ws in [5, 20, 60]:
        for pw in [5, 20, 60]:
            for c in stock_chars:

                def up_prob_char_rank_corr(df):
                    prob_rank = df[f"I{ws}/R{pw}"].rank(
                        method="average", ascending=False
                    )
                    char_rank = df[c].rank(method="average", ascending=False)
                    return char_rank.corr(prob_rank, method="spearman")

                corr_series = stock_char_df.groupby("Date").apply(
                    up_prob_char_rank_corr
                )
                df.loc[f"I{ws}/R{pw}", c] = f"{corr_series.mean():.2f}"
    return df


def cnn_vs_linear_table_ols(pw):#对比CNN和线性模型预测的夏普比率
    pf_dir = CACHE_DIR / "cnn1d_and_linear_model_portfolio_returns"
    col_index = [
        (f"I5/R{pw}", "ew"),
        (f"I5/R{pw}", "vw"),
        ("del0", "del0"),
        (f"I20/R{pw}", "ew"),
        (f"I20/R{pw}", "vw"),
        ("del1", "del1"),
        (f"I60/R{pw}", "ew"),
        (f"I60/R{pw}", "vw"),
    ]
    col_index = pd.MultiIndex.from_tuples(col_index)
    idx = [
        "Linear (image scale)",
        "Linear (cum. ret. scale)",
        "Linear (devol. ret. scale)",
        "CNN1D (image scale)",
        "CNN1D (cum. ret. scale)",
        "CNN1D (devol. ret. scale)",
    ]
    df = pd.DataFrame(columns=col_index, index=idx)
    for ws in [5, 20, 60]:
        for weight_type in ["ew", "vw"]:
            for model in ["Linear", "CNN1D"]:
                pf_df = pd.read_csv(
                    pf_dir
                    / f"{model.lower()}_I{ws}R{pw}_image_scale_{weight_type}.csv",
                    index_col=0,
                )
                df.loc[
                    f"{model} (image scale)", (f"I{ws}/R{pw}", weight_type)
                ] = calculate_portfolio_sr(pf_df, pw)

                pf_df = pd.read_csv(
                    pf_dir / f"{model.lower()}_I{ws}R{pw}_ret_scale_{weight_type}.csv",
                    index_col=0,
                )
                df.loc[
                    f"{model} (cum. ret. scale)", (f"I{ws}/R{pw}", weight_type)
                ] = calculate_portfolio_sr(pf_df, pw)

                pf_df = pd.read_csv(
                    pf_dir / f"{model.lower()}_I{ws}R{pw}_vol_scale_{weight_type}.csv",
                    index_col=0,
                )
                df.loc[
                    f"{model} (devol. ret. scale)", (f"I{ws}/R{pw}", weight_type)
                ] = calculate_portfolio_sr(pf_df, pw)
    return df



def calculate_portfolio_sr(portfolio_ret, horizon):#计算5 20 60的年化夏普比率
    assert horizon in [5, 20, 60]
    avg = portfolio_ret["H-L"].mean()
    std = portfolio_ret["H-L"].std()
    horizons_per_year = 52 if horizon == 5 else 12 if horizon == 20 else 4
    return (avg * horizons_per_year) / (std * np.sqrt(horizons_per_year))

def main():
    pass


if __name__ == "__main__":
    main()
