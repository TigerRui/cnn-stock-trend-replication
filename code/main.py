from Experiments.cnn_experiment import train_us_model
from Data.generate_chart import GenerateStockData
from Analysis.analysis_lib import portfolio_performance_helper,corr_between_cnn_pred_and_stock_chars
from Analysis.analysis_lib import cnn_pred_on_monthly_stock_char
from Analysis.regression_tables import cnn_and_ret_and_stock_char_regression

import torch
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)


if __name__ == "__main__":
    # Generate Image Data
    year_list = list(range(2001, 2024))
    chart_type = "bar"
    ws = 5   #这里可以修改：5，20，60
    freq = "week"#这里可以修改：week,month,quarter
    ma_lags = [ws]
    vb = True
    for year in year_list:
        print(f"{ws}D {freq} {chart_type} {year}")
        dgp_obj = GenerateStockData(
            "USA",
            year,
            ws,
            freq,
            chart_freq=1,  # for time-scale I20/R20 to R5/R5, set ws=20 and chart_freq=4
            ma_lags=ma_lags,
            volume_bar=vb,
            need_adjust_price=True,
            allow_tqdm=True,
            chart_type=chart_type,
        )
        # generate CNN2D Data
        dgp_obj.save_annual_data()
        # generate CNN1D Data
        dgp_obj.save_annual_ts_data()

# Train CNN Models for US
    # CNN2D:共需要跑3*3=9种组合
    train_us_model(
        [20],#这里可以修改：5，20，60
        [5],#这里可以修改：5，20，60
        total_worker=1,
        calculate_portfolio=True,
        ts1d_model=False,
        ts_scale="image_scale",
        regression_label=None,
        pf_delay_list=[0],
        lr=1e-4,
    )

    #生成1-10的投资组合的ret ,std ,sharpe.
    for i in [5,20,60]:
        for j in [5,20,60]:
            portfolio_performance_helper(i,j)

    #生成因子之间的相关性（Ix/Ry与常见因子的相关性）
    corr_between_cnn_pred_and_stock_chars()

    #XD5P与常见因子的逻辑回归
    cnn_pred_on_monthly_stock_char(5,"logit")

    #比较CNN因子的预测能力是否能被常见因子解释
    cnn_and_ret_and_stock_char_regression(5,[5,20,60], "logit")