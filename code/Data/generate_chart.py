# -*- coding: utf-8 -*-#把图像数据生成类
from __future__ import print_function, division
import os
import os.path as op
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

from Data import equity_data as eqd
from Data import chart_library as cl
from Data import dgp_config as dcf
from Misc import utilities as ut


class ChartGenerationError(Exception):#弹出错误提示的时候知道在哪里
    pass


class GenerateStockData(object):#用类表示股票的参数，
    def __init__(
        self,
        country,
        year,
        window_size,#5，20，60
        freq,
        chart_freq=1,
        ma_lags=None,
        volume_bar=False,
        need_adjust_price=True,#？
        allow_tqdm=True,
        chart_type="bar",
    ):
        self.country = country
        self.year = year
        self.window_size = window_size
        self.freq = freq
        assert self.freq in ["week", "month", "quarter"]
        self.chart_freq = chart_freq
        assert window_size % chart_freq == 0
        self.chart_len = int(window_size / chart_freq)
        assert self.chart_len in [5, 20, 60]
        self.ma_lags = ma_lags
        self.volume_bar = volume_bar
        self.need_adjust_price = need_adjust_price
        self.allow_tqdm = allow_tqdm
        assert chart_type in ["bar", "pixel", "centered_pixel"]
        self.chart_type = chart_type

        #画图设置：每天的宽度，不同类型的图的大小
        self.ret_len_list = [5, 20, 60, 65, 180, 250, 260]
        self.bar_width = 3
        self.image_width = {
            5: self.bar_width * 5,
            20: self.bar_width * 20,
            60: self.bar_width * 60,
        }
        self.image_height = {5: 32, 20: 64, 60: 96}

        self.width, self.height = (
            self.image_width[int(self.chart_len)],
            self.image_height[int(self.chart_len)],
        )

        self.df = None
        self.stock_id_list = None
        #储存的文件路径
        self.save_dir = ut.get_dir(#创造目录
            op.join(dcf.STOCKS_SAVEPATH, f"stocks_{self.country}/dataset_all")
        )
        self.s_dir = ut.get_dir(#创造目录
            op.join(dcf.PORTFOLIO, f"dataset_all")
        )
        self.image_save_dir = ut.get_dir(op.join(dcf.STOCKS_SAVEPATH, "sample_images"))
        vb_str = "has_vb" if self.volume_bar else "no_vb"
        ohlc_len_str = "" if self.chart_freq == 1 else f"_{self.chart_len}ohlc"
        chart_type_str = "" if self.chart_type == "bar" else f"{self.chart_type}_"
        self.file_name = f"{chart_type_str}{self.window_size}d_{self.freq}_{vb_str}_{str(self.ma_lags)}_ma_{self.year}{ohlc_len_str}"
        '''
        打标签
        window_size:5 20 60
        freq:week month quarter
        vb_str:是否包含条形图
        str(ma_lags):表示移动平均线的滞后值
        year:数据所属年
        ohlc_len_str:表示图表长度的附加字符串
        '''
        self.log_file_name = op.join(self.save_dir, f"{self.file_name}.txt")
        self.labels_filename = op.join(
            self.save_dir, f"{self.file_name}_labels.feather"#把数据转化成feather格式
        )
        self.images_filename = op.join(self.save_dir, f"{self.file_name}_images.dat")
        
    @staticmethod#对切片后的数据进行处理
    #将股票的价格数据进行标准化处理，使得所有价格都相对于第一天的收盘价进行调整。
    # 这样做的目的是为了使不同股票的价格数据具有可比性
    def adjust_price(df):#输入切片df：至少有close open high low ret
        if len(df) == 0:
            raise ChartGenerationError("adjust_price: Empty Dataframe")
        if len(df.Date.unique()) != len(df):#保证日期是唯一连续的
            raise ChartGenerationError("adjust_price: Dates not unique")
        df = df.reset_index(drop=True)

        fd_close = abs(df.at[0, "Close"])#确保第一天的收盘价不为零
        if df.at[0, "Close"] == 0.0 or pd.isna(df.at[0, "Close"]):
            raise ChartGenerationError("adjust_price: First day close is nan or zero")

        pre_close = fd_close
        res_df = df.copy()

        res_df.at[0, "Close"] = 1.0#让第一天的收盘价为1
        res_df.at[0, "Open"] = abs(res_df.at[0, "Open"]) / pre_close
        res_df.at[0, "High"] = abs(res_df.at[0, "High"]) / pre_close
        res_df.at[0, "Low"] = abs(res_df.at[0, "Low"]) / pre_close

        pre_close = 1
        for i in range(1, len(res_df)):
            today_closep = abs(res_df.at[i, "Close"])
            today_openp = abs(res_df.at[i, "Open"])
            today_highp = abs(res_df.at[i, "High"])
            today_lowp = abs(res_df.at[i, "Low"])
            today_ret = np.float64(res_df.at[i, "Ret"])#当天的收益率

            res_df.at[i, "Close"] = (1 + today_ret) * pre_close#第二天的收盘价在前一天的基础上加ret
            res_df.at[i, "Open"] = res_df.at[i, "Close"] / today_closep * today_openp#其他价格循环调整
            res_df.at[i, "High"] = res_df.at[i, "Close"] / today_closep * today_highp
            res_df.at[i, "Low"] = res_df.at[i, "Close"] / today_closep * today_lowp
            res_df.at[i, "Ret"] = today_ret

            if not pd.isna(res_df.at[i, "Close"]):
                pre_close = res_df.at[i, "Close"]

        return res_df

    def load_adjusted_daily_prices(self, stock_df, date):

        #加载和调整指定日期的股票价格数据
        #输入参数stock_df: 包含股票数据的 DataFrame，通常包含日期、开盘价、最高价、最低价、收盘价等列。
        #       date: 指定的日期，用于加载和调整该日期的数据。
        #输出：df: 调整后的股票数据 DataFrame，包含所需的特征列。
            #int: 如果在处理过程中遇到问题，返回相应的错误码：
            #0: 指定日期不在股票数据中。
            #1: 数据长度不足 window_size。
            #2: 调整价格时，初始收盘价为 0 或 NaN。
            #3: 起始日期的收盘价为 0 或 NaN。
            #4: 调整后的数据长度不符合要求，或第一天收盘价不是 1.000。

        if date not in set(stock_df.Date):
            return 0
        date_index = stock_df[stock_df.Date == date].index[0]
        ma_offset = 0 if self.ma_lags is None else np.max(self.ma_lags)#获取移动日期平均线的期间
        #如果要画移动平均线，需要获取ma_lags(通常参数为5 20 60）
        data = stock_df.loc[#使得获得的数据包括-MA到0天  + 0到window天
            (date_index - (self.window_size - 1) - ma_offset) : date_index
        ]
        if len(data) < self.window_size:
            return 1
        if len(data) < (self.window_size + ma_offset):
            ma_lags = []
            data = stock_df.loc[(date_index - (self.window_size - 1)) : date_index]
        else:
            ma_lags = self.ma_lags
        if self.chart_freq != 1:#如果不是日频获取数据，用convert_daily_df_to_chart_freq_df调整特殊格式
            data = self.convert_daily_df_to_chart_freq_df(data)
        if self.need_adjust_price:
            if data["Close"].iloc[0] == 0.0 or pd.isna(data["Close"].iloc[0]):
                return 2
            data = self.adjust_price(data)
        else:
            data = data.copy()
        start_date_index = data.index[-1] - self.chart_len + 1
        if data["Close"].loc[start_date_index] == 0 or np.isnan(
            data["Close"].loc[start_date_index]
        ):
            return 3#如果在起始日期有问题，算出来第一天收盘价异常，就报错3
        data[["Open", "High", "Low", "Close"]] *= (
            1.0 / data["Close"].loc[start_date_index]
        )
        if self.ma_lags is not None:#计算移动平均线：——“如果输入标签说要用ma_lags(类似yaml文件里是1）
            ma_name_list = ["ma" + str(lag) for lag in ma_lags]#添加数据列名
            for i, ma_name in enumerate(ma_name_list):#计算第i天的MA？
                chart_num = int(ma_lags[i] / self.chart_freq)
                data[ma_name] = (#计算移动平均线并添加到 DataFrame 中。
                    data["Close"].rolling(chart_num, win_type=None).sum() / chart_num
                )

        data["Prev_Close"] = data["Close"].shift(1)#添加前一天的收盘价

        df = data.loc[start_date_index:]#让df=从start开始，slice的宽度
        if (
            len(df) != self.chart_len
            or np.around(df.iloc[0]["Close"], decimals=3) != 1.000
        ):
            return 4#如果slice的宽度不是chart(5 20 60)或者第一天收盘价不是1，就报错4
        df = df.reset_index(drop=True)
        return df

    def convert_daily_df_to_chart_freq_df(self, daily_df):#若频率不为1天的转换方式
        if not len(daily_df) % self.chart_freq == 0:
            raise ChartGenerationError("df not divided by chart freq")
        ohlc_len = int(len(daily_df) / self.chart_freq)
        df = pd.DataFrame(index=range(ohlc_len), columns=daily_df.columns)
        for i in range(ohlc_len):
            subdata = daily_df.iloc[
                int(i * self.chart_freq) : int((i + 1) * self.chart_freq)
            ]
            df.loc[i] = subdata.iloc[-1]
            df.loc[i, "Open"] = subdata.iloc[0]["Open"]
            df.loc[i, "High"] = subdata["High"].max()
            df.loc[i, "Low"] = subdata["Low"].min()
            df.loc[i, "Vol"] = subdata["Vol"].sum()
            df.loc[i, "Ret"] = np.prod(1 + np.array(subdata["Ret"])) - 1
        return df#返回新的数据集，类似把日K线换成了周K线

    def _generate_daily_features(self, stock_df, date):
    #它调用 load_adjusted_daily_prices 方法来加载和调整股票价格数据，然后生成 OHLC 图像，并提取相关的特征。
        res = self.load_adjusted_daily_prices(stock_df, date)
        if isinstance(res, int):#如果返回是整数（1 2 3 4）说明有问题，否则返回的是表格df,说明没问题继续运行
            return res
        else:
            df = res
        #目的是从 DataFrame 中提取移动平均线（‘MA’列的滞后值。5 20 60
        ma_lags = [int(ma_col[2:]) for ma_col in [c for c in df.columns if "ma" in c]]
        ohlc_obj = cl.DrawOHLC(#加载cl中的图，输入参数：有换手率，移动平均，窗口——>画出了图
            df,
            has_volume_bar=self.volume_bar,
            ma_lags=ma_lags,
            chart_type=self.chart_type,
        )
        image_data = ohlc_obj.draw_image()

        if image_data is None:
            return 5#如果没有图，说就是None

        last_day = df[df.Date == date].iloc[0]#从 DataFrame df 中筛选出 Date 列等于指定日期 date 的行,并获取第一行数据
        feature_dict = {feature: last_day[feature] for feature in stock_df.columns}#是date日的所有数据
        ret_list = ["Ret"] + [f"Ret_{i}d" for i in self.ret_len_list]#返回生成一个包含当日收益率和多个时间段收益率的列表，ret_len_list = [5, 20, 60, 65, 180, 250, 260]
        for ret in ret_list:
            feature_dict[f"{ret}_label"] = (
                1 if feature_dict[ret] > 0 else 0 if feature_dict[ret] <= 0 else 2
            )
            vol = feature_dict["EWMA_vol"]#获取 EWMA 波动率？
            feature_dict[f"{ret}_tstat"] = (#计算 t-statistic
                0 if (vol == 0 or pd.isna(vol)) else feature_dict[ret] / vol
            )
        feature_dict["image"] = image_data#将生成的图像数据添加到特征字典中
        feature_dict["window_size"] = self.window_size#添加窗口大小
        feature_dict["Date"] = date#添加日期。
        return feature_dict#一行有：到期时间，图像，周期，未来收益（1/0，波动率，T值。返回的是

    def _get_feature_and_dtype_list(self):#定义浮点数特征列表
    #生成一个包含特征名称及其数据类型的字典
        float32_features = (#feather里员额不能就有的？
            [
                "EWMA_vol",
                "Ret",
                "Ret_tstat",
                "Ret_week",
                "Ret_month",
                "Ret_quarter",
                "Ret_year",
                "MarketCap",
            ]
            + [f"Ret_{i}d" for i in self.ret_len_list]#【5 20 60 65 180 250 260】的新标签
            + [f"Ret_{i}d_tstat" for i in self.ret_len_list]#【5 20 60 65 180 250 260】的t新标签
        )
        int8_features = ["Ret_label"] + [f"Ret_{i}d_label" for i in self.ret_len_list]#只有几天收益率的label
        uint8_features = ["image", "window_size"]#只有图片和窗格
        object_features = ["StockID"]#只有代码
        datetime_features = ["Date"]#只有时间列
        feature_list = (#参数feature里有的东西
            float32_features
            + int8_features
            + uint8_features
            + object_features
            + datetime_features
        )
        float32_dict = {feature: np.float32 for feature in float32_features}#ret里的字典
        int8_dict = {feature: np.int8 for feature in int8_features}
        uint8_dict = {feature: np.uint8 for feature in uint8_features}
        object_dict = {feature: object for feature in object_features}
        datetime_dict = {feature: "datetime64[ns]" for feature in datetime_features}
        dtype_dict = {#dypte_dict里的是所有参数的集合，或者所有数据的集合？
            **float32_dict,
            **int8_dict,
            **uint8_dict,
            **object_dict,
            **datetime_dict,
        }
        return dtype_dict, feature_list

    def save_annual_data(self):
        self.df = eqd.get_processed_US_data_by_year(self.year)#原本没有，只在后面有
        self.stock_id_list = np.unique(self.df.index.get_level_values("StockID"))#原本没有，只在后面有
        if (
            op.isfile(self.log_file_name)
            and op.isfile(self.labels_filename)
            and op.isfile(self.images_filename)
        ):
            print("Found pregenerated file {}".format(self.file_name))
            return
        print(f"Generating {self.file_name}")
        self.df = eqd.get_processed_US_data_by_year(self.year)
        print(self.df.head(2))
        self.stock_id_list = np.unique(self.df.index.get_level_values("StockID"))
        dtype_dict, feature_list = self._get_feature_and_dtype_list()
        data_miss = np.zeros(6)
        data_dict = {
            feature: np.empty(len(self.stock_id_list) * 60, dtype=dtype_dict[feature])
            for feature in feature_list
        }
        data_dict["image"] = np.empty(
            [len(self.stock_id_list) * 60, self.width * self.height],
            dtype=dtype_dict["image"],
        )
        data_dict["image"].fill(0)

        sample_num = 0
        iterator = (
            tqdm(self.stock_id_list)
            if (self.allow_tqdm and "tqdm" in sys.modules)
            else self.stock_id_list
        )
        for i, stock_id in enumerate(iterator):
            stock_df = self.df.xs(stock_id, level=1).copy()
            stock_df = stock_df.reset_index()
            dates = eqd.get_period_end_dates(self.freq)
            dates = dates[dates.year == self.year]
            for j, date in enumerate(dates):
                try:
                    image_label_data = self._generate_daily_features(stock_df, date)

                    if type(image_label_data) is dict:
                        if (i < 2) and (j == 0):
                            image_label_data["image"].save(
                                op.join(
                                    self.image_save_dir,
                                    f"{self.file_name}_{stock_id}_{date.strftime('%Y%m%d')}.png",
                                )
                            )

                        image_label_data["StockID"] = stock_id
                        im_arr = np.frombuffer(
                            image_label_data["image"].tobytes(), dtype=np.uint8
                        )
                        assert im_arr.size == self.width * self.height
                        data_dict["image"][sample_num, :] = im_arr[:]
                        for feature in [x for x in feature_list if x != "image"]:
                            data_dict[feature][sample_num] = image_label_data[feature]
                        sample_num += 1
                    elif type(image_label_data) is int:
                        data_miss[image_label_data] += 1
                    else:
                        raise ValueError
                except ChartGenerationError:
                    print(f"DGP Error on {stock_id} {date}")
                    continue
        for feature in feature_list:
            data_dict[feature] = data_dict[feature][:sample_num]

        fp_x = np.memmap(
            self.images_filename,
            dtype=np.uint8,
            mode="w+",
            shape=data_dict["image"].shape,
        )
        fp_x[:] = data_dict["image"][:]
        del fp_x
        print(f"Save image data to {self.images_filename}")
        data_dict = {x: data_dict[x] for x in data_dict.keys() if x != "image"}
        pd.DataFrame(data_dict).to_feather(self.labels_filename)
        print(f"Save label data to {self.labels_filename}")
        log_file = open(self.log_file_name, "w+")
        log_file.write(
            "total_dates:%d total_missing:%d type0:%d type1:%d type2:%d type3:%d type4:%d type5:%d"
            % (
                sample_num,
                sum(data_miss),
                data_miss[0],
                data_miss[1],
                data_miss[2],
                data_miss[3],
                data_miss[4],
                data_miss[5],
            )
        )
        log_file.close()
        print(f"Save log file to {self.log_file_name}")
        

    def generate_daily_ts_features(self, stock_df, date):
        #它从一个给定的数据框 stock_df 中提取特定日期 date 的数据，并基于这些数据生成一系列的技术指标和统计特征。
        if date not in set(stock_df.Date):
            return 0

        #找到指定日期在数据框中的索引位置 date_index
        date_index = stock_df[stock_df.Date == date].index[0]

        ma_offset = 0 if self.ma_lags is None else np.max(self.ma_lags) - 1
        data = stock_df.loc[
            (date_index - (self.window_size - 1) - ma_offset) : date_index
        ]

        #检查提取的数据长度是否正确，如果不正确则返回错误码 1。
        #检查数据中是否存在关闭价格（Close）为0或缺失值的情况，如果有则返回错误码 2 或 3。
        if len(data) != (self.window_size + ma_offset):
            return 1

        if data["Close"].iloc[0] == 0.0 or pd.isna(data["Close"].iloc[0]):
            return 2
        data = self.adjust_price(data)#调用上头函数，对数据进行调整

        start_date_index = data.index[-1] - self.window_size + 1
        if data["Close"].loc[start_date_index] == 0 or np.isnan(
            data["Close"].loc[start_date_index]
        ):
            return 3

        data[["Open", "High", "Low", "Close"]] *= (
            1.0 / data["Close"].loc[start_date_index]
        )#基于第一天收盘价，调整缩放数据

        if self.ma_lags is not None:#如果要画MA，就加一列 ma_name的list
            ma_name_list = ["ma" + str(lag) for lag in self.ma_lags]
            for i, ma_name in enumerate(ma_name_list):
                data[ma_name] = (
                    data["Close"].rolling(self.ma_lags[i], win_type=None).sum()
                    / self.ma_lags[i]#MA列的数据=用close向前MA天之和，计算平均
                )
        #确保数据df中，从start到end的天数=窗口天数
        window = data.loc[start_date_index:]

        if (
            len(window) != self.window_size
            or np.around(window.iloc[0]["Close"], decimals=3) != 1.000
        ):
            return 4
        #将窗口数据中的开盘价、最高价、最低价、收盘价、相应周期的移动平均线以及成交量转换为一个二维数组 predictors
        window = window.reset_index(drop=True)

        predictors = np.zeros(shape=(6, self.window_size))
        predictors = window[
            ["Open", "High", "Low", "Close", "ma" + str(self.window_size), "Vol"]
        ].T.to_numpy()
        #提取最后一个交易日的数据。
        #创建一个包含多个技术指标和统计特征的字典 feature_dict。
        #计算并添加收益率（Return）相关的标签和t统计量至 feature_dict。

        last_day = data[data.Date == date]
        assert len(last_day) == 1
        last_day = last_day.iloc[0]

        feature_list = [
            "StockID",
            "Date",#这个图的最后一个时间点
            "EWMA_vol",#波动率
            "Ret",
            "Ret_5d",
            "Ret_20d",
            "Ret_60d",
            "Ret_week",
            "Ret_month",
            "Ret_quarter",
            "MarketCap",#市值
        ]
        feature_dict = {feature: last_day[feature] for feature in feature_list}

        ret_list = ["Ret", "Ret_5d", "Ret_20d", "Ret_60d"]#有地方算好了这些值！！找找在哪！！？？
        for ret in ret_list:
            feature_dict["{}_label".format(ret)] = (
                1 if feature_dict[ret] > 0 else 0 if feature_dict[ret] <= 0 else 2
            )
            vol = feature_dict["EWMA_vol"]
            feature_dict["{}_tstat".format(ret)] = (
                0 if (vol == 0 or pd.isna(vol)) else feature_dict[ret] / vol
            )
        feature_dict["predictor"] = predictors
        feature_dict["window_size"] = self.window_size

        return feature_dict#于是返回了一个表！！

    def get_ts_feature_and_dtype_list(self):
        float32_features = [
            "EWMA_vol",
            "Ret",
            "Ret_5d",
            "Ret_20d",
            "Ret_60d",
            "Ret_week",
            "Ret_month",
            "Ret_quarter",
            "Ret_tstat",
            "Ret_5d_tstat",
            "Ret_20d_tstat",
            "Ret_60d_tstat",
            "MarketCap",
            "predictor",
        ]
        int8_features = [
            "Ret_label",
            "Ret_5d_label",
            "Ret_20d_label",
            "Ret_60d_label",
            "window_size",
        ]
        object_features = ["StockID"]
        datetime_features = ["Date"]
        feature_list = (
            float32_features + int8_features + object_features + datetime_features
        )
        float32_dict = {feature: np.float32 for feature in float32_features}
        int8_dict = {feature: np.int8 for feature in int8_features}
        object_dict = {feature: object for feature in object_features}
        datetime_dict = {feature: "datetime64[ns]" for feature in datetime_features}
        dtype_dict = {**float32_dict, **int8_dict, **object_dict, **datetime_dict}
        return dtype_dict, feature_list

    def save_annual_ts_data(self):
        #用于生成并保存某一年所有股票的技术分析特征数据
        dtype_dict, feature_list = self.get_ts_feature_and_dtype_list()

        file_name = "{}d_{}_{}_vb_{}_ma_{}_ts".format(
            self.window_size,
            self.freq,
            "has" if self.volume_bar else "no",
            str(self.ma_lags),
            self.year,
        )#文件名name示例：5d_1_has_vb_5_ts.文件格式
        log_file_name = os.path.join(self.save_dir, "{}.txt".format(file_name))#保存日志文件
        data_filename = os.path.join(self.save_dir, "{}_data_new.npz".format(file_name))#保存数据文件
        if os.path.isfile(log_file_name) and os.path.isfile(data_filename):
            print("Found pregenerated file {}".format(file_name))
            return

        data_miss = np.zeros(6)#缺失值，一行6个0

        print("dtype_dict:", dtype_dict)
        print("feature_list:", feature_list)

        data_dict = {
            feature: np.empty(len(self.stock_id_list) * 60, dtype=dtype_dict[feature])
            for feature in feature_list
        }
        data_dict["predictor"] = np.empty(
            [len(self.stock_id_list) * 60, 6, self.window_size], dtype=np.float32
        )
        data_dict["predictor"].fill(0)

        sample_num = 0
        iterator = (
            tqdm(self.stock_id_list)#显示目前进展到哪了
            if (self.allow_tqdm and "tqdm" in sys.modules)
            else self.stock_id_list
        )
        '''
        对每个股票ID，提取对应的数据框 df 并重置索引。
        从数据框中提取指定频率的收益率（Ret_{}"）不为NaN的日期列表 dates。
        进一步筛选出指定年份的日期。'''
        for i, stock_id in enumerate(iterator):
            #print(self.df.head(5))
            # 直接使用布尔索引选择特定 StockID 的数据
            df = self.df[self.df.index.get_level_values('StockID') == stock_id]#new——by通义
            #df = self.df[self.df.StockID == stock_id]       old
            #print(df.head(2))#
            df = df.reset_index()
            #print(df.head(1))#
            dates = df[~pd.isna(df["Ret_{}".format(self.freq)])].Date
            dates = dates[dates.dt.year == self.year]
            #遍历每个日期
            #若generate_daily_ts_feature返回dict则成功生成一个数据，存在data_dict中，且sample_num加1
            #若generate_daily_ts_feature返回int则生成一个数据失败，且data_miss加1
            for j, date in enumerate(dates):
                try:
                    predictor_label_data = self.generate_daily_ts_features(df, date)
                    if type(predictor_label_data) is dict:
                        for feature in feature_list:
                            data_dict[feature][sample_num] = predictor_label_data[
                                feature
                            ]
                        sample_num += 1
                    elif type(predictor_label_data) is int:
                        data_miss[predictor_label_data] += 1
                    else:
                        raise ValueError
                except ChartGenerationError:
                    continue
        for feature in feature_list:
            data_dict[feature] = data_dict[feature][:sample_num]

        np.savez_compressed(
            data_filename, data_dict={x: data_dict[x] for x in data_dict.keys()}
        )
        log_file = open(log_file_name, "w+")
        log_file.write(
            "total_dates:%d total_missing:%d type0:%d type1:%d type2:%d type3:%d type4:%d type5:%d"
            % (
                sample_num,
                sum(data_miss),
                data_miss[0],
                data_miss[1],
                data_miss[2],
                data_miss[3],
                data_miss[4],
                data_miss[5],
            )
        )
        log_file.close()


def main():
    pass

if __name__ == "__main__":
    main()
