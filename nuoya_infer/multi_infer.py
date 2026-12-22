import copy
import datetime
import logging
import os
import sys
import re 
import time
from typing import Optional
import argparse
import yaml
import warnings
import duckdb
import pandas as pd
import numpy as np 
from pathlib import Path
import glob

algo_home_path = Path("/home/nfdw/nuoya")  # 算法的home目录
# algo_home_path = Path("/home/ma-user/work/test_ljl/nuoya_xmj_0928/nanwang_offline_test")
jtdata_home_path = Path("/jtdata/products")   # jtdata的home目录
# jtdata_home_path = Path("/home/ma-user/work/test_ljl/nuoya_xmj_0928/nanwang_offline_test/jtdata/products")   # jtdata的home目录

sys.path.append(str(algo_home_path))
sys.path.append(str(algo_home_path / "algo/nuoya_algo"))
sys.path.append(str(algo_home_path / "algo/nuoya_algo/ensemble_model"))
sys.path.append(str(algo_home_path / "algo/nuoya_algo/individual_models_deploy") )
sys.path.append( str(algo_home_path / "algo/nuoya_algo/individual_models_deploy/ultra_province"))

from ods_transform.ds_power import get_ds_observe_power, fill_power_partial_miss
# from weather_aggregation_rules_short_v3 import RULES as RULES_SHORT  # 10.10 新增：短期模型气象聚合配置规则
# from weather_aggregation_rules_ultra_short_v3 import RULES as RULES_ULTRA  # 10.10 新增：超短期模型气象聚合配置规则
from weather_aggregation_rules_short_v5_1g import RULES as RULES_SHORT  # 11.12 新增：短期模型气象聚合配置规则
from weather_aggregation_rules_ultra_short_v5_1g import RULES as RULES_ULTRA  # 11.12 新增：超短期模型气象聚合配置规则


from feature_aggregation import aggregate_features
from etl_fix_forecast2 import fix_observe_power_predict
from etl_fix_forecast_v2 import fix_observe_power_predict_linear

from provinced1.reg_model_v1.infer.reg_model_infer import RegInfer_reg_modelV2D1
from ultra_province import Model as UltraProvinceModel 

from safetensors.torch import load_file

from forecast_backbones.m1.transformer_models import TransformersAdaptedM1Model
from forecast_backbones.m5.transformer_models import TransformersAdaptedTimesFM3Model
from pipelines.pipeline_wrapper_inference import unified_inference
from pipelines.rolling_wrapper_inference import rolling_inference


from detect_data_abnormal import check_ds_format_abnormal
from ods_transform.dataset_inferface import DataSetInterface
from inference import multi_station_inference, ds_to_ods, MultiStationInference
from ods_transform.trace_store import save_ds_table, load_ds_table
from ods_transform.ds_solargis import get_ds_solargis_hist, get_ds_solargis_predict
from ods_transform.ds_solar_southern_v1 import get_ds_solar_southern_v1_hist, get_ds_solar_southern_v1_predict
# ec_nuoya 气象的函数导入
from ods_transform.ds_ec import get_ds_ec_hist, get_ds_ec_predict
# gdfs_nuoya 气象的函数导入
from ods_transform.ds_gdfs import get_ds_gdfs_hist, get_ds_gdfs_predict
# solar_southern原始版本 气象函数的导入
from ods_transform.ds_solar_southern import get_ds_solar_southern_hist, get_ds_solar_southern_predict
# v2_ghi版本YUNXI气象的函数导入
from ods_transform.ds_solar_southern_v2_ghi_temp import get_ds_solar_southern_v2_hist as get_ds_solar_southern_v2_ghi_temp_hist
from ods_transform.ds_solar_southern_v2_ghi_temp import get_ds_solar_southern_v2_predict as get_ds_solar_southern_v2_ghi_temp_predict
# v2_others版本YUNXI气象的函数导入
from ods_transform.ds_solar_southern_v2_others import get_ds_solar_southern_v2_hist as get_ds_solar_southern_v2_others_hist
from ods_transform.ds_solar_southern_v2_others import get_ds_solar_southern_v2_predict as get_ds_solar_southern_v2_others_predict

from orchestration_inference_plan import run_orchestration

warnings.filterwarnings("ignore")
multi_logger = logging.getLogger('PredictTool.model1')
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

INFO_PATH = str(jtdata_home_path / "data/info.csv")
CON = duckdb.connect(database=":memory:", config={"threads":"12", "max_memory":"50GB"})

class MultiInfer:
    def __init__(
            self,
            report_time: str,
            data_path: dict = None,
            predict_type: str = 'short',
            checkpoints_dir: str = "",
            config: dict | str = None,
            train_data_saved_dir: str = "",
            infer_data_save_dir: str = "",
            save_path: str = "",
            timeout: Optional[int] = None,
            log_path: str = "",
    ):
        # 日志
        log_path = str(algo_home_path / "logs/")
        log_filename = f"multi_infer_{predict_type}_{report_time.replace(' ', '_').replace(':', '')}.log"
        # checkpoint
        self.checkpoints_dir = str(algo_home_path / "algo/checkpoints/checkpoints_moev3_1_100m_4d_261012")  # 站级的 ckpt
        self.province_checkpoints_dir = str(algo_home_path / "algo/checkpoints/ckpt_province")  # 省级的 ckpt
        # ods和ds保存路径
        self.train_data_saved_dir = str(algo_home_path / "data/train")
        self.infer_data_save_dir = str(algo_home_path / "data/infer")
        self.infer_data_save_dir_no_cache = str(algo_home_path / "data/infer_no_cache" )
        # 结果保存
        save_path = str(jtdata_home_path / "data/result/nuoya")
        # 输入气象源
        self.data_path = {
            "power": "",
            "observe_weather": "",
            "SOLARGIS": "",
            "solar_southern": "",
            "GDFS_JTHFGNED_MID_JTNWQISX": "",
            "EC_JTKRD7RO": "",
        }
        # 需要预测的区域
        self.areas = ["province_guangxi_solar"]
        # nuoya配置文件
        self.config = str(algo_home_path / "algo/nuoya_algo/ensemble_model/chunk_config.yaml")

        self.report_time = report_time
        self.logger = multi_logger
        os.makedirs(log_path, exist_ok=True)
        log_file = os.path.join(log_path, log_filename)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(file_handler)
        self.logger.info(f"日志文件：{log_file}")

        self.save_path = os.path.join(save_path, predict_type)

        # 历史/预报长度
        self.history_len = 672
        self.predict_type = predict_type
        if self.predict_type == 'short':
            self.predict_seq_lens = 480
            self.logger.info(f"设置预测长度：{self.predict_seq_lens}")

        elif self.predict_type == 'ultra_short':
            self.predict_seq_lens = 192
            self.logger.info(f"设置预测长度：{self.predict_seq_lens}")
        else:
            self.predict_seq_lens = 480

        self.logger.info(f"预测类型：{self.predict_type}， 设置预测长度：{self.predict_seq_lens}，"
                         f"使用气象源：{self.data_path.keys().__str__()}")

        # fix: 生成 start_time, end_time 的代码封装为函数
        self._refresh_time_range()

        with open(self.config, 'r', encoding="utf-8") as f:
            self.config_dict = yaml.safe_load(f)

        self.only_power = False

        ###### DEVELOPE INSERT: get_feature_store() 函数里需要用到的TSFM模型  #############
        if predict_type == 'short':
            # M5 的省、站级的短期模型
            m5_release_config = str(algo_home_path / "algo/nuoya_algo/forecast_backbones/m5/model_config.yaml")
            self.short_config_m5 = yaml.safe_load(open(m5_release_config, 'r', encoding="utf-8"))
            self.short_model_m5 = TransformersAdaptedTimesFM3Model(self.short_config_m5)

        elif predict_type == 'ultra_short':
            # M5 省、站级的超短期模型
            m5_release_config = str(algo_home_path / "algo/nuoya_algo/forecast_backbones/m5/model_config.yaml")
            self.ultra_short_config_m5 = yaml.safe_load(open(m5_release_config, 'r', encoding="utf-8"))
            self.ultra_short_model_m5 = TransformersAdaptedTimesFM3Model(self.ultra_short_config_m5)

        ################################################################

    def _refresh_time_range(self):
        """刷新时间"""
        # 起报时间
        self.forecast_time = datetime.datetime.strptime(self.report_time, "%Y-%m-%d %H:%M:%S")
        # 起报时间下一个时间点上开始预测的第一个点
        self.forecast_s_time = self.forecast_time + datetime.timedelta(minutes=15)

        # 构造预测结果保持点时间段
        if self.predict_type == 'short':
            self.result_s_time = (self.forecast_time + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0)
            self.result_e_time = (self.forecast_time + datetime.timedelta(days=4)).replace(hour=23, minute=45, second=0)
        else:
            self.result_s_time = self.forecast_s_time
            self.result_e_time = self.forecast_s_time + datetime.timedelta(hours=5) - datetime.timedelta(minutes=15)
        

    def _clean_cache(self):
        """
        因为ods cache 缓存存在历史数据污染，每次调用前后删除缓存；
        如果未来有性能问题，则不用清理缓存
        """
        for a in self.areas:
            for suffix in ("short", "ultra_short"):
                path = os.path.join(self.infer_data_save_dir_no_cache, "ods", f"{a}_{suffix}_ods_infer_cache.parquet")  # 清理指定 no_cache 缓存路径
                try:
                    if os.path.exists(path):
                        os.remove(path)
                        self.logger.info(f"[{suffix}]缓存已删除：{path}")
                    else:
                        self.logger.info(f"[{suffix}]缓存路径不存在：{path}")
                except Exception as e:
                    self.logger.warning(f"[{suffix}]删除缓存失败：{path}, err_msg: {e}")


    def get_feature_store(self, cur_report_time="", prov='guangxi'):
        """DS层数据特征获取模块，获取数据特征的ETL，加工DS层特征，比如tsfm_predict列等。
        Args:
            cur_report_time: str, 当前指定的起报时间
            prov: str, 省份
        """
        if cur_report_time == "":
            cur_report_time = self.report_time

        stations_df = pd.read_csv(INFO_PATH)
        stations_df = stations_df[["plant_pointname", "LONGITUDE", "LATITUDE", "GCCAPACITY", "province_pointname"]]
        stations_df.rename(
            columns={'plant_pointname': 'plantId', 'LONGITUDE': 'lng', 'LATITUDE': 'lat', 'GCCAPACITY': 'cap_power_on'},
            inplace=True)

        province = f"province_{prov}"
        station_name_suffix = "plant_guangfu" 
        station_df = stations_df[stations_df["province_pointname"] == province]
        station_df = station_df[station_df["plantId"].str.startswith(station_name_suffix)]
        area_df = station_df[["plantId", "lng", "lat", "cap_power_on"]].copy(deep=True)

        # 获取 entity_df
        entity_df = station_df[['plantId']].copy()
        fixed_time = pd.to_datetime(self.report_time)
        entity_df['timestamp_win'] = fixed_time
        new_row = pd.DataFrame({
            'plantId': [f'province_{prov}_solar'],
            'timestamp_win': [fixed_time],
        })
        entity_df = pd.concat([entity_df, new_row], ignore_index=True).rename(columns={'plantId':'station'})
        
        self.logger.info(f"=======start predict area: {prov}, area_df shape: {area_df.shape}, entity_df shape: {entity_df.shape}=======")

        self.logger.info(f"======= start nuoya SOLARGIS 气象数据获取 ========")
        ts = time.time()
        ds_solar_hist = get_ds_solargis_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/solar_history",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger, use_copy=False)
        ds_solar_predict = get_ds_solargis_predict(
            con=CON,
            ods_table="/jtdata/products/predict_new/solar_forecast",
            area=prov, 
            predict_type=self.predict_type,
            report_time=cur_report_time,
            logger=self.logger,
            lookback_batches=2,
            use_copy=False)
        te = time.time()
        self.logger.info(f"======= nuoya SOLARGIS 气象数据获取耗时：{te-ts} s ========")

        self.logger.info(f"======= start nuoya solar_southern 气象数据获取 ========")
        ts = time.time()
        ds_solar_south_hist = get_ds_solar_southern_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/solar_southern",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_solar_south_predict = get_ds_solar_southern_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/solar_southern",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        te = time.time()
        self.logger.info(f"======= nuoya solar_southern 气象数据获取耗时：{te-ts} s ========")

        self.logger.info(f"======= start nuoya solar_southern_v1 气象数据获取 ========")
        ts = time.time()
        ds_solar_south_v1_hist = get_ds_solar_southern_v1_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/solar_southern_v1.2",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_solar_south_v1_predict = get_ds_solar_southern_v1_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/solar_southern_v1.2",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        te = time.time()
        self.logger.info(f"======= nuoya solar_southern_v1 气象数据获取耗时：{te-ts} s ========")

        self.logger.info(f"======= start nuoya solar_southern_v2 气象数据获取 ========")
        ts = time.time()
        ds_solar_south_v2_ghi_temp_hist = get_ds_solar_southern_v2_ghi_temp_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/solar_southern_v2",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_solar_south_v2_ghi_temp_predict = get_ds_solar_southern_v2_ghi_temp_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/solar_southern_v2",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_solar_south_v2_others_hist = get_ds_solar_southern_v2_others_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/solar_southern_v2",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_solar_south_v2_others_predict = get_ds_solar_southern_v2_others_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/solar_southern_v2",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        te = time.time()
        self.logger.info(f"======= nuoya solar_southern_v2 气象数据获取耗时：{te-ts} s ========")

        self.logger.info(f"======= start nuoya ec 气象数据获取 ========")
        ts = time.time()
        ds_ec_hist = get_ds_ec_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/EC_JTKRD7RO",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_ec_predict = get_ds_ec_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/EC_JTKRD7RO",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        te = time.time()
        self.logger.info(f"======= nuoya ec 气象数据获取耗时：{te-ts} s ========")

        self.logger.info(f"======= start nuoya gdfs 气象数据获取 ========")
        ts = time.time()
        ds_gdfs_hist = get_ds_gdfs_hist(
            con=CON,
            ods_table="/jtdata/products/history_new/GDFS_JTHFGNED",
            area=prov,
            hist_len=self.history_len,
            report_time=cur_report_time,
            logger=self.logger,
            use_copy=False,                                # 同 predict 函数
            include_province=True,                              # 末尾追加省级汇总行
        )
        ds_gdfs_predict = get_ds_gdfs_predict(
            con=CON,                                                        # DuckDB 连接
            ods_table="/jtdata/products/predict_new/GDFS_JTHFGNED_MID_JTNWQISX",
            area=prov,
            predict_type=self.predict_type,                          # 'ultra_short' | 'short'
            report_time=cur_report_time,                   # 下游起报时间
            logger=self.logger,
            use_copy=False,                                # True|"slice"|False
            include_province=True,                              # 末尾追加省级汇总行
        )
        te = time.time()
        self.logger.info(f"======= nuoya gdfs 气象数据获取耗时：{te-ts} s ========")

        #### df 合并所有的DS层气象源字段 ####
        df = entity_df.copy(deep=True)
        df = df.merge(ds_solar_hist, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_predict, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_hist, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_predict, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v1_hist, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v1_predict, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v2_ghi_temp_hist, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v2_ghi_temp_predict, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v2_others_hist, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_solar_south_v2_others_predict, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        df = df.merge(ds_ec_hist, on=['timestamp_win', 'station'], how='outer')
        df = df.merge(ds_ec_predict, on=['timestamp_win', 'station'], how='outer')
        df = df.merge(ds_gdfs_hist, on=['timestamp_win', 'station'], how='outer')
        df = df.merge(ds_gdfs_predict, on=['timestamp_win', 'station'], how='outer')

        # debug: 修复 observe_power 字段使用nuoya治理方案
        ds_observe_power = get_ds_observe_power(
                con=CON,
                ods_table=str(jtdata_home_path / 'govern_data/power'),
                area=prov,
                report_time=self.report_time,
                logger=self.logger,
            )
        df['timestamp_win'] = pd.to_datetime(df['timestamp_win'])
        ds_observe_power = df[['timestamp_win', 'station']].merge(ds_observe_power, on=['timestamp_win', 'station'], how='outer')  # 确保 entity 无缺失
        
        ## 在序列的前 pos_idx 个点 使用 final_power 覆盖 observe_power
        pos_idx = 668  # 在672序列长度中的历史治理 | 最近治理 的分割点的 index 
        ok = lambda f: isinstance(f, (list, tuple)) and len(f) >= pos_idx
        head = lambda o, f: [f[i] if f[i] is not None and f[i] == f[i] else o[i] for i in range(pos_idx)]
        ds_observe_power['observe_power'] = [head(o, f) + list(o[pos_idx:]) if ok(f) else o for o, f in zip(ds_observe_power['observe_power'], ds_observe_power['final_power']) ]
        # 覆盖阶段的一些异常兼容
        ds_observe_power['observe_power'] = fill_power_partial_miss(ds_observe_power['observe_power'], pos_idx=pos_idx)  # 确保算法repair的执行环境，debug:1103发现不是最优配置，需要使用mk的历史值的治理
        

        # 进行算法的填补
        if self.predict_type == 'short':
            m5_model = self.short_model_m5
        elif self.predict_type == 'ultra_short':
            m5_model = self.ultra_short_model_m5
        ds_observe_power_repair = fix_observe_power_tail_miss(
            df_observe_power=ds_observe_power[['timestamp_win','station','observe_power']], 
            pipeline_backbone=m5_model, 
            fix_len=600
            )

        ds_observe_power_repair['timestamp_win'] = pd.to_datetime(ds_observe_power_repair['timestamp_win'])
        df['timestamp_win'] = pd.to_datetime(df['timestamp_win'])
        df_repaired = ds_observe_power_repair[['timestamp_win','station','observe_power_repaired']].merge(df, on=['timestamp_win','station'], how='left')

        # 添加 cap_power_on, cap_power_on_val, observe_power, final_power 列
        df_repaired['timestamp_win'] = pd.to_datetime(df_repaired['timestamp_win'])
        ds_observe_power['timestamp_win'] = pd.to_datetime(ds_observe_power['timestamp_win'])
        df_repaired_adj_cap = df_repaired.merge(ds_observe_power[['timestamp_win','station','observe_power','final_power','cap_power_on','cap_power_on_val']],
                                                on=['timestamp_win','station'], how='left')

        # 添加经纬度列
        area_df['station'] = area_df['plantId']
        df_repaired_add_lng_lat = df_repaired_adj_cap.merge(area_df[['station','lng','lat']], on=['station'], how='left')
        
        # 添加对 observe_power 的 tsfm_predict 的预测列        
        rolling_config = {
            'past_covariate':[],  # 占位字段，不参与计算
            'future_covariate':[],   # 占位字段，不参与计算
            'past_target': ['observe_power'],
            'future_target': [], # 占位字段，不参与计算
            'future_len': self.predict_seq_lens,
        }
        df_tsfm_in = df_repaired_add_lng_lat[["timestamp_win", "station", "observe_power_repaired"]].copy(deep=True).rename(columns={'observe_power_repaired':'observe_power'})
        df_tsfm = rolling_inference(
            m5_model,
            df_tsfm_in,
            config=rolling_config,
            timestamp_cols=("timestamp_win",),
            entity_cols=("timestamp_win", "station"),
            feature_cols=["observe_power"],
        )

        df_repaired_add_tsfm = df_repaired_add_lng_lat.merge(df_tsfm[['timestamp_win', 'station', 'TransformersAdaptedTimesFM3Model']], on=['timestamp_win', 'station'], how='left')
        df_repaired_add_tsfm['tsfm_predict'] = df_repaired_add_tsfm['TransformersAdaptedTimesFM3Model']
        
        ############ end of debug #############
        # 插入 ETL 数据保存，如果后续有新表再这下面平铺添加，比如TSFM推理会产生的新列形成的表
        save_ds_table(
            df_repaired_add_tsfm,
            base_path=self.train_data_saved_dir,
            table_name='ds_trajectory_input',  # 表名
            area=f"province_{prov}_solar",
            predict_type=self.predict_type,
            report_time=self.report_time,
            dtype="float16",
            logger=self.logger
        )
        

    def handle(self):
        start_t = time.time()
        self._refresh_time_range()  # 09.23 fix 时间范围导致的裁剪bug
        self.logger.info(
            f"multi_infer: start to handle..., params: "
            f"report_time: {self.report_time}, "
            f"data_path: {self.data_path}, "
            f"save_path: {self.save_path}, "
            f"predict_type: {self.predict_type}, "
            f"predict_seq_lens: {self.predict_seq_lens}"
            f"checkpoints_dir: {self.checkpoints_dir}, "
            f"config: {self.config},"
            f"only_power: {self.only_power}"
        )

        area = self.areas[0] # fix: 当前只推理 广西省
            
        # 获取DS层特征：离线回测需要注释掉
        prov = re.search(r'^province_(.+?)_solar$', area).group(1)  # 正则表达式提取省份 guangxi
        self.get_feature_store(prov=prov)

        # 读入轨迹数据, bugfix: 使用原始的 df 后续代码会报错
        rtime = datetime.datetime.strptime(self.report_time, "%Y-%m-%d %H:%M:%S").strftime("%Y%m%d%H%M")
        tmp_file_pattern = self.train_data_saved_dir + f"/ds_trajectory_input/area={area}/predict_type={self.predict_type}/date={self.report_time.split()[0]}/{rtime}_*.parquet"
        tmp_parquet_file = sorted(glob.glob(tmp_file_pattern))[-1] # TODO: 如果有修改上游数据，回测使用最新数据
        df = pd.read_parquet(tmp_parquet_file).drop(columns=['update_time']) 
        df['observe_power'] = df['observe_power_repaired']  # bugfix-09.30: 使用算法修补的 observe_power_repaired 列进行替换
        self.logger.info(f"[FIX] observe_power修正成功： shape: {df.shape} ")
        # ===============================================

        self.logger.info(
            f"multi_infer: finish generate infer data..., shape: {df.shape}, cost time: {time.time() - start_t}")

        self.logger.info('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>超短期气象聚合RULES_ULTRA')
        self.logger.info(RULES_ULTRA)

        self.logger.info('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>短期气象聚合 RULES_SHORT')
        self.logger.info(RULES_SHORT)
        if self.predict_type == 'ultra_short':
            df = aggregate_features(df, RULES_ULTRA)
        elif self.predict_type == 'short':
            df = aggregate_features(df, RULES_SHORT)
        else:
            raise ValueError(f'不支持的 self.predict_type=={self.predict_type}')

        self.logger.info(df.iloc[0])

        #### NEW feature: 插入编排推理脚本        #####
        col_his, col_pred = ['general_GHI', 'general_TEMP'], ['general_GHI_predict', 'general_TEMP_predict'] 
        df_result = check_ds_format_abnormal(df[['timestamp_win', 'station'] + col_his + col_pred], 
                                                pred_col_len=self.predict_seq_lens)
        df_abnormal = df_result[df_result['is_abnormal'] == True]
        df_normal = df_result[df_result['is_abnormal'] == False]
        
        ds_prov_input = df[df['station'] == area].merge(
            df_normal, on=['timestamp_win','station'], how='inner').drop(columns=['is_abnormal'])
        ds_station_input = df[~(df['station'] == area)].merge(
            df_normal, on=['timestamp_win','station'], how='inner').drop(columns=['is_abnormal'])
        ds_abnormal_input = df.merge(
            df_abnormal, on=['timestamp_win','station'], how='inner').drop(columns=['is_abnormal'])

        df_orch = {
                    "prov": ds_prov_input,
                    "station": ds_station_input,
                    "abnormal": ds_abnormal_input,
                }
        orch_predict_type = "ultra" if self.predict_type == "ultra_short" else "short"
        self.logger.info(f"[orchestration] start run_orchestration predict_type={orch_predict_type}")
        orchestration_out = run_orchestration(
            df_orch,
            predict_type=orch_predict_type,
            view="scenario",
            entity_cols=("timestamp_win", "station"),
            timestamp_cols=("timestamp_win",),
            batch_size=128,
        )
        self.logger.info(f"[orchestration] run_orchestration done, scenarios: {list(orchestration_out.keys())}")
        ds_result_province = orchestration_out["prov"]
        ds_result_station = orchestration_out["station"]
        ds_result_abnormal = orchestration_out["abnormal"]

        #### end of NEW feature: 插入编排推理脚本 #####

        ###############################################################################################
        # 保存 DS 结果表，来存储每个预测模块的DS层结果
        if self.predict_type == "short":
            # 保存省级的预测结果DS层表
            save_ds_table(
                ds_result_province,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_short_prov',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )
            # 保存站级的预测结果DS层表
            save_ds_table(
                ds_result_station,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_short_station',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )
            # 保存异常的样本的预测结果DS层表
            save_ds_table(
                ds_result_abnormal,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_short_abnormal',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )
        elif self.predict_type == "ultra_short":
            # 保存省级的预测结果DS层表
            save_ds_table(
                ds_result_province,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_ultra_short_prov',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )
            # 保存站级的预测结果DS层表
            save_ds_table(
                ds_result_station,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_ultra_short_station',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )
            # 保存异常的样本的预测结果DS层表
            save_ds_table(
                ds_result_abnormal,
                base_path=self.train_data_saved_dir,
                table_name='ds_trajectory_pred_ultra_short_abnormal',  # 表名
                area=area,
                predict_type=self.predict_type,
                report_time=self.report_time,
                dtype="float16",
                logger=self.logger
            )

        ###############################################################################################

        ds_result_province = ds_result_province[['timestamp_win', 'station', 'observe_power_predict_update']]
        ds_result_province.rename(columns={"observe_power_predict_update": "observe_power_predict"}, inplace=True)

        ds_result_station = ds_result_station[['timestamp_win', 'station', 'observe_power_predict_update']]
        ds_result_station.rename(columns={"observe_power_predict_update": "observe_power_predict"}, inplace=True)

        if 'observe_power_predict_update' in ds_result_abnormal.columns:
            ds_result_abnormal['observe_power_predict'] = ds_result_abnormal['observe_power_predict_update']
        ds_result_abnormal = ds_result_abnormal[['timestamp_win', 'station', 'observe_power_predict']]
        ds_result = pd.concat([ds_result_station, ds_result_province, ds_result_abnormal], ignore_index=True) # Fix: 修复了漏掉的异常的样本，在之前的代码加上 left join

        result_df = ds_to_ods(
            ds_result,
            ensemble_col="observe_power_predict",
            time_col="timestamp_win",
            station_col="station"
            )
        value_cols = result_df.columns.difference(['dtime'])
        result_df[value_cols] = result_df[value_cols].clip(lower=0)  # 负值置零

        result_df = result_df[(result_df['dtime'] >= self.result_s_time) & (result_df['dtime'] <= self.result_e_time)]
        # 夜间结果置零
        result_df = zero_night_hours(result_df)

        if self.predict_type == "short":
            date_str = datetime.datetime.strptime(self.report_time, '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d')
        else:
            date_str = datetime.datetime.strptime(self.report_time, '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d%H%M')

        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        save_full_path = os.path.join(self.save_path, f"hw_nuoya_{date_str}_{self.predict_type}_{area}.parquet")

        result_df.fillna(0).to_parquet(save_full_path)
        self.logger.info(f"结果保存成功：{save_full_path}, shape: {result_df.shape}")

        self.logger.info(f"multi_infer: finish handle... cost time: {time.time() - start_t}")


def zero_night_hours(
        df: pd.DataFrame,
        start_time: str = "20:00",
        end_time: str = "06:00",
        dtime_col: str = "dtime",
) -> pd.DataFrame:
    """
    将 DataFrame 中指定夜间时段的预测值置零。
    时间精度到分钟，支持 15 分钟频率的精确边界控制。

    Args:
        df: 输入 DataFrame，需包含时间列
        start_time: 夜间开始时刻，格式 HH:MM（含），默认 "20:00"
        end_time: 夜间结束时刻，格式 HH:MM（含），默认 "06:00"
        dtime_col: 时间列名，默认 'dtime'

    Returns:
        处理后的 DataFrame（已置零夜间预测值）
    """
    if dtime_col not in df.columns:
        raise ValueError(f"时间列 '{dtime_col}' 不存在，现有列: {list(df.columns)}")

    df = df.copy(deep=True)
    time_str = df[dtime_col].dt.strftime('%H:%M')
    if start_time <= end_time:
        mask = (time_str >= start_time) & (time_str <= end_time)
    else:
        mask = (time_str >= start_time) | (time_str <= end_time)

    pred_cols = [c for c in df.columns if c != dtime_col]
    zeros = int(mask.sum())
    if zeros > 0:
        df.loc[mask, pred_cols] = 0.0
        multi_logger.info(f"夜间置零: {zeros}/{len(df)} ({zeros / len(df) * 100:.1f}%)")
    else:
        multi_logger.info(f"夜间置零: 0/{len(df)} (0.0%) - 该时间范围内无夜间数据")

    multi_logger.info(f"夜间时段: {start_time} ~ {end_time}")
    multi_logger.info(f"影响列数: {len(pred_cols)} 个预测列")
    return df


def _sanitize_for_parquet(val):
    """递归将 ndarray / list / numpy 标量转为 Parquet 友好的原生 Python 类型"""
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.number):
            return val.astype(np.float64).tolist()
        return [_sanitize_for_parquet(v) for v in val.tolist()]
    elif isinstance(val, list):
        return [_sanitize_for_parquet(v) for v in val]
    elif isinstance(val, np.generic):
        return val.item()
    return val

def save_ds_data_cache(df, report_time, area, predict_type, base_save_path):
    report_dt = datetime.datetime.strptime(report_time, '%Y-%m-%d %H:%M:%S')
    date_str = report_dt.strftime('%Y-%m-%d')
    time_str = report_dt.strftime('%H:%M')
    dir_path = os.path.join(
        base_save_path, predict_type,
        f"area={area}", f"date={date_str}", f"time={time_str}",
    )
    os.makedirs(dir_path, exist_ok=True)
    date_full_str = datetime.datetime.strptime(report_time, '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d%H%M')
    save_path = os.path.join(dir_path, f"hw_nuoya_ds_{date_full_str}_{predict_type}_{area}.parquet")

    # === 改进：自动检测并转换所有含 ndarray/list/numpy 标量的列 ===
    df_to_save = df.copy()
    for col in df_to_save.columns:
        sample_series = df_to_save[col].dropna()
        if not sample_series.empty:
            sample = sample_series.iloc[0]
            if isinstance(sample, (np.ndarray, list, np.generic)):
                df_to_save[col] = df_to_save[col].map(_sanitize_for_parquet)
    # =============================================================

    df_to_save.to_parquet(save_path, index=False)
    multi_logger.info(f"[{report_time}] ✓ DS数据保存成功: {save_path}, shape={df.shape}")

def fix_observe_power_tail_miss(df_observe_power, pipeline_backbone, fix_len: int=600):
    """nuoya 算法补全 observe_power 列最后几个点延迟的缺失"""
    def _extract(seq):
        if seq is None:
            return 0, 0, []
        arr = np.atleast_1d(np.asarray(seq, dtype=float))
        if arr.size == 0:
            return 0, 0, []
        nan_pos = np.nonzero(np.isnan(arr))[0]
        pos_idx = int(nan_pos[0]) if len(nan_pos) else int(arr.size)
        start = max(0, pos_idx - fix_len)
        return pos_idx, int(arr.size), arr[start:pos_idx].tolist()

    out = df_observe_power.copy()
    if len(out) == 0:
        return out
    
    extracted = out["observe_power"].apply(_extract)
    out["pos_idx"] = extracted.map(lambda t:t[0])
    seq_len = extracted.map(lambda t: t[1])
    out["observe_power_fixlen"] = extracted.map(lambda t: t[2])

    # 只有“有有效历史”且“确实存在尾部缺失”的行才需要推理
    need_fix = (out["observe_power_fixlen"].map(len) > 0 ) & (out["pos_idx"] < seq_len)
    out["observe_power_fixlen_pred"] = [[] for _ in range(len(out))]

    if need_fix.any():
        infer_input = (
            out.loc[need_fix, ["timestamp_win", "station", "observe_power_fixlen"]].rename(columns={"observe_power_fixlen": "observe_power"})
        )
        pred = unified_inference(
            pipeline_backbone,
            infer_input,
            timestamp_cols=("timestamp_win",),
            entity_cols=("timestamp_win", "station"),
            feature_cols=["observe_power"])
        pred_cols = [c for c in pred.columns if c not in ("timestamp_win", "station")]
        if pred_cols:
            # unified_inference 保持读入顺序 (shuffle=False)，按位置回填最稳
            preds = out["observe_power_fixlen_pred"].tolist()
            for pos, val in zip(np.flatnonzero(need_fix.to_numpy()), pred[pred_cols[0]].tolist()):
                preds[pos] = [] if val is None else val 
            out["observe_power_fixlen_pred"] = preds

    # 修复：用预测结果从 pos_idx 开始填充 observe_power 的尾部缺失
    def _repair(row):
        arr = np.atleast_1d(np.array(row["observe_power"], dtype=float, copy=True))
        pos = int(row["pos_idx"])
        pred_seq = row["observe_power_fixlen_pred"]
        pred_seq = np.atleast_1d(np.asarray([] if pred_seq is None else pred_seq, dtype=float ))
        n_fill = min(max(arr.size - pos, 0), pred_seq.size ) 
        if n_fill > 0:
            arr[pos: pos + n_fill] = pred_seq[:n_fill]
        return arr.tolist()

    out["observe_power_repaired"] = out.apply(_repair, axis=1)
    return out 


if __name__ == '__main__':
    # start_time = datetime.datetime(2026, 8, 10, 0, 00)
    # end_time = datetime.datetime(2026, 8, 16, 23, 45)
    # # interval = datetime.timedelta(minutes=15)
    # interval = datetime.timedelta(days=1)
    # current_time = start_time

    # forecasting_type = "short"  # short, ultra_short

    # if forecasting_type == "ultra_short":
    #     while current_time <= end_time:
    #         t = current_time.strftime("%Y-%m-%d %H:%M:%S")
    #         MultiInfer(
    #             report_time=t,
    #             predict_type=forecasting_type,
    #         ).handle()
    #         current_time += interval

    #         # raise ValueError("STOP!")
    # elif forecasting_type == "short":
    #     while current_time <= end_time:
    #         t = current_time.strftime("%Y-%m-%d %H:%M:%S")
    #         MultiInfer(
    #             report_time=t,
    #             predict_type=forecasting_type,
    #         ).handle()
    #         current_time += interval

    parser = argparse.ArgumentParser(description="multi_infer.py")
    parser.add_argument("--report_time", type=str, required=True)
    parser.add_argument("--predict_type", type=str, required=True, choices=["ultra_short","short"])
    args = parser.parse_args()
    MultiInfer(report_time=args.report_time, predict_type=args.predict_type).handle()

    """
    示例调用代码:
    python multi_infer.py --report_time "2026-10-16 10:00:00" --predict_type short
    """
