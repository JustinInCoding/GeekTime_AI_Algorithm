# -*- coding: utf-8 -*-
"""
R1. 用户画像的模拟与生成

目标：
    自动生成一批结构合理、分布多样的"用户画像"数据，支持自定义生成数量，
    结果存储为 CSV 便于后续分析、建模（如 R2/R3 的分层抽样、R4 的向量化）。

独立同分布（i.i.d.）说明：
    - 同分布：所有用户共享同一组分布参数（见 PROFILE_SCHEMA），
      使用 numpy 向量化一次性采样生成全部样本；
    - 独立性：每个属性的取值仅由自身的边际分布决定（属性间互不依赖，
      样本行与行之间互不影响），这是随机数生成器独立采样天然保证的；
    - 设置随机种子（--seed）仅用于结果可复现，不改变 i.i.d. 性质。

用法：
    conda activate geektime-ai-algotithm
    python R1_generate_user_profiles.py --count 10000 --output user_profiles.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 用户画像关键属性 schema：属性名 -> (类型, 取值范围/分布说明)
# ---------------------------------------------------------------------------
PROFILE_SCHEMA = {
    "user_id":            ("整数",      "1 ~ N，唯一标识"),
    "gender":             ("类别",      "{男, 女}，Bernoulli(0.5)"),
    "age":                ("整数",      "[18, 70]，截断正态 N(35, 10)"),
    "city":               ("类别",      "6 个城市，按权重采样"),
    "city_tier":          ("有序类别",  "{一线, 新一线, 二线}，与 city 对应"),
    "consumption_level":  ("有序类别",  "{低, 中, 高}，权重 [0.4, 0.4, 0.2]"),
    "is_vip":             ("布尔",      "{0, 1}，Bernoulli(0.3)"),
    "active_days":        ("整数",      "[0, 30]，截断正态 N(12, 6)"),
    "monthly_orders":     ("整数",      ">=0，Poisson(3)"),
    "avg_order_value":    ("浮点",      ">0，对数正态 log-N(4.5, 0.8)，中位数约 ¥90"),
    "monthly_spend":      ("派生",      "monthly_orders * avg_order_value，非独立采样"),
}

# 城市及其等级（用于 city / city_tier 两个字段的对应关系）
# 字典结构：key = 城市等级，value = 该等级下的城市列表
CITY_TIERS = {
    "一线":   ["北京", "上海", "深圳"],
    "新一线": ["杭州", "成都"],
    "二线":   ["武汉"],
}

# 列表推导式：把上面的嵌套字典“展开”为扁平的 (城市, 等级) 元组列表，
# 便于后续按索引同时生成 city 与 city_tier 两个字段并保持对应关系。
#
# 写法分解：
#   for tier, city_list in CITY_TIERS.items()
#     —— 外层循环：遍历字典的每个条目，解包出等级 tier 和城市列表 city_list
#         第 1 轮: tier="一线", city_list=["北京", "上海", "深圳"]
#         第 2 轮: tier="新一线", city_list=["杭州", "成都"]
#         第 3 轮: tier="二线", city_list=["武汉"]
#   for city in city_list
#     —— 内层循环：遍历当前等级下的每个城市
#   (city, tier)
#     —— 对每个城市生成一个 (城市, 等级) 二元组
#
# 执行顺序是先外层后内层（与普通 for 循环嵌套一致），等价于：
#   CITIES = []
#   for tier, city_list in CITY_TIERS.items():
#       for city in city_list:
#           CITIES.append((city, tier))
#
# 最终结果（注意顺序与内层遍历一致）：
#   [("北京", "一线"), ("上海", "一线"), ("深圳", "一线"),
#    ("杭州", "新一线"), ("成都", "新一线"), ("武汉", "二线")]
CITIES = [(city, tier) for tier, city_list in CITY_TIERS.items() for city in city_list]
CITY_NAMES = [city for city, _ in CITIES]
CITY_TIER_NAMES = [tier for _, tier in CITIES]
# 城市采样权重（一线最高）
CITY_WEIGHTS = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]


# ---------------------------------------------------------------------------
# 2. 批量生成模拟用户数据（向量化 i.i.d. 采样）
# ---------------------------------------------------------------------------
def generate_user_profiles(n: int, seed: int | None = None) -> pd.DataFrame:
    """生成 n 个用户画像样本，所有属性均为独立同分布采样。"""
    rng = np.random.default_rng(seed)

    n_half = n // 2
    # gender: Bernoulli(0.5)
    gender = np.where(rng.random(n) < 0.5, "男", "女")

    # age: 截断正态 N(35, 10)，取整并裁剪到 [18, 70]
    age = np.clip(np.round(rng.normal(35, 10, n)), 18, 70).astype(int)

    # city / city_tier: 按权重采样，保持对应关系
    # 第 1 步：rng.choice(len(CITIES), size=n, p=CITY_WEIGHTS)
    #   —— 从 0~5（6 个城市的索引）中按权重 CITY_WEIGHTS 独立采样 n 个索引。
    #      例如返回 city_idx[0]=0，表示第 0 个用户抽中了 CITIES[0]=("北京","一线")。
    #      只抽索引、不直接抽城市名，是为了下一步能同时取到 city 和 city_tier。
    city_idx = rng.choice(len(CITIES), size=n, p=CITY_WEIGHTS)
    # 第 2 步：np.array(CITY_NAMES)[city_idx]  —— 高级索引（fancy indexing）
    #   —— 把 CITY_NAMES 转成数组后，用 city_idx 这个整数数组作为下标批量取值：
    #      CITY_NAMES = ["北京", "上海", "深圳", "杭州", "成都", "武汉"]，
    #      city_idx[0]=0  →  city[0] = "北京"。
    #      由于数组索引天然支持整数数组，一次操作就能得到 n 个城市名（向量化，无需循环）。
    city = np.array(CITY_NAMES)[city_idx]
    # 第 3 步：同理，用同一批索引 city_idx 从 CITY_TIER_NAMES 中取值。
    #   —— city 与 city_tier 由“同一个 city_idx”决定，因此二者必然一一对应：
    #      北京必为一线、成都必为新一线，不会出现“北京+二线”这种错位数据。
    city_tier = np.array(CITY_TIER_NAMES)[city_idx]

    # consumption_level: 有序类别，权重 [低 0.4, 中 0.4, 高 0.2]
    consumption_level = rng.choice(
        ["低", "中", "高"], size=n, p=[0.4, 0.4, 0.2]
    )

    # is_vip: Bernoulli(0.3)
    is_vip = (rng.random(n) < 0.3).astype(int)

    # active_days: 截断正态 N(12, 6)，取整并裁剪到 [0, 30]
    active_days = np.clip(np.round(rng.normal(12, 6, n)), 0, 30).astype(int)

    # monthly_orders: 泊松分布 Poisson(3)，生成"月订单数"
    #   rng.poisson(lam, size)：
    #     - 第一个参数 3 = λ（均值/平均发生率），表示每个用户平均每月下 3 单。
    #       该值是人工设计的超参数（见顶部 PROFILE_SCHEMA），非推导得出，
    #       依据是电商场景下普通用户月订单量以个位数为主，取均值 3 单较合理。
    #     - 第二个参数 n = size，一次性采样 n 个独立同分布（i.i.d.）样本。
    #   为什么用泊松分布：
    #     - 适合建模"固定时间内独立发生的事件次数"（如每月下单数）；
    #     - 取值必须是非负整数（订单数不可能为负或小数）；
    #     - 均值 = 方差 = λ，即均值 3、波动约 3。
    monthly_orders = rng.poisson(3, n)

    # avg_order_value: 对数正态分布 log-N(4.5, 0.8)，生成"平均客单价"
    #   自内向外分三层理解：
    #     1) rng.normal(4.5, 0.8, n)
    #        —— 先从正态分布采样 n 个值：均值 loc=4.5、标准差 scale=0.8。
    #          注意这里 4.5 是对数空间（log 尺度）上的均值，不是最终价格。
    #     2) np.exp(...)
    #        —— 对采样结果取 e 的指数，把对数空间的值"还原"回真实价格。
    #          若 X ~ N(4.5, 0.8)，则 exp(X) 服从对数正态分布（log-normal）。
    #          结果全部 > 0（价格不可能为负），且分布右偏：大部分用户客单价
    #          集中在低位，少数高消费用户把均值拉高，符合真实消费场景。
    #     3) np.round(..., 2)
    #        —— 四舍五入保留两位小数，得到最终价格（如 ¥88.50）。
    #   为什么用 4.5 / 0.8：这也是人工设计的超参数（见 PROFILE_SCHEMA），
    #     对应真实价格的中位数 exp(4.5) ≈ ¥90，且量级在几十到几百元之间，
    #     符合电商平台主流客单价范围。
    avg_order_value = np.round(np.exp(rng.normal(4.5, 0.8, n)), 2)

    # 派生字段：月消费额（由 monthly_orders 与 avg_order_value 确定性计算）
    monthly_spend = np.round(monthly_orders * avg_order_value, 2)

    df = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "gender": gender,
            "age": age,
            "city": city,
            "city_tier": city_tier,
            "consumption_level": consumption_level,
            "is_vip": is_vip,
            "active_days": active_days,
            "monthly_orders": monthly_orders,
            "avg_order_value": avg_order_value,
            "monthly_spend": monthly_spend,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 3. 摘要统计与主流程
# ---------------------------------------------------------------------------
def print_schema() -> None:
    print("=" * 78)
    print("用户画像属性 schema（属性 -> 类型 / 取值范围）")
    print("=" * 78)
    for name, (dtype, desc) in PROFILE_SCHEMA.items():
        print(f"  {name:<18s} {dtype:<8s} {desc}")


def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("生成结果摘要")
    print("=" * 78)
    print(f"样本数: {len(df)}  列数: {df.shape[1]}")
    print("\n-- 类别/布尔属性分布 --")
    for col in ["gender", "city", "city_tier", "consumption_level", "is_vip"]:
        dist = df[col].value_counts(normalize=True).round(4)
        print(f"  {col}: " + ", ".join(f"{k}={v:.2%}" for k, v in dist.items()))
    print("\n-- 数值属性统计 --")
    num_cols = ["age", "active_days", "monthly_orders", "avg_order_value", "monthly_spend"]
    print(df[num_cols].describe().round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成模拟用户画像数据（i.i.d. 采样）并导出 CSV"
    )
    parser.add_argument("--count", type=int, default=10000,
                        help="生成用户数量（默认 10000）")
    parser.add_argument("--output", type=str, default="user_profiles.csv",
                        help="输出 CSV 路径（默认 user_profiles.csv）")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子，便于结果复现（默认 None 表示每次随机）")
    args = parser.parse_args()

    if args.count <= 0:
        raise ValueError("--count 必须为正整数")

    print_schema()
    df = generate_user_profiles(args.count, seed=args.seed)

    print_summary(df)

    # 使用 utf-8-sig 编码，便于 Excel 直接打开中文不乱码
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    size_kb = os.path.getsize(args.output) / 1024
    print(f"\n已保存到: {os.path.abspath(args.output)}（{size_kb:.1f} KB）")


if __name__ == "__main__":
    main()
