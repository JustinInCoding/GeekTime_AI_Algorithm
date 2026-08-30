# 学习笔记

## NumPy `round` 方法

**一句话总结**：`np.round(a, decimals=0)` 将数组 `a` 中每个元素四舍五入到指定小数位数（`decimals`），并返回一个**新数组**（不修改原数组），支持正、负小数位数（如 `decimals=-1` 表示四舍五入到十位）。

补充要点：
- 采用**银行家舍入**（round half to even）：恰好为 0.5 时舍入到最近的偶数，如 `np.round(2.5)` → `2`，`np.round(3.5)` → `4`（与 Python 内置 `round` 一致）。
- 常用写法：`np.round(x, 2)` 保留两位小数；`round(x)` 取整。
- 在本周 R1 脚本中用于 `avg_order_value` 与 `monthly_spend` 保留两位小数、`age` 与 `active_days` 取整。

## NumPy `rng.normal` 方法（Generator 随机数）

**一句话总结**：`rng.normal(loc=0.0, scale=1.0, size=None)` 从均值 `loc`、标准差 `scale` 的正态分布中一次性采样 `size` 个独立同分布（i.i.d.）随机数，返回一个 numpy 数组，`size` 为整数时返回一维数组、为元组时返回多维数组。

补充要点：
- 使用方式：`rng = np.random.default_rng(seed)` 先创建 Generator 对象，再调用 `rng.normal(...)`；这也是官方推荐的现代写法（区别于旧的 `np.random.normal`）。
- 参数含义：`loc` = 均值 μ，`scale` = 标准差 σ（**注意不是方差**）。
- 方差与标准差的区别：方差 = 各数据与均值差的平方的平均值（σ²，量纲为原始数据的平方），标准差 = 方差的算术平方根（σ，量纲与原始数据一致），因此标准差更直观、更常用；如 R1 中 N(35,10) 表示均值 35、标准差 10（即方差 100），描述年龄围绕 35 岁平均波动 10 岁。
- 与 `rng.random` 的关系：`rng.random` 采样 `[0, 1)` 均匀分布，`rng.normal` 采样正态分布，二者都属于同分布的 i.i.d. 随机采样。
- 在 R1 脚本中用于生成 `age`（截断正态 N(35,10)，再用 `np.clip` 裁剪到 [18,70]）与 `active_days`（N(12,6)，裁剪到 [0,30]）；配合 `np.round` 取整、`np.clip` 限幅。

## NumPy `rng.poisson` 方法

**一句话总结**：`rng.poisson(lam, size=None)` 从均值为 `lam`（λ）的泊松分布中一次性采样 `size` 个独立同分布的非负整数。

补充要点：
- 泊松分布适合建模"**固定时间内独立发生的事件次数**"（如每月下单数、每分钟来电数），取值只能是 0, 1, 2, ...（非负整数）。
- **均值 = 方差 = λ**，即均值 3 时波动也约 3。
- R1 中 `rng.poisson(3, n)` 的 `3` 是**人工设计的超参数**（写于 `PROFILE_SCHEMA`，非推导得出）：假设普通用户每月平均下 3 单，符合电商场景以个位数为主的订单量。

## NumPy `rng.choice` 方法

**一句话总结**：`rng.choice(a, size=None, p=None)` 从数组 `a` 中按概率权重 `p` 独立采样 `size` 个元素（`p` 省略时等概率）。

补充要点：
- 支持从**索引**中采样：`rng.choice(len(CITIES), size=n, p=CITY_WEIGHTS)` 先抽索引，再配合高级索引批量取属性值。
- R1 中用于 `city`/`city_tier`（按城市权重）与 `consumption_level`（权重 [0.4, 0.4, 0.2]）。

## 高级索引（fancy indexing）

**一句话总结**：用整数数组（或布尔数组）作为下标一次批量取出多个元素，是向量化取值的核心写法。

补充要点：
- 写法：`np.array(CITY_NAMES)[city_idx]`，`city_idx` 是索引数组。
- R1 中 `city` 与 `city_tier` **共用同一个 `city_idx`**，从而机制上保证二者一一对应（北京必为一线，不会错位）。

## 嵌套列表推导式

**一句话总结**：`[(city, tier) for tier, city_list in d.items() for city in city_list]` 把嵌套字典"展开"成扁平的元组列表，外层 `for` 在前、内层 `for` 在后（与普通嵌套循环顺序一致）。

补充要点：
- 等价写法：
  ```python
  CITIES = []
  for tier, city_list in CITY_TIERS.items():
      for city in city_list:
          CITIES.append((city, tier))
  ```
- R1 中用于把 `{"一线": ["北京", ...], ...}` 展开为 `[("北京","一线"), ...]`，供索引采样使用。

## NumPy `rng.normal` + `np.exp`：对数正态分布

**一句话总结**：若 `X ~ N(μ, σ)`，则 `exp(X)` 服从对数正态分布 log-N(μ, σ)，用于建模恒为正、右偏的数值（如价格、收入）。

补充要点：
- R1 中 `np.exp(rng.normal(4.5, 0.8, n))` 的 `4.5` 是**对数空间**的均值，对应真实价格的中位数 `exp(4.5) ≈ ¥90`。
- 右偏含义：多数用户客单价集中在低位，少数高消费用户把均值拉高，符合真实消费场景。

## 核心概念：i.i.d.（独立同分布）

**一句话总结**：i.i.d. = independent and identically distributed，指样本之间相互独立、且来自同一个分布。

补充要点：
- **同分布**：所有用户共享同一组分布参数（R1 中集中定义在 `PROFILE_SCHEMA`），向量化一次采样生成全部样本；
- **独立性**：每个属性的取值仅由自身边际分布决定（属性间互不依赖、行与行互不影响）；
- 设置随机种子（`default_rng(seed)`）仅用于结果可复现，不改变 i.i.d. 性质。

## 其他 R1 用到的 API 速查

- `np.clip(x, a, b)`：把数组裁剪到 `[a, b]` 区间内（R1 中用于年龄/活跃天数的范围限幅）。
- `np.where(cond, x, y)`：按条件逐元素选择，`cond` 为真取 `x`、否则取 `y`（R1 中用于按概率 0.5 生成性别）。
- `np.arange(1, n+1)`：生成 1~n 的整数序列（R1 中用于 `user_id`）。
- `rng.random(n)`：采样 n 个 `[0, 1)` 均匀分布值，与阈值比较可模拟伯努利分布（如 `is_vip`、`gender`）。
