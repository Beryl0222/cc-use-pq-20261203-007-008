# 货箱接续软分配算子

这套 TypeScript 算子用来试算到达批次和接续班次的分配，给出指定边际和代价下的货量估计、目标灵敏度及可回查制品。示例使用虚构批次，输出是连续货量估计。

## 运行

```sh
npm run build
npm start -- solve examples/transfer.json /tmp/transfer.json
npm start -- fitStations examples/stations.json /tmp/stations.json
npm start -- verify /tmp/stations.json
npm start -- direction examples/transfer.json examples/direction.json /tmp/transfer-direction.json
npm test
npm run acceptance
```

输入有 `left`、`right`、`arcs`、`features`、`coefficients`、`temperature` 及算例名称。两侧同名编号可用，连接编号在算例内唯一，连接两端组合不重复。只在清单的边上分配。每边代价等于基础代价与特征点积之和；最小化运输代价与熵代价之和，输出记为正值的势以温度缩放。两侧边际按各自相对误差一同核对；小于一单位的边际使用绝对误差。非零输入量最少万分之一单位。结果依稳定编号排序，方向向量也按连接编号的升序。

先通过二部流找能满足边际的可行支撑。结构零与边际为零分别报告。样本中可能有结构零上的较低代价，较低的代价仍无法挪用其他必要的货量。过大的代价差可能让实际正支撑在浮点结果中下溢，此状态保留边际诊断，无法提供有保证的梯度。

`rules` 可提供 `sweeps`、`tolerance`、`visits`、`checkEvery`。一次双侧扫描计四遍数值边访问，包括计算各侧对数和的最大值与指数累加。一项边量核对计一遍。结构预检、报告汇总和参数校对无需占用此数值预算；一般规模受输入上限约束。`checkpoint RUN OUTPUT` 导出断点，请把生成的文件作为下一次 `solve` 的第四个参数，同时提供新运行选项。断点只属于完全相同的边际、允许连接、代价和温度。

## 分析与核对

- `compare` 比较两个已验算的分配制品。连接编号相同但两端变化时单列。
- `audit` 查看分量边际、结构零、数值预算及方向资格。`range` 接受 `{"arcs":["ax"]}`，返回逐条边在可行域的各自上下界。
- `direction` 比较成本方向解析结果、有限差分与转置内积。接收 `costDirection` 及可选的 `seed`、`step`、`solve`、`linear`。
- `adjoint` 接收 `seed` 及可选的 `solve`、`linear`，返回连接及特征方向。被约束抵消的公共特征方向为零。
- `fit` 接收 `observations` 数组，每项含 `arc`、`value`、`weight`，可同时指定系数界限、正则、步长和求解次数。断点可以继续迭代。更改观测或者代价基线后重新拟合。
- `fitStations` 接收 `stations` 数组，每站有 `name`、`problem`、可选的 `observations` 和 `features`。各站保留自己的允许边、边际与特征口径（`features` 把本站标签映射到公共口径），同名坐标才可能共享。每项观测另有 `source` 与 `future`。只有独立来源在足够场站上都有的坐标才作为公共参数；其余坐标留在该站地方偏移里，公共参数与地方偏移同时拟合，地方偏移按 `localRidge` 收缩。`holdout.sources` 指定按来源保留的独立批次，`holdout.fraction` 按 `seed` 抽取。同一来源跨站复述只算一份证据，不进入改善汇总；同一来源同时含已见与未来读数、或只有未来读数时整组不出现在拟合里，只作事后证据。同一场站没有配对观测时沿用该站原有代价重算分配，不借用其他站货量。`change` 给出 `station`、`feature`、`delta`，`kind` 为 `local` 时只允许本场站代价移动，为 `common` 时按声明影响所有站；报告逐站列出代价变化量、外溢场站与是否可作证据。检查点只续算轮数，可以不改变其他选项。报告的 `evidence.state` 为 `cross-station` 时才代表未参与拟合的站有独立来源读数；`improved` 只在这样的场站存在、且这些独立来源上的偏差比初始口径更小时为真。`evidence.sources.quarantined` 与 `duplicated` 列出被排除或被降级为普通训练用的同源记录。
- `observations` 和 `identify` 接收 `probes`，每条有 `name`、`arcs`、`measured`、`variance`。读数可以缺省成 `null`。共同边的读数在偏差报告中单列，辨识以给定有效观测额外报告局部雅可比的秩。
- `price` 对照不带熵的最小运输代价，核对温度变化的边量响应。`trace` 接受 `low`、`high`、`points`。
- `closures` 接收若干带名称的断边组，分别从相同的未执行计划重新求解。`frontier` 批量比较参数；`select` 对每组结果应用调用方的上下界后保留互不压倒的候选。
- `batch` 在一次可控预算下顺次处理多个独立算例。用 `npm start -- help` 查看所有参数。

核心入口也可通过 `artifact/run`、`support/prepare` 和 `numeric/adjoint` 独立调用，数值求解只依赖本地数据。
