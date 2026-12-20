# AfterSaleGuard 统一 RAG 评测

原始自建问题，按标注的查询时点或模拟已授权订单的下单时点选版。标注 ID 只参与评分。模型为 text-embedding-v3（1024 维）和 gte-rerank-v2。每道题都经过真实接口采集，以下结果由严格快照重放生成。

| 指标 | 结果 | 统计口径 |
|---|---|---|
| 子块 Hit@3 | 13/16（81.25%） | 首轮精排前三个子块中至少一个属于标注主条款，包含辅助竞争 |
| Top-1 Hit Rate | 13/16（81.25%） | 首轮第一条正式父规则正确 |
| Recall@3 | 15/16（93.75%） | 每题一个主条款，首轮正式父规则前三，未展开 |
| MRR@3 | 0.8750 | 首轮正式父规则倒数排名均值，缺失计零 |
| Off-Target Rate | 0/33（0.00%） | 所有轮次实际选入的正式与辅助父节点中，版本、品类或来源不合法的比例 |
| 直接证据齐全 | 12/16（75.00%） | 首轮正式父条款覆盖全部必需 ID |
| 展开后首轮齐全 | 16/16（100.00%） | 含同版关联例外 |
| Required Completeness | 16/16（100.00%） | 最后一轮展开后的必需证据齐全率 |
| Rewrite Recovery | 触发 0，恢复 0 | 无触发时恢复率不可估计 |
| Citation Accuracy | 16/16 | 已回答问题中，引用覆盖必需 ID、属于同版正式上下文并与正文一致 |
| Answer Accuracy | 未测 | 无独立的逐题答案正确性标注，模板输出和引用通过率不能代替 |
| 在线 RAG 时延 | 均值 278.53 ms，中位数 285.28 ms，最大 323.63 ms | 采集时每题一次，从 ask 到模板校验结束，不含初始化、建库、聊天模型 |
| Cost | 未测 | 未取得可核对的计费明细 |

## 逐题明细

命中列按子块前三、正式主条款名次、展开前齐全、最终齐全排列。耗时单位为毫秒，分别为在线查询向量、精排及端到端。父条款只显示版本之后的后缀。

| 题号与原问题 | 版本 | 子块 | 名次 | 直接 | 最终 | 改写 | 引用 | 状态 | 正式父条款顺序 | 辅助 | 字符 | 向量 / 精排 / 总计 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q01 现在生鲜签收后多少小时内可以申请售后，多少钱以内自动退款？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | timelimit_and_auto | fresh_v2_chapter_1 | 1219 | 139.27 / 128.37 / 270.31 |
| Q02 11月10号下的生鲜单，16号才签收，签收后还能按多少小时内退？自动审批门槛是多少？ | fresh_v1 | 是 | 2 | 是 | 是 | 0 | 是 | ok | compound_split、timelimit_and_auto | 无 | 797 | 195.07 / 105.68 / 302.41 |
| Q03 2026年11月14日23点59分59秒下单的生鲜商品，适用旧版48小时还是新版24小时？ | fresh_v1 | 否 | 2 | 是 | 是 | 0 | 是 | ok | frozen_thaw、timelimit_and_auto、compound_split | fresh_v1_chapter_1 | 1262 | 139.19 / 122.30 / 263.20 |
| Q04 11月15日零点整下单的生鲜售后时限和自动退款上限是多少？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | timelimit_and_auto | fresh_v2_chapter_1 | 1219 | 114.04 / 110.08 / 225.53 |
| Q05 冷冻生鲜冷链配送异常导致解冻化水怎么申请退款，有什么例外情况？ | fresh_v2 | 是 | 1 | 否 | 是 | 0 | 是 | ok | frozen_thaw | 无 | 996 | 168.09 / 105.26 / 274.89 |
| Q06 11月5号下单的冷冻海鲜收货时冰袋化水软化，怎么赔付？ | fresh_v1 | 是 | 1 | 否 | 是 | 0 | 是 | ok | frozen_thaw | 无 | 1083 | 182.18 / 105.99 / 289.69 |
| Q07 虾化了还能退吗 | fresh_v2 | 是 | 1 | 否 | 是 | 0 | 是 | ok | frozen_thaw、timelimit_and_auto、compound_split | 无 | 996 | 121.21 / 119.17 / 241.62 |
| Q08 海鲜到家全软了出水能退不 | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | frozen_thaw、exception_buyer_storage、timelimit_and_auto | 无 | 996 | 118.32 / 192.81 / 312.33 |
| Q09 冻肉快递箱里摸着都不硬了，11月8号买的，能退多少？ | fresh_v1 | 否 | 1 | 是 | 是 | 0 | 是 | ok | frozen_thaw、exception_buyer_storage、compound_split | 无 | 1083 | 167.19 / 152.11 / 320.72 |
| Q10 买家签收时冷链完好，放客厅一晚上忘放冰箱变臭了能赔吗？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | exception_buyer_storage、frozen_thaw | 无 | 451 | 217.61 / 104.68 / 323.63 |
| Q11 10月底买的生鲜，签收后忘记放冷冻室导致化水，能走售后吗？ | fresh_v1 | 否 | 未命中 | 否 | 是 | 0 | 是 | ok | frozen_thaw | 无 | 524 | 174.34 / 105.06 / 280.87 |
| Q12 我想退烂掉的生鲜部分金额，同时把满减优惠券和运费也退给我，系统怎么处理？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | compound_split | 无 | 368 | 186.24 / 105.99 / 293.72 |
| Q13 11月初的生鲜订单既要退货款又要补发优惠券和退邮费，怎么拆单？ | fresh_v1 | 是 | 1 | 是 | 是 | 0 | 是 | ok | compound_split | 无 | 388 | 114.25 / 118.69 / 234.47 |
| Q14 车厘子捂烂了还要退我优惠券和邮费，能一起自动退吗？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | compound_split、frozen_thaw、timelimit_and_auto | 无 | 368 | 179.43 / 120.72 / 301.54 |
| Q15 生鲜退款金额超过 30 元为什么没有直接自动到账？ | fresh_v2 | 是 | 1 | 是 | 是 | 0 | 是 | ok | timelimit_and_auto | 无 | 753 | 127.60 / 102.02 / 230.90 |
| Q16 10月份下单时生鲜退款 45 元为什么能自动退，超过 50 元才要审核？ | fresh_v1 | 是 | 1 | 是 | 是 | 0 | 是 | ok | timelimit_and_auto、frozen_thaw、compound_split | 无 | 797 | 147.87 / 141.23 / 290.58 |

首位未命中的题目为 Q02、Q03、Q11。首轮通过关联展开补齐的题目为 Q05、Q06、Q07、Q11。

这是小样本工程回归集，正式手册已按企业业务术语规范化，结果仍不能外推至未见真实客服流量。分数在各自通道内排序，不能跨通道比较。

## 脱敏检索轨迹

子块 ID 的井号前是父 ID。每个阶段按实际顺序列出，分数最多保留八位小数。

### Q04　11月15日零点整下单的生鲜售后时限和自动退款上限是多少？

北京时间 2026-11-15T00:00:00+08:00，选用 fresh_v2。改写 0 次。

第 1 轮使用 11月15日零点整下单的生鲜售后时限和自动退款上限是多少？

过滤保留 fresh_food / fresh_v2 / policy_rule + policy_support 共 24 个子块。

~~~text
fresh_v2_chapter_1#001
fresh_v2_chapter_1#002
fresh_v2_chapter_1#003
fresh_v2_timelimit_and_auto#001
fresh_v2_timelimit_and_auto#002
fresh_v2_timelimit_and_auto#003
fresh_v2_timelimit_and_auto#004
fresh_v2_timelimit_and_auto#005
fresh_v2_frozen_thaw#001
fresh_v2_frozen_thaw#002
fresh_v2_frozen_thaw#003
fresh_v2_frozen_thaw#004
fresh_v2_chapter_4#001
fresh_v2_chapter_4#002
fresh_v2_chapter_4#003
fresh_v2_chapter_4#004
fresh_v2_chapter_4#005
fresh_v2_exception_buyer_storage#001
fresh_v2_exception_buyer_storage#002
fresh_v2_exception_buyer_storage#003
fresh_v2_compound_split#001
fresh_v2_compound_split#002
fresh_v2_chapter_7#001
fresh_v2_chapter_7#002
~~~

**bm25**

~~~text
 1  fresh_v2_chapter_1#002  7.39480094
 2  fresh_v2_chapter_1#003  6.48327098
 3  fresh_v2_chapter_1#001  5.09105649
 4  fresh_v2_frozen_thaw#001  5.03684232
 5  fresh_v2_exception_buyer_storage#001  3.75872522
 6  fresh_v2_timelimit_and_auto#005  3.66858556
 7  fresh_v2_timelimit_and_auto#001  3.64730147
 8  fresh_v2_timelimit_and_auto#004  3.35293244
 9  fresh_v2_timelimit_and_auto#002  3.16739559
10  fresh_v2_compound_split#002  3.15046532
~~~

**dense**

~~~text
 1  fresh_v2_chapter_1#003  0.79930067
 2  fresh_v2_timelimit_and_auto#002  0.79774344
 3  fresh_v2_timelimit_and_auto#005  0.79237074
 4  fresh_v2_chapter_1#002  0.79179788
 5  fresh_v2_timelimit_and_auto#003  0.78795981
 6  fresh_v2_timelimit_and_auto#004  0.78722912
 7  fresh_v2_chapter_1#001  0.77324891
 8  fresh_v2_timelimit_and_auto#001  0.75508636
 9  fresh_v2_compound_split#002  0.73822212
10  fresh_v2_exception_buyer_storage#001  0.70673728
~~~

**rrf**

~~~text
 1  fresh_v2_chapter_1#003  0.03252247
 2  fresh_v2_chapter_1#002  0.03201844
 3  fresh_v2_timelimit_and_auto#005  0.03102453
 4  fresh_v2_chapter_1#001  0.03079839
 5  fresh_v2_timelimit_and_auto#002  0.03062179
 6  fresh_v2_timelimit_and_auto#004  0.02985740
 7  fresh_v2_exception_buyer_storage#001  0.02967033
 8  fresh_v2_timelimit_and_auto#001  0.02963126
 9  fresh_v2_compound_split#002  0.02877847
10  fresh_v2_frozen_thaw#001  0.01562500
11  fresh_v2_timelimit_and_auto#003  0.01538462
~~~

**rerank**

~~~text
 1  fresh_v2_chapter_1#002  0.54643273
 2  fresh_v2_timelimit_and_auto#004  0.43659616
 3  fresh_v2_chapter_1#003  0.42446437
 4  fresh_v2_chapter_1#001  0.42125661
 5  fresh_v2_timelimit_and_auto#003  0.39994544
 6  fresh_v2_timelimit_and_auto#005  0.38341129
 7  fresh_v2_timelimit_and_auto#001  0.36662766
 8  fresh_v2_timelimit_and_auto#002  0.35644080
 9  fresh_v2_compound_split#002  0.28037216
10  fresh_v2_exception_buyer_storage#001  0.26727399
11  fresh_v2_frozen_thaw#001  0.25087621
~~~

**精排子块与父章节的映射**

~~~text
fresh_v2_chapter_1#002 -> fresh_v2_chapter_1
fresh_v2_timelimit_and_auto#004 -> fresh_v2_timelimit_and_auto
fresh_v2_chapter_1#003 -> fresh_v2_chapter_1
fresh_v2_chapter_1#001 -> fresh_v2_chapter_1
fresh_v2_timelimit_and_auto#003 -> fresh_v2_timelimit_and_auto
fresh_v2_timelimit_and_auto#005 -> fresh_v2_timelimit_and_auto
fresh_v2_timelimit_and_auto#001 -> fresh_v2_timelimit_and_auto
fresh_v2_timelimit_and_auto#002 -> fresh_v2_timelimit_and_auto
fresh_v2_compound_split#002 -> fresh_v2_compound_split
fresh_v2_exception_buyer_storage#001 -> fresh_v2_exception_buyer_storage
fresh_v2_frozen_thaw#001 -> fresh_v2_frozen_thaw
~~~

- 正式父条款为 fresh_v2_timelimit_and_auto
- 辅助候选为 fresh_v2_chapter_1
- 关联展开新增 无。展开去重后为 fresh_v2_timelimit_and_auto
- 证据校验结果为 ok，必需条款为 fresh_v2_timelimit_and_auto。

最终上下文 1219 字符，保留辅助章节 fresh_v2_chapter_1。生成状态为 ok。

> 依据 fresh_v2_timelimit_and_auto（fresh_v2）：适用 fresh_v2，须在签收后 24 小时内凭有效凭证申请售后；符合条件且金额小于等于 30 元进入自动退款，超过 30 元走人工审批，最终结果以核验与审批为准。

正式引用为 fresh_v2_timelimit_and_auto。

### Q08　海鲜到家全软了出水能退不

北京时间 2026-11-21T16:00:00+08:00，选用 fresh_v2。改写 0 次。

第 1 轮使用 海鲜到家全软了出水能退不

过滤保留 fresh_food / fresh_v2 / policy_rule + policy_support 共 24 个子块。

~~~text
fresh_v2_chapter_1#001
fresh_v2_chapter_1#002
fresh_v2_chapter_1#003
fresh_v2_timelimit_and_auto#001
fresh_v2_timelimit_and_auto#002
fresh_v2_timelimit_and_auto#003
fresh_v2_timelimit_and_auto#004
fresh_v2_timelimit_and_auto#005
fresh_v2_frozen_thaw#001
fresh_v2_frozen_thaw#002
fresh_v2_frozen_thaw#003
fresh_v2_frozen_thaw#004
fresh_v2_chapter_4#001
fresh_v2_chapter_4#002
fresh_v2_chapter_4#003
fresh_v2_chapter_4#004
fresh_v2_chapter_4#005
fresh_v2_exception_buyer_storage#001
fresh_v2_exception_buyer_storage#002
fresh_v2_exception_buyer_storage#003
fresh_v2_compound_split#001
fresh_v2_compound_split#002
fresh_v2_chapter_7#001
fresh_v2_chapter_7#002
~~~

**bm25**

~~~text
 1  fresh_v2_chapter_7#001  2.46243684
 2  fresh_v2_exception_buyer_storage#002  1.85695988
 3  fresh_v2_timelimit_and_auto#001  1.81775422
 4  fresh_v2_chapter_7#002  1.79876571
 5  fresh_v2_timelimit_and_auto#003  1.65207444
~~~

**dense**

~~~text
 1  fresh_v2_frozen_thaw#002  0.66289556
 2  fresh_v2_frozen_thaw#003  0.64300948
 3  fresh_v2_timelimit_and_auto#005  0.63339990
 4  fresh_v2_exception_buyer_storage#003  0.63209045
 5  fresh_v2_exception_buyer_storage#002  0.63205147
 6  fresh_v2_timelimit_and_auto#001  0.62812412
 7  fresh_v2_timelimit_and_auto#004  0.62499714
 8  fresh_v2_frozen_thaw#004  0.62214535
 9  fresh_v2_exception_buyer_storage#001  0.61758065
10  fresh_v2_frozen_thaw#001  0.61690009
~~~

**rrf**

~~~text
 1  fresh_v2_exception_buyer_storage#002  0.03151365
 2  fresh_v2_timelimit_and_auto#001  0.03102453
 3  fresh_v2_chapter_7#001  0.01639344
 4  fresh_v2_frozen_thaw#002  0.01639344
 5  fresh_v2_frozen_thaw#003  0.01612903
 6  fresh_v2_timelimit_and_auto#005  0.01587302
 7  fresh_v2_chapter_7#002  0.01562500
 8  fresh_v2_exception_buyer_storage#003  0.01562500
 9  fresh_v2_timelimit_and_auto#003  0.01538462
10  fresh_v2_timelimit_and_auto#004  0.01492537
11  fresh_v2_frozen_thaw#004  0.01470588
12  fresh_v2_exception_buyer_storage#001  0.01449275
13  fresh_v2_frozen_thaw#001  0.01428571
~~~

**rerank**

~~~text
 1  fresh_v2_frozen_thaw#002  0.17682658
 2  fresh_v2_frozen_thaw#004  0.16821030
 3  fresh_v2_exception_buyer_storage#003  0.16679653
 4  fresh_v2_chapter_7#001  0.16665538
 5  fresh_v2_frozen_thaw#003  0.16348051
 6  fresh_v2_exception_buyer_storage#001  0.16290601
 7  fresh_v2_exception_buyer_storage#002  0.16187164
 8  fresh_v2_frozen_thaw#001  0.16022558
 9  fresh_v2_timelimit_and_auto#001  0.15931670
10  fresh_v2_chapter_7#002  0.15833215
11  fresh_v2_timelimit_and_auto#004  0.15718088
12  fresh_v2_timelimit_and_auto#005  0.15601024
13  fresh_v2_timelimit_and_auto#003  0.15351050
~~~

**精排子块与父章节的映射**

~~~text
fresh_v2_frozen_thaw#002 -> fresh_v2_frozen_thaw
fresh_v2_frozen_thaw#004 -> fresh_v2_frozen_thaw
fresh_v2_exception_buyer_storage#003 -> fresh_v2_exception_buyer_storage
fresh_v2_chapter_7#001 -> fresh_v2_chapter_7
fresh_v2_frozen_thaw#003 -> fresh_v2_frozen_thaw
fresh_v2_exception_buyer_storage#001 -> fresh_v2_exception_buyer_storage
fresh_v2_exception_buyer_storage#002 -> fresh_v2_exception_buyer_storage
fresh_v2_frozen_thaw#001 -> fresh_v2_frozen_thaw
fresh_v2_timelimit_and_auto#001 -> fresh_v2_timelimit_and_auto
fresh_v2_chapter_7#002 -> fresh_v2_chapter_7
fresh_v2_timelimit_and_auto#004 -> fresh_v2_timelimit_and_auto
fresh_v2_timelimit_and_auto#005 -> fresh_v2_timelimit_and_auto
fresh_v2_timelimit_and_auto#003 -> fresh_v2_timelimit_and_auto
~~~

- 正式父条款为 fresh_v2_frozen_thaw、fresh_v2_exception_buyer_storage、fresh_v2_timelimit_and_auto
- 辅助候选为 无
- 关联展开新增 无。展开去重后为 fresh_v2_frozen_thaw、fresh_v2_exception_buyer_storage、fresh_v2_timelimit_and_auto
- 证据校验结果为 ok，必需条款为 fresh_v2_exception_buyer_storage、fresh_v2_frozen_thaw。

最终上下文 996 字符，保留辅助章节 无。生成状态为 ok。

> 依据 fresh_v2_frozen_thaw（fresh_v2）、fresh_v2_exception_buyer_storage（fresh_v2）：适用 fresh_v2，须在签收后 24 小时内凭有效凭证申请售后；符合条件且金额小于等于 30 元进入自动退款，超过 30 元走人工审批，最终结果以核验与审批为准。冷冻生鲜若因冷链配送异常导致收货时即解冻化水，可按损毁比例申请部分退款。经核实因买家签收后保存不当导致解冻或变质的除外，不在生鲜售后赔付范围内；未核实收货时冷链状态与签收后保存情况前，须先追问核实，不得直接按保存不当拒退。

正式引用为 fresh_v2_exception_buyer_storage、fresh_v2_frozen_thaw。

### Q09　冻肉快递箱里摸着都不硬了，11月8号买的，能退多少？

北京时间 2026-11-08T18:00:00+08:00，选用 fresh_v1。改写 0 次。

第 1 轮使用 冻肉快递箱里摸着都不硬了，11月8号买的，能退多少？

过滤保留 fresh_food / fresh_v1 / policy_rule + policy_support 共 25 个子块。

~~~text
fresh_v1_chapter_1#001
fresh_v1_chapter_1#002
fresh_v1_chapter_1#003
fresh_v1_timelimit_and_auto#001
fresh_v1_timelimit_and_auto#002
fresh_v1_timelimit_and_auto#003
fresh_v1_timelimit_and_auto#004
fresh_v1_timelimit_and_auto#005
fresh_v1_timelimit_and_auto#006
fresh_v1_frozen_thaw#001
fresh_v1_frozen_thaw#002
fresh_v1_frozen_thaw#003
fresh_v1_frozen_thaw#004
fresh_v1_chapter_4#001
fresh_v1_chapter_4#002
fresh_v1_chapter_4#003
fresh_v1_chapter_4#004
fresh_v1_exception_buyer_storage#001
fresh_v1_exception_buyer_storage#002
fresh_v1_exception_buyer_storage#003
fresh_v1_compound_split#001
fresh_v1_compound_split#002
fresh_v1_chapter_7#001
fresh_v1_chapter_7#002
fresh_v1_chapter_7#003
~~~

**bm25**

~~~text
 1  fresh_v1_chapter_4#002  6.05203205
 2  fresh_v1_chapter_7#003  4.54731143
 3  fresh_v1_chapter_1#001  4.10997229
 4  fresh_v1_chapter_1#002  2.38354461
 5  fresh_v1_timelimit_and_auto#001  1.93465740
 6  fresh_v1_exception_buyer_storage#002  1.92529212
 7  fresh_v1_timelimit_and_auto#003  1.77890027
 8  fresh_v1_exception_buyer_storage#003  0.51318390
 9  fresh_v1_chapter_4#003  0.49649367
10  fresh_v1_frozen_thaw#001  0.47609478
~~~

**dense**

~~~text
 1  fresh_v1_timelimit_and_auto#006  0.72438419
 2  fresh_v1_timelimit_and_auto#005  0.71467209
 3  fresh_v1_frozen_thaw#002  0.71336037
 4  fresh_v1_exception_buyer_storage#003  0.69758606
 5  fresh_v1_exception_buyer_storage#002  0.68737823
 6  fresh_v1_frozen_thaw#003  0.67134964
 7  fresh_v1_compound_split#002  0.66601115
 8  fresh_v1_timelimit_and_auto#003  0.65242004
 9  fresh_v1_timelimit_and_auto#004  0.65020931
10  fresh_v1_exception_buyer_storage#001  0.64221334
~~~

**rrf**

~~~text
 1  fresh_v1_exception_buyer_storage#002  0.03053613
 2  fresh_v1_exception_buyer_storage#003  0.03033088
 3  fresh_v1_timelimit_and_auto#003  0.02963126
 4  fresh_v1_chapter_4#002  0.01639344
 5  fresh_v1_timelimit_and_auto#006  0.01639344
 6  fresh_v1_chapter_7#003  0.01612903
 7  fresh_v1_timelimit_and_auto#005  0.01612903
 8  fresh_v1_chapter_1#001  0.01587302
 9  fresh_v1_frozen_thaw#002  0.01587302
10  fresh_v1_chapter_1#002  0.01562500
11  fresh_v1_timelimit_and_auto#001  0.01538462
12  fresh_v1_frozen_thaw#003  0.01515152
13  fresh_v1_compound_split#002  0.01492537
14  fresh_v1_chapter_4#003  0.01449275
15  fresh_v1_timelimit_and_auto#004  0.01449275
16  fresh_v1_exception_buyer_storage#001  0.01428571
17  fresh_v1_frozen_thaw#001  0.01428571
~~~

**rerank**

~~~text
 1  fresh_v1_chapter_4#003  0.17408262
 2  fresh_v1_chapter_4#002  0.17265062
 3  fresh_v1_chapter_7#003  0.17226454
 4  fresh_v1_frozen_thaw#003  0.17047307
 5  fresh_v1_exception_buyer_storage#002  0.16863114
 6  fresh_v1_exception_buyer_storage#001  0.16851799
 7  fresh_v1_exception_buyer_storage#003  0.16769662
 8  fresh_v1_frozen_thaw#002  0.16633733
 9  fresh_v1_frozen_thaw#001  0.16492469
10  fresh_v1_chapter_1#002  0.16431570
11  fresh_v1_compound_split#002  0.16071319
12  fresh_v1_timelimit_and_auto#001  0.15880406
13  fresh_v1_timelimit_and_auto#006  0.15837274
14  fresh_v1_timelimit_and_auto#004  0.15579751
15  fresh_v1_chapter_1#001  0.15444094
16  fresh_v1_timelimit_and_auto#005  0.15384416
17  fresh_v1_timelimit_and_auto#003  0.15362171
~~~

**精排子块与父章节的映射**

~~~text
fresh_v1_chapter_4#003 -> fresh_v1_chapter_4
fresh_v1_chapter_4#002 -> fresh_v1_chapter_4
fresh_v1_chapter_7#003 -> fresh_v1_chapter_7
fresh_v1_frozen_thaw#003 -> fresh_v1_frozen_thaw
fresh_v1_exception_buyer_storage#002 -> fresh_v1_exception_buyer_storage
fresh_v1_exception_buyer_storage#001 -> fresh_v1_exception_buyer_storage
fresh_v1_exception_buyer_storage#003 -> fresh_v1_exception_buyer_storage
fresh_v1_frozen_thaw#002 -> fresh_v1_frozen_thaw
fresh_v1_frozen_thaw#001 -> fresh_v1_frozen_thaw
fresh_v1_chapter_1#002 -> fresh_v1_chapter_1
fresh_v1_compound_split#002 -> fresh_v1_compound_split
fresh_v1_timelimit_and_auto#001 -> fresh_v1_timelimit_and_auto
fresh_v1_timelimit_and_auto#006 -> fresh_v1_timelimit_and_auto
fresh_v1_timelimit_and_auto#004 -> fresh_v1_timelimit_and_auto
fresh_v1_chapter_1#001 -> fresh_v1_chapter_1
fresh_v1_timelimit_and_auto#005 -> fresh_v1_timelimit_and_auto
fresh_v1_timelimit_and_auto#003 -> fresh_v1_timelimit_and_auto
~~~

- 正式父条款为 fresh_v1_frozen_thaw、fresh_v1_exception_buyer_storage、fresh_v1_compound_split
- 辅助候选为 无
- 关联展开新增 无。展开去重后为 fresh_v1_frozen_thaw、fresh_v1_exception_buyer_storage、fresh_v1_compound_split
- 证据校验结果为 ok，必需条款为 fresh_v1_exception_buyer_storage、fresh_v1_frozen_thaw。

最终上下文 1083 字符，保留辅助章节 无。生成状态为 ok。

> 依据 fresh_v1_frozen_thaw（fresh_v1）、fresh_v1_exception_buyer_storage（fresh_v1）：适用 fresh_v1，须在签收后 48 小时内凭有效凭证申请售后；符合条件且金额小于等于 50 元进入自动退款，超过 50 元走人工审批，最终结果以核验与审批为准。冷冻生鲜若因冷链配送异常导致收货时即解冻化水，可按损毁比例申请部分退款。经核实因买家签收后保存不当导致解冻或变质的除外，不在生鲜售后赔付范围内；未核实收货时冷链状态与签收后保存情况前，须先追问核实，不得直接按保存不当拒退。

正式引用为 fresh_v1_exception_buyer_storage、fresh_v1_frozen_thaw。
