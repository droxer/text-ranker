import jieba
import jieba.analyse
from rich.pretty import pprint

en_content = """
Apache Kafka is a powerful distributed streaming platform, but ensuring high availability and disaster recovery (DR) requires careful planning — especially when managing failovers between clusters. This article provides a hands-on guide for both planned and unplanned failovers, using Cluster A as the active cluster and Cluster B as the disaster recovery (DR) cluster.
"""
cn_content = """
Apache Kafka 是一个强大的分布式流平台，但确保高可用性和灾难恢复（DR）需要仔细规划——尤其是在管理集群之间的故障转移时。本文提供了手动故障转移的实际指南，使用 Cluster A 作为活动集群，Cluster B 作为灾难恢复（DR）集群。
"""
top_k = 10

# TF-IDF algorithm
tags = jieba.analyse.extract_tags(en_content, topK=top_k, withWeight=True)
print("TF-IDF algorithm:")
pprint(tags)

# TextRank algorithm
tags = jieba.analyse.textrank(cn_content, topK=top_k, withWeight=True)
print("TextRank algorithm:")
pprint(tags)