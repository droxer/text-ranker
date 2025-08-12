import jieba.posseg as pseg
import spacy
import networkx as nx
import re
import os
from pprint import pprint

# python -m spacy download en_core_web_sm

ENGLISH_WORD_RE = re.compile(r"^[a-zA-Z]+$")

class MixedLangTextRank:
    cn_stopwords = {
            "的", "了", "和", "是", "我", "也", "就", "在", "不", "有"
        }
    en_stopwords = {
            "is", "the", "and", "a", "an", "of", "in", "to", "for", "on", "with",
            "as", "by", "that", "this", "it"
        }
    allowed_pos_cn = {"n", "nr", "ns", "nt", "nz", "v", "vn"} 
    allowed_pos_en = {"NOUN", "PROPN", "VERB", "ADJ"}
    nlp_en = spacy.load("en_core_web_sm")
    
    def __init__(self, cn_stopwords_path=None, en_stopwords_path=None,
                 allowed_pos_cn=None, allowed_pos_en=None):
        self.cn_stopwords = self.load_stopwords(cn_stopwords_path) if cn_stopwords_path else self.cn_stopwords
        self.en_stopwords = self.load_stopwords(en_stopwords_path) if en_stopwords_path else self.en_stopwords
        self.allowed_pos_cn = allowed_pos_cn or self.allowed_pos_cn
        self.allowed_pos_en = allowed_pos_en or self.allowed_pos_en

    def load_stopwords(self, filepath):
        stopwords = set()
        if not os.path.isfile(filepath):
            pprint(f"Warning: stopwords file not found {filepath}, using default stopwords.")
            return set()
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if w:
                    stopwords.add(w)
        return stopwords

    def filter_chinese_words(self, text):
        words = []
        for word, flag in pseg.cut(text):
            lw = word.lower()
            if flag in self.allowed_pos_cn and lw not in self.cn_stopwords and len(word) > 1:
                words.append(word)
        return words

    def filter_english_words(self, text):
        doc = self.nlp_en(text)
        words = []
        for token in doc:
            lw = token.text.lower()
            if (token.pos_ in self.allowed_pos_en and
                ENGLISH_WORD_RE.match(token.text) and
                lw not in self.en_stopwords and
                len(token.text) > 1):
                words.append(token.text)
        return words

    def merge_words(self, text):

        segments = re.split(r'([^\u4e00-\u9fa5a-zA-Z]+)', text)
        words = []
        for seg in segments:
            if not seg.strip():
                continue
            if re.search(r'[\u4e00-\u9fa5]', seg): 
                words.extend(self.filter_chinese_words(seg))
            elif re.search(r'[a-zA-Z]', seg):   
                words.extend(self.filter_english_words(seg))
        return words

    def build_graph(self, words, window_size=4):
        graph = nx.Graph()
        for w in words:
            graph.add_node(w)
        for i, w in enumerate(words):
            for j in range(i + 1, min(i + window_size, len(words))):
                graph.add_edge(w, words[j])
        return graph

    def merge_similar_keywords(self, ranked_keywords):
        merged = {}
        for word, score in ranked_keywords:
            key = word.lower()
            if key not in merged or merged[key] < score:
                merged[key] = score
        
        return sorted(merged.items(), key=lambda x: x[1], reverse=True)

    def extract_keywords(self, text, topK=20, window_size=4):
        words = self.merge_words(text)
        graph = self.build_graph(words, window_size)
        scores = nx.pagerank(graph)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        merged = self.merge_similar_keywords(ranked)
        return merged[:topK]


if __name__ == "__main__":
    cn_stopwords_file = None
    cn_stopwords_file = "./stopwords/chinese_stopwords.txt"
    en_stopwords_file = None
    en_stopwords_file = "./stopwords/english_stopwords.txt"
    

    text = (
        "人工智能 AI is transforming the world rapidly, including natural language processing 自然语言处理 "
        "and computer vision 计算机视觉. 机器学习和深度学习是AI的重要分支。"
    )
    extractor = MixedLangTextRank(cn_stopwords_file, en_stopwords_file)
    keywords = extractor.extract_keywords(text, topK=15)

    pprint("关键词及权重：")
    for word, score in keywords:
        pprint(f"{word}: {score:.4f}")
