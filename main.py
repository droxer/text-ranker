from ranker.ranker import MixedLangTextRanker
from pprint import pprint

if __name__ == "__main__":
    cn_stopwords_file = None
    cn_stopwords_file = "./stopwords/chinese_stopwords.txt"
    en_stopwords_file = None
    en_stopwords_file = "./stopwords/english_stopwords.txt"
    

    text = (
        "人工智能 AI is transforming the world rapidly, including natural language processing 自然语言处理 "
        "and computer vision 计算机视觉. 机器学习和深度学习是AI的重要分支。"
    )
    extractor = MixedLangTextRanker(cn_stopwords_file, en_stopwords_file)
    keywords = extractor.extract_keywords(text, topK=15)

    pprint("关键词及权重：")
    for word, score in keywords:
        pprint(f"{word}: {score:.4f}")
