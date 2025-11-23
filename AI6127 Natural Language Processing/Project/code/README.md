# 目录结构

```
project-root/
│
├── data/ # 数据文件夹 
├── eval/ # 输入训练后的模型进行评估的部分选定的问题
│ ├── prompts/ # 评估模型中用于构建大模型prompt的数据集
│ ├── test_set
│ ├── train_set # 训练数据集
│ └── translation_set # 英文原始数据集（中文乱码了）
│
├── Models/ # 模型相关
│ ├── arknights/ # 之前训练的明日方舟的模型
│ └── EvaVictor/ # Victor的Character Style Classifier相似度模型
│
├── Evaluate/ # 源代码
│ ├── evaluate.ipynb # 评估模型的文件
│ └── characterStyleClassifier # 用于生成对每个角色的风格分类模型
│
├──train.ipynb # 训练模型代码，包括数据处理
├── path_utils.py # 路径管理
└── README.md # 项目说明
```

# 模型调用

目前调用的现有模型有：
1. microsoft/DialoGPT-medium：预训练模型，作为底模型
2. all-MiniLM-L6-v2：文本->向量，方便进行风格相似度的计算
3. Qwen/Qwen3-4B-Instruct-2507：作为大模型（更牛逼的模型，但其实也不知道n不nb）对训练完成后的模型进行评估

# 使用的评估方法
1. 使用一个更强的模型来客观评价你的模型输出（gpt:基于LLM的评估（LLM-as-a-Judge））
2. Character Style Classifier：训练一个分类器或使用对比模型以判别模型判断输出是否符合角色风格
   - 用正样本和负样本训练分类器
3. BERTScore计算语义相似度

目前实现的是1和2，最后的结果是平均值，可以根据各自评分选择加权平均，但我没管了
