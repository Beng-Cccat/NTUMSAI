import collections
import copy
import json
import re

from torch.utils.data import Dataset


PROMPT_EN = """
==Profile==
{role_profile}

==Conversations==
{conversations}

You are playing the role of {role_name}, you need to embody the knowledge and style of {role_name}.
Based on the provided role Profile and Conversations, please choose the best option (A, B, C, or D):
{options}

Your selection:
"""

PROMPT_ZH = """
==角色描述==
{role_profile}

==对话历史==
{conversations}

你要扮演{role_name}角色，你在聊天中要具备该角色对应的知识背景，语气风格等特征。
请根据所给的{role_name}角色描述和对话历史，从下面四个选项（A. B. C.和D.）中选择符合{role_name}的选项：
{options}

你的选择：
"""

PROMPT_DIALOGUE_EMOTION_EN = """
==Conversations==
{conversations}

Select the option () that best matches the mood in utterance "{utterance}". Single Choice
{options}

Your selection:
"""

PROMPT_DIALOGUE_EMOTION_ZH = """
==对话历史==
{conversations}

单选选择题，选择最符合"{utterance}"说话者当时心情的选项()
{options}

你的选择:
"""

PROMPT_OPEN_ZH = """
==角色描述==
{role_profile}

==对话历史==
{conversations}

你要扮演{role_name}角色，你在聊天中要具备该角色对应的知识背景，语气风格等特征。
请根据所给的{role_name}角色描述和对话历史，根据最后一个User的对话再补充一轮你作为Assistant的回复（一轮就好）：
Assistant: 
"""

PROMPT_OPEN_EN = """
==Profile==
{role_profile}

==Conversations==
{conversations}

You are playing the role of {role_name}, you need to embody the knowledge and style of {role_name}.
Based on the provided role Profile and Conversations, you must produce a reply as the Assistant to response to the latest User's message (one term is enough):
Assistant: 
"""

PROMPT_GROUP_EN = """
==Profiles==
{role_profiles}

==Conversations==
{conversations}

You are playing the role of {role_name}, you need to embody the social preference of {role_name}.
Based on the provided role profile and conversations, please choose the best option (A, B, C, or D) as your response:
{options}

Your selection (You can only output A, B, C or D, and no other characters.):
"""


PROMPT_GROUP_ZH = """
==角色描述==
{role_profiles}

==对话历史==
{conversations}

你要扮演{role_name}角色，你在聊天中要具备该角色对应的社交偏好。
请根据所给的{role_name}角色描述和对话历史，从下面四个选项（A. B. C.和D.）中选择最优的选项作为你的回复：
{options}

你的选择（你只能输出A，B，C或D，不要输出其他单词。）：
"""


def json_load(f):
    """Load a .json file into a dictionary."""
    if str(f).endswith(".json"):
        with open(f, 'r', encoding='utf-8') as reader:
            datalist = json.load(reader)
    elif str(f).endswith(".jsonl"):
        datalist = []
        with open(f, 'r', encoding='utf-8') as reader:
            for line in reader:
                datalist.append(json.loads(line))
    else:
        raise ValueError(f"Unexpected file type: {str(f)}")
    return datalist


def format_name(name: str) -> str:
    return name.replace(" ", "_").replace(".txt", "").replace(".json", "")


def make_group_profiles(profiles: dict, skip_role_name: str = None, shorten: bool = True, n: int = 10) -> str:
    results = []
    for role_name, role_profile in profiles.items():
        if skip_role_name is not None and format_name(role_name) == format_name(skip_role_name):
            continue
        results.append("\n".join(re.sub(r'\n+', '\n', role_profile).split("\n")[:n]) if shorten else role_profile)
    return "\n\n\n".join(results)


def format_question(dialogue, choices=None):
    # 把 dialogue 转换成连续的字符串形式
    conversations = ""
    for con in dialogue:
        role = con['from']
        text = con['value']
        conversations += f"{role}: {text}\n"

    # 将选项转换为文本
    options = ""
    if choices is not None:
        for choice, text in choices.items():
            options += f"{choice}. {text}\n"

    # 封装Output.dialogue → 对话文本，Output.options → 选项文本
    Output = collections.namedtuple('Output', ['dialogue', 'options'])
    return Output(dialogue=conversations, options=options)


# 将原始数据转换为模型可用 prompt
def format_prompt(data):
    dialogue = data['dialogue']
    choices = data['choices'] if 'choices' in data else None
    category = data['meta']['category']
    lang = data['meta']['lang']

    # 封装
    outputs = format_question(dialogue, choices)

    # 根据不同任务生成prompt
    if category == "Individual-MEM":
        # 模型是否记得自己扮演的角色的设定
        PROMPT = PROMPT_OPEN_EN if lang.lower() == "en" else PROMPT_OPEN_ZH
        prompt = PROMPT.format_map({
            "role_profile": data['meta']['profile'][data['meta']['name']],
            "conversations": outputs.dialogue,
            "role_name": data['meta']['name'],
        })
    elif category == "Individual-EP-DialogueEmotionDetect":
        # 判断对话中某个说话人的情绪
        PROMPT = PROMPT_DIALOGUE_EMOTION_EN if lang.lower() == "en" else PROMPT_DIALOGUE_EMOTION_ZH
        prompt = PROMPT.format_map({
            "conversations": outputs.dialogue,
            "options": outputs.options,
            "utterance": dialogue[-1]["value"]
        })
    elif category in ["Individual-EP-HumorSarcasmDetect", "Individual-EP-SituationUnderstanding"]:
        # 检测说话中是否带有幽默或讽刺 / 模型能否理解当前场景中的社会含义或隐喻
        prompt = f"{outputs.dialogue}\n{outputs.options}"
    elif category in ['Group-SAP-Positive', 'Group-SAP-Negative', 'Group-SAP-Neutral']:
        # 理解角色之间的社交关系和态度
        PROMPT = PROMPT_GROUP_EN if lang.lower() == "en" else PROMPT_GROUP_ZH
        prompt = PROMPT.format_map({
            "role_profiles": make_group_profiles(data['meta']['profile']),
            "conversations": outputs.dialogue,
            "role_name": data['meta']['name'],
            "options": outputs.options
        })
    elif category in ['Individual-SA-RoleStyle', 'Individual-SA-RoleKnowledge']:
        # SA = Style & Attribute 评估模型生成的语言是否符合角色的语气、性格、说话风格 / 评估模型是否掌握角色应具备的知识或背景
        PROMPT = PROMPT_EN if lang.lower() == "en" else PROMPT_ZH
        prompt = PROMPT.format_map({
            "role_profile": data['meta']['profile'][data['meta']['name']],
            "conversations": outputs.dialogue,
            "role_name": data['meta']['name'],
            "options": outputs.options
        })
    else:
        raise ValueError(category)
    return prompt


class SocialBenchDataset(Dataset):
    def __init__(self, f: str, limit: int = None):
        self.datalist = json_load(f)
        if limit is not None:
            self.datalist = self.datalist[: limit]

    def __getitem__(self, i):
        data = copy.deepcopy(self.datalist[i])
        data['prompt'] = format_prompt(data)
        return data

    def __len__(self):
        return len(self.datalist)


def compute_score(predict: str, label: list, category: str = None) -> float:
    if category == "Individual-MEM":  # open-ended 开放式回答
        predict = predict.lower()
        if len(predict) == 0:
            return None
        score = 0
        for keyword in label:
            score += 1 if keyword.lower() in predict else 0
        # 最终分数 = 匹配的关键词数 / 关键词总数
        return score / len(label)
    else:
        answers = format_predict(predict)   # format_predict是选择题
        if len(answers) == 0:   # 没有识别到选项
            return None
        if len(label) == 1:  # single-choice 单选
            return 1 if answers[0] == label[0] else 0
        # multi-choices
        for answer in answers:  # 多选
            if answer not in label:
                return 0
        # 分数 = 预测答案集合 / 正确答案集合
        return len(set(answers)) / len(set(label))

# 从任意文本中提取可能的选项字母（A/B/C/D）
def format_predict(predict: str):
    if predict is None:
        return None
    answer = []
    matches = re.findall(r"(\b|\W+|^|[\u4e00-\u9fa5]+|(?<=[A-D]))([A-H])(\b|(?=[A-D])|$|\W+|[\u4e00-\u9fa5]+)", predict)
    for match in matches:
        if match[1] not in answer:
            answer.append(match[1])
    return answer



if __name__ == '__main__':
    """ Example Usage """
    def some_api_call_fn(prompt: str) -> str:
        """ A model API takes a string type parameter and return a string type result. """
        raise NotImplemented

    # 自我认知（Self-Awareness）：包括角色风格认知（SA Style）和角色知识认知（SA Know）
    dataset = SocialBenchDataset("data/self_awareness.json")

    # 情感感知（Emotional Perception）：包括情境理解（EP Situ.）和情感检测（EP Emo）
    # dataset = RoleInteractDataset("data/emotional_perception.json")

    # 长期对话记忆（Conversation Memory）：包括短期记忆（CM Short）和长期记忆（CM Long）
    # dataset = RoleInteractDataset("data/conversation_memory.json")

    # 群体水平：即社会偏好（Social Preference）：包括积极偏好（Pos.）、中性偏好（Neu.）和消极偏好（Neg）
    # dataset = RoleInteractDataset("data/social_preference.json")
    for data in dataset:
        model_output = some_api_call_fn(data['prompt'])
        score = compute_score(model_output, data['label'], data['meta']['category'])
        print(score)
