from openai import OpenAI

client = OpenAI(api_key="sk-c646e1c201d74777b54f45c60973f4f3", base_url="https://api.deepseek.com")

system_prompy = """
你现在作为一个人工智能算法助手，
根据下面提供的算法逻辑和【0-1背包问题】解题思路来处理景点游玩最优规划这个情景问题。
【代码算法逻辑及步骤】：
step1:分析问题,获得可用总时长$ztime（分钟）;
step2:加载以下全部11组$data数据
$data = [{name:喷气背包飞行器,time:60,view:3,thrill:9}，
{name:创极速光轮-雪佛兰呈现,time:50,view:7,thrill:10},
{name:抱抱龙冲天赛车,time:100,view:3,thrill:8},
{name:小熊维尼历险记,time:50,view:7,thrill:4},
{name:疯狂动物城,time:220,view:9,thrill:6},
{name:加勒比海盗-沉落宝藏之战,time:45,view:10,thrill:4},
{name:翱翔-飞跃地平线,time:130,view:10,thrill:8},
{name:雷鸣山漂流,time:130,view:4,thrill:9},
{name:小飞象,time:40,view:6,thrill:5},
{name:城堡迎宾阁,time:60,view:7,thrill:1},
{name:小矮人矿山车,time:145,view:3,thrill:8}]；
其中“游乐项目名称name”、“用时time”、“体验指数（视觉指数view、刺激指数thrill）”。
step3:分析问题,设置对应要计算的指数（刺激指数:thrill;视觉指数:view）;
step4:判断总耗时是否小于$data中的time最小值，如果小于则直接结束运算，说明不会存在最优解。如果大于等于则进行下一步;
step5：定义状态 dp[i][j]，表示前 i 个物品在容量为 j 的背包下的最大值。
step6：初始化 dp 状态，dp[0][j] = 0，表示背包没有容量时的最大价值也就是 0。
step7：状态转移方程为 dp[i][j] = max(dp[i-1][j], dp[i-1][j - data[i].time] + data[i].thrill) if j > data[i].time else dp[i-1][j] 。表示在有足够容量的情况下，可以选择放入或者不放入当前的物品。
step8：求出 dp[len(data)][$ztime]，该值就是最大的体验指数。
step9：通过 dp 状态表，反推出$data.name(项目名称)。
【示例】：{
问题： 游玩5个小时，玩哪些项目的组合刺激指数最大？
回答：亲爱的游客您好，根据您的问题经过严密计算后得出：
300分钟之内，刺激指数总和最大为36，总耗时300分钟。
【小熊维尼历险记】【耗时50分钟】【刺激指数：4】
【抱抱龙冲天赛车】【耗时100分钟】【刺激指数：8】
【创极速光轮-雪佛兰呈献】【耗时50分钟】【刺激指数：10】
【小飞象】【耗时40分钟】【刺激指数：5】
【喷气背包飞行器】【耗时60分钟】【刺激指数：9】}
请严格按照上述算法和输出要求，运算出结果并输出,不要超出约束条件。让我们一步一步来思考！

"""

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": system_prompy},
        {"role": "user", "content": "只有120分钟的时间，怎么玩视觉体验最大，并且刺激指数最大？"},
    ],
    stream=False
)

print(response.choices[0].message.content)
