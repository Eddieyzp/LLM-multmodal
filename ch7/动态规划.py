projects = [
{"name":"喷气背包飞行器","time":60,"view":3,"thrill":9},
{"name":"创极速光轮-雪佛兰呈现","time":50,"view":7,"thrill":10},
{"name":"抱抱龙冲天赛车","time":100,"view":3,"thrill":8},
{"name":"小熊维尼历险记","time":50,"view":7,"thrill":4},
{"name":"疯狂动物城","time":220,"view":9,"thrill":6},
{"name":"加勒比海盗-沉落宝藏之战","time":45,"view":10,"thrill":4},
{"name":"翱翔-飞跃地平线","time":130,"view":10,"thrill":8},
{"name":"雷鸣山漂流","time":130,"view":4,"thrill":9},
{"name":"小飞象","time":40,"view":6,"thrill":5},
{"name":"城堡迎宾阁","time":60,"view":7,"thrill":1},
{"name":"小矮人矿山车","time":145,"view":3,"thrill":8}
]

# 提取时间和景观评分
time = [proj['time'] for proj in projects]
view = [proj['view'] for proj in projects]
n = len(projects)  # 项目总数
T = 120  # 总时间限制

# 初始化动态规划数组和选择数组
dp = [[0] * (T + 1) for _ in range(n + 1)]
choices = [[-1] * (T + 1) for _ in range(n + 1)]  # -1 表示未选择任何项目

# 填充动态规划数组和选择数组
for i in range(1, n + 1):
    for j in range(1, T + 1):
        if j >= time[i - 1]:
            # 如果选择当前项目可以得到更大的景观评分，则更新dp和choices
            if dp[i - 1][j - time[i - 1]] + view[i - 1] > dp[i - 1][j]:
                dp[i][j] = dp[i - 1][j - time[i - 1]] + view[i - 1]
                choices[i][j] = i - 1  # 记录选择了哪个项目（使用项目的索引）
            else:
                dp[i][j] = dp[i - 1][j]
        else:
            dp[i][j] = dp[i - 1][j]

# 输出结果
print("最大景观评分总和:", dp[n][T])


# 回溯以找出项目名称
def backtrack(choices, time, projects, total_time, current_index):
    if total_time == 0 or current_index == 0:
        return []
    if choices[current_index][total_time] == -1:
        # 没有在当前状态选择项目，继续向前回溯
        return backtrack(choices, time, projects, total_time, current_index - 1)
    else:
        # 找到了一个选择的项目，加入结果列表，并继续向前回溯
        chosen_proj_index = choices[current_index][total_time]
        chosen_proj_name = projects[chosen_proj_index]['name']
        remaining_time = total_time - time[chosen_proj_index]
        return [chosen_proj_name] + backtrack(choices, time, projects, remaining_time, chosen_proj_index)


# 调用回溯函数并打印结果
selected_projects = backtrack(choices, time, projects, T, n)
print("构成最大景观评分总和的项目名称:")
for proj_name in selected_projects:
    print("    " + proj_name)
